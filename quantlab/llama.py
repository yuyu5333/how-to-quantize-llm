"""Build and reload the GGUF case with the pinned llama.cpp CLI and gguf-py."""

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from .audit import gpu_name, require_same, save_manifest
from .gguf import (
    CASE,
    EVIDENCE,
    PRESETS,
    PURE,
    TYPES,
    Reader,
    audit as audit_run,
    decode_q4k,
    protocol,
    replay,
    timings,
    trace,
)
from .records import rows, write_rows

D = 256
LAYERS = 4
CONTEXT = 64
CHUNKS = 6
BENCH_REPS = 7


def build_reference(folder):
    """Construct a legal, untrained Llama with a byte fallback vocabulary."""
    import gguf
    import numpy as np

    for i, (name, width, size) in TYPES.items():
        key = gguf.GGMLQuantizationType(i)
        if key.name != name or gguf.GGML_QUANT_SIZES[key] != (width, size):
            raise ValueError(f"GGML type mismatch for {name}")
    writer = gguf.GGUFWriter(folder / "F16.gguf", "llama")
    writer.add_name("Synthetic arithmetic lab")
    writer.add_file_type(1)  # MOSTLY_F16
    writer.add_context_length(512)
    writer.add_embedding_length(D)
    writer.add_feed_forward_length(2 * D)
    writer.add_block_count(LAYERS)
    writer.add_head_count(8)
    writer.add_head_count_kv(8)
    writer.add_rope_dimension_count(D // 8)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_tokenizer_model("llama")
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
    tokens += ["▁"] + list("abcdefghijklmnopqrstuvwxyz0123456789")
    ordinary = len(tokens) - 259
    tokens.extend(f"<unused{i}>" for i in range(512 - len(tokens)))
    writer.add_token_list(tokens)
    writer.add_token_types(
        [2, 3, 3] + [6] * 256 + [1] * ordinary + [5] * (512 - 259 - ordinary)
    )
    writer.add_token_scores([0.0] * len(tokens))
    writer.add_unk_token_id(0)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(False)

    rng = np.random.Generator(np.random.PCG64(1301))

    def matrix(name, n_out, n_in):
        # These integers divided by 1024 are exactly representable in F16 and BF16.
        x = rng.integers(-96, 97, size=(n_out, n_in), dtype=np.int16)
        writer.add_tensor(
            name + ".weight", (x.astype(np.float32) / 1024).astype(np.float16)
        )

    matrix("token_embd", len(tokens), D)
    matrix("output", len(tokens), D)
    writer.add_tensor("output_norm.weight", np.ones(D, dtype=np.float32))
    for layer in range(LAYERS):
        prefix = f"blk.{layer}."
        for name in ("attn_norm", "ffn_norm"):
            writer.add_tensor(prefix + name + ".weight", np.ones(D, dtype=np.float32))
        for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
            matrix(prefix + name, D, D)
        matrix(prefix + "ffn_gate", 2 * D, D)
        matrix(prefix + "ffn_up", 2 * D, D)
        matrix(prefix + "ffn_down", D, 2 * D)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    for name, seed in [("calibration", 1302), ("heldout", 1303)]:
        rng = np.random.Generator(np.random.PCG64(seed))
        text = "".join(rng.choice(list("abcdef0123456789 "), size=1024))
        (folder / (name + ".txt")).write_text(text, encoding="ascii")


def run(folder, program, args, log, *, gpu=False):
    env = os.environ.copy()
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    with (folder / log).open("w", encoding="utf-8") as f:
        result = subprocess.run(
            [str(program), *args],
            cwd=folder,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=f,
            timeout=300,
        )
    if result.returncode:
        raise RuntimeError(f"{program.name} failed, see {folder / log}")
    return result.stdout, (folder / log).read_text(encoding="utf-8", errors="replace")


def audit(path, sample=False):
    """Check type, shape, start and length independently against the upstream reader."""
    import gguf
    import numpy as np

    with path.open("rb") as f:
        layout = Reader(f).read()
    upstream = gguf.GGUFReader(path)
    by_name = {t.name: t for t in upstream.tensors}
    if len(by_name) != len(layout.tensors):
        raise ValueError("tensor count mismatch")
    for t in layout.tensors:
        u = by_name[t.name]
        if (t.kind, t.size, t.shape, t.offset + layout.start) != (
            u.tensor_type.name,
            u.n_bytes,
            tuple(u.shape),
            u.data_offset,
        ):
            raise ValueError(f"unexpected layout in {path.name} for {t.name}")
    if sample:
        u = by_name["blk.0.attn_q.weight"]
        raw = u.data[0].tobytes()
        decoded = gguf.dequantize(u.data[:1], u.tensor_type).ravel()
        np.testing.assert_allclose(decode_q4k(raw), decoded, rtol=0, atol=1e-7)
        record = {"tensor": u.name, "hex": raw.hex(), "decoded": decoded.tolist()}
        (path.parent / "q4k.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="ascii"
        )
    return layout


def verify_imatrix(folder):
    """Require one complete, nonempty statistic per input channel of each projection."""
    import gguf
    import numpy as np

    source = gguf.GGUFReader(folder / "F16.gguf")
    matrix = gguf.GGUFReader(folder / "importance.gguf")
    expected = {
        t.name: int(t.shape[0])
        for t in source.tensors
        if len(t.shape) == 2 and t.name != "token_embd.weight"
    }
    fields = {t.name: t.data for t in matrix.tensors}
    if (
        matrix.fields["imatrix.chunk_count"].contents() != CHUNKS
        or matrix.fields["imatrix.chunk_size"].contents() != CONTEXT
        or len(expected) != 7 * LAYERS + 1
        or set(fields)
        != {name + suffix for name in expected for suffix in (".counts", ".in_sum2")}
    ):
        raise ValueError("unexpected importance matrix coverage")
    for name, width in expected.items():
        stats = fields[name + ".in_sum2"]
        if (
            fields[name + ".counts"].tolist() != [CHUNKS * CONTEXT]
            or stats.shape != (width,)
            or not np.isfinite(stats).all()
            or (stats <= 0).any()
        ):
            raise ValueError(f"incomplete importance statistics for {name}")
    print(
        f"Verified {len(expected)} projections, {CHUNKS * CONTEXT} calibration tokens each."
    )


def generate(folder, tools):
    folder.mkdir(parents=True, exist_ok=False)
    build_reference(folder)
    common = ["-ngl", "0", "-t", "1", "-c", str(CONTEXT), "-b", str(CONTEXT)]
    run(
        folder,
        tools / "llama-imatrix",
        [
            *common,
            "-m",
            "F16.gguf",
            "-f",
            "calibration.txt",
            "-o",
            "importance.gguf",
            "--output-format",
            "gguf",
            "--no-ppl",
            "--process-output",
            "--chunks",
            str(CHUNKS),
        ],
        "imatrix.log",
    )
    verify_imatrix(folder)
    base = ["--kl-divergence-base", "base.logits"]
    run(
        folder,
        tools / "llama-perplexity",
        [
            *common,
            *base,
            "-m",
            "F16.gguf",
            "-f",
            "heldout.txt",
            "--chunks",
            str(CHUNKS),
        ],
        "base.log",
    )
    with (folder / "base.logits").open("rb") as f:
        if struct.unpack("<8sIII", f.read(20)) != (b"_logits_", CONTEXT, 512, CHUNKS):
            raise ValueError("unexpected base logits header")
    tensors, records = {}, []
    for p in PRESETS:
        name = p + ".gguf"
        if p != "F16":
            options = ["--pure"] if p in PURE else []
            # Embedding lookup is absent from the imatrix. Only stock presets
            # make their own embedding choice. Hold coverage fixed otherwise.
            if not p.endswith("-stock"):
                options += ["--token-embedding-type", "f16"]
            if p not in ("BF16", "Q4_K_M-no-imatrix"):
                options += ["--imatrix", "importance.gguf"]
            run(
                folder,
                tools / "llama-quantize",
                [*options, "F16.gguf", name, p.split("-")[0], "1"],
                p + ".quant.log",
            )
        layout = audit(folder / name, sample=p == "Q4_K")
        if p == "F16":
            tensors = {
                t.name: {"tensor": t.name, "shape": "x".join(map(str, t.shape))}
                for t in layout.tensors
            }
        if set(tensors) != {t.name for t in layout.tensors}:
            raise ValueError(f"coverage changed for {p}")
        for t in layout.tensors:
            row = tensors[t.name]
            if row["shape"] != "x".join(map(str, t.shape)):
                raise ValueError(f"{p} changed shape")
            embedding = t.name == "token_embd.weight"
            if embedding and not p.endswith("-stock") and t.kind != "F16":
                raise ValueError(f"{p} changed the embedding type")
            if p in PURE and len(t.shape) == 2 and not embedding and t.kind != p:
                raise ValueError(f"{p} fell back to {t.kind} for {t.name}")
            row[p] = t.kind
        out, err = run(
            folder,
            tools / "llama-perplexity",
            [*common, *base, "--kl-divergence", "-m", name],
            p + ".kl.log",
        )
        match = re.search(r"Mean\s+KLD:\s+(-?\d+\.\d+)", out + err)
        if not match:
            raise ValueError(f"missing mean KL for {p}")
        records.append(
            dict(
                preset=p,
                values=layout.count,
                payload_B=layout.payload,
                directory_B=layout.directory,
                start_B=layout.start,
                gaps_B=layout.gaps,
                file_B=layout.length,
                KL_nats=match.group(1),
            )
        )
        print(p, layout.payload, layout.length, match.group(1), flush=True)
    write_rows(folder / "tensors.csv", list(tensors.values()))
    write_rows(folder / "runs.csv", records)
    trace(folder)
    list(replay(folder))


def verify(folder):
    if rows(folder / "tensors.csv") != rows(CASE / "tensors.csv"):
        raise ValueError("unexpected coverage or type mix")
    actual = rows(folder / "runs.csv")
    expected_rows = rows(CASE / "runs.csv")
    if any(
        [r["preset"] for r in group] != list(PRESETS)
        for group in (actual, expected_rows)
    ):
        raise ValueError("incomplete sweep")
    for row, ref in zip(actual, expected_rows):
        kl = float(row.pop("KL_nats"))
        expected = float(ref.pop("KL_nats"))
        if row != ref or abs(kl - expected) > 0.005:
            raise ValueError(
                f"{row['preset']} differs from recorded run, inspect the CSV files"
            )
    print("Matched layouts, exact byte counts and mean KL within 0.005 nats.")


def check_bench(row, payload, reps=BENCH_REPS):
    expected = dict(
        build_commit="0c1f39a",
        backends="CUDA",
        model_n_params=2885888,
        model_size=payload,
        n_batch=2048,
        n_ubatch=512,
        n_threads=1,
        type_k="f16",
        type_v="f16",
        n_gpu_layers=99,
        flash_attn=False,
        n_depth=0,
    )
    require_same({k: row.get(k) for k in expected}, expected, "llama-bench settings")
    if len(row["samples_ns"]) != reps or any(
        type(ns) is not int or ns <= 0 for ns in row["samples_ns"]
    ):
        raise ValueError("unexpected count or invalid CUDA durations")
    return gpu_name(row["gpu_info"])


def check_effective(log, limits=("128", "64")):
    if "offloaded 5/5 layers to GPU" not in log:
        raise RuntimeError("could not verify GPU offload")
    for key, values in {
        "n_ctx": ["256"] * len(limits),
        "n_batch": list(limits),
        "n_ubatch": list(limits),
        "flash_attn": ["disabled"] * len(limits),
    }.items():
        if re.findall(r"llama_context:\s+" + key + r"\s*=\s*(\w+)", log) != values:
            raise ValueError(f"unexpected effective {key}")


def benchmark_args(path, pp=128, tg=64, reps=BENCH_REPS, warmup=True):
    cmd = [
        "-m",
        str(path),
        "-p",
        str(pp),
        "-n",
        str(tg),
        "-ngl",
        "99",
        "-t",
        "1",
        "-r",
        str(reps),
        "-o",
        "json",
        "-v",
    ]
    if not warmup:
        cmd.append("--no-warmup")
    return cmd


def measure(folder, tools, p, layout, *, warmup=True):
    def signature(actual):
        return actual.length, {t.name: (t.shape, t.kind) for t in actual.tensors}

    with (folder / (p + ".gguf")).open("rb") as f:
        if signature(Reader(f).read()) != signature(layout):
            raise ValueError(f"unexpected benchmark file for {p}")
    out, log = run(
        folder,
        tools / "llama-bench",
        benchmark_args(p + ".gguf", warmup=warmup),
        p + ".bench.log",
        gpu=True,
    )
    tests = json.loads(out)
    check_effective(log)
    if [(r["n_prompt"], r["n_gen"]) for r in tests] != [(128, 0), (0, 64)]:
        raise ValueError("unexpected benchmark tasks")
    return [(check_bench(row, layout.payload), row) for row in tests]


def select_one_device():
    value = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not value or "," in value:
        raise ValueError("select one GPU with CUDA_VISIBLE_DEVICES")


def benchmark(folder, tools):
    """Use an explicit CUDA request only for timing, separate from CPU numerics."""
    select_one_device()
    verify(folder)
    result = []
    device = None
    for p, layout, _ in replay(folder):
        for current, row in measure(folder, tools, p, layout):
            if device is not None and current != device:
                raise ValueError("GPU product changed during the run")
            device = current
            result.append(
                dict(
                    preset=p,
                    pp=row["n_prompt"],
                    tg=row["n_gen"],
                    **{f"ns_{i + 1}": ns for i, ns in enumerate(row["samples_ns"])},
                )
            )
    write_rows(folder / "timing.csv", result)
    save_manifest(folder, protocol(device), EVIDENCE)
    audit_run(folder)
    for preset, task, mid, *_ in timings(folder / "timing.csv"):
        print(f"{preset:<18} {task:5} median {mid:.1f} tokens/s")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--bin",
        type=Path,
        required=True,
        help="directory containing the four llama.cpp tools",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new output directory, or existing run for --bench",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="also compare with the recorded sweep"
    )
    mode.add_argument(
        "--bench",
        action="store_true",
        help="time the generated files on one CUDA device",
    )
    args = ap.parse_args()
    folder, tools = args.out.resolve(), args.bin.resolve()
    if args.bench:
        benchmark(folder, tools)
    else:
        generate(folder, tools)
        if args.check:
            verify(folder)


if __name__ == "__main__":
    main()
