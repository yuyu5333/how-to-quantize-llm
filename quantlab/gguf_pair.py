"""Balanced Q4_0 and pure Q4_K timing, with independent Nsight Systems evidence."""

import argparse
import json
import re
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from statistics import median

from . import gguf, llama
from .audit import check_manifest, digest, read_json, save_manifest
from .records import rows, write_rows

CASE = gguf.CASE / "pair"
PAIR = ("Q4_0", "Q4_K")
MODES = ("default", "off")
PHASES = ("pp128", "tg64")
BLOCKS = 6
SAMPLES = tuple(f"ns_{i + 1}" for i in range(llama.BENCH_REPS))
TIME_FIELDS = ("block", "warmup", "position", "preset", "phase", *SAMPLES)
TRACE_FIELDS = "preset phase type_id mmq fixup mmvq launches".split()
FILES = ("timing.csv", "kernels.csv")
TYPE = {"Q4_0": 2, "Q4_K": 12}


def protocol(gpu, nsys, hashes):
    if (
        not re.fullmatch(r"[0-9]+(?:\.[0-9]+){2,3}", nsys)
        or set(hashes) != {"F16", *PAIR}
        or len(set(hashes.values())) != 3
        or any(not re.fullmatch(r"[0-9a-f]{64}", v) for v in hashes.values())
    ):
        raise ValueError("invalid profiler version or input fingerprints")
    p = gguf.protocol(gpu)
    p.update(
        schema="quantlab.gguf.pair.v1",
        presets=list(PAIR),
        blocks=BLOCKS,
        warmup_tokens={"default": [128, 1], "off": [0, 0]},
        order="alternating-pairs",
        profiler=dict(nsys=nsys, graph_trace="node", warmup=False, trials=1),
        gguf_sha256=hashes,
    )
    return p


def schedule():
    # Reverse both warmup order and the order of the two files in each block.
    # Both modes use the same order within a block.
    for b in range(BLOCKS):
        for w in MODES if b % 2 == 0 else MODES[::-1]:
            order = PAIR if b % 2 == 0 else PAIR[::-1]
            for slot, v in enumerate(order):
                for p in PHASES:
                    yield b, w, slot, v, p


def durations(row):
    return [int(row[k]) for k in SAMPLES]


def verify(data):
    if len(data) != BLOCKS * 8:
        raise ValueError("incomplete paired timing records")
    for row, key in zip(data, schedule()):
        if [str(row[k]) for k in TIME_FIELDS[:5]] != list(map(str, key)):
            raise ValueError("changed order or missing trial")
        if not all(0 < n < 2**63 for n in durations(row)):
            raise ValueError("invalid duration")


def verify_profiles(data):
    if [(r["preset"], r["phase"]) for r in data] != [
        (v, p) for v in PAIR for p in PHASES
    ]:
        raise ValueError("incomplete or duplicated profiles")
    for r in data:
        a, b, c, n = (int(r[k]) for k in ("mmq", "fixup", "mmvq", "launches"))
        if (
            int(r["type_id"]) != TYPE[r["preset"]]
            or min(a, b, c) < 0
            or a + b + c > n
            or (r["phase"] == "pp128" and a == 0)
            or (r["phase"] == "tg64" and (a or c < 64 or c % 64))
        ):
            raise ValueError("missing or incompatible kernels")


def first(samples):
    return samples[0] / median(samples[1:]) - 1, samples[0] > max(samples[1:])


def render(folder):
    config = read_json(folder / "manifest.json")["protocol"]
    check_manifest(
        folder,
        protocol(config["gpu"], config["profiler"]["nsys"], config["gguf_sha256"]),
        FILES,
    )
    data = rows(folder / FILES[0], TIME_FIELDS)
    profiles = rows(folder / FILES[1], TRACE_FIELDS)
    verify(data)
    verify_profiles(profiles)
    lines = [
        "| Warmup | Task | Q4_0 tok/s | Q4_K tok/s | Q4_K speedup | Range | Q4_K faster |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    later = [
        "| Warmup | Task | File | First vs next six | First strictly slowest |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for mode in MODES:
        for phase, count in zip(PHASES, (128, 64)):
            times = []
            for v in PAIR:
                samples = [
                    durations(r)
                    for r in data
                    if (r["warmup"], r["phase"], r["preset"]) == (mode, phase, v)
                ]
                times.append(list(map(median, samples)))
                excess, slow = zip(*map(first, samples))
                later.append(
                    f"| {mode} | {phase} | {v} | {median(excess):+.2%} | {sum(slow)}/{BLOCKS} |"
                )
            ratios = [x / y for x, y in zip(*times)]
            rates = " | ".join(
                f"{count * 1e9 / median(values):,.1f}" for values in times
            )
            lines.append(
                f"| {mode} | {phase} | {rates} | {median(ratios):.3f}× | {min(ratios):.3f}–{max(ratios):.3f} | {sum(r > 1 for r in ratios)}/{BLOCKS} |"
            )
    lines.extend(
        [
            "",
            *later,
            "",
            "| File | Task | Type ID | MMQ | Fixup | MMVQ | All kernels |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in profiles:
        lines.append("| " + " | ".join(r[k] for k in TRACE_FIELDS) + " |")
    return "\n".join(lines)


def inspect_trace(db_path, preset, phase):
    # Only the type ID and aggregate launch counts leave the temporary directory.
    db = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)
    try:
        counts = db.execute("""SELECT s.value,d.value,count(*)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            JOIN StringIds d ON d.id=k.demangledName GROUP BY s.value,d.value""").fetchall()
    finally:
        db.close()
    totals = {"mul_mat_q": 0, "mul_mat_q_stream_k_fixup": 0, "mul_mat_vec_q": 0}
    for short, name, n in counts:
        if short in totals:
            if f"{short}<(ggml_type){TYPE[preset]}," not in name:
                raise ValueError("the traced matrix type differs from the file")
            totals[short] += n
    return dict(
        preset=preset,
        phase=phase,
        type_id=TYPE[preset],
        mmq=totals["mul_mat_q"],
        fixup=totals["mul_mat_q_stream_k_fixup"],
        mmvq=totals["mul_mat_vec_q"],
        launches=sum(n for _, _, n in counts),
    )


def profile(directory, tools, v, p, payload, gpu):
    tag = v + "-" + p
    pp, tg = (128, 0) if p == "pp128" else (0, 64)
    argv = llama.benchmark_args(v + ".gguf", pp, tg, 1, False)
    out, log = llama.run(
        directory,
        Path("nsys"),
        [
            "profile",
            "--sample=none",
            "--cpuctxsw=none",
            "--trace=cuda",
            "--cuda-graph-trace=node",
            "--output=" + tag,
            str(tools / "llama-bench"),
            *argv,
        ],
        tag + ".log",
        gpu=True,
    )
    llama.check_effective(log, (str(pp + tg),))
    start = re.search(r"(?m)^\[\s*\{", out)
    if start is None:
        raise ValueError("no benchmark result from Nsight")
    result, _ = json.JSONDecoder().raw_decode(out[start.start() :])
    if (
        len(result) != 1
        or llama.check_bench(result[0], payload, 1) != gpu
        or (result[0]["n_prompt"], result[0]["n_gen"]) != (pp, tg)
    ):
        raise ValueError("profile workload mismatch")
    db = directory / (tag + ".sqlite")
    llama.run(
        directory,
        Path("nsys"),
        ["export", "--type=sqlite", "--output=" + db.name, tag + ".nsys-rep"],
        tag + ".export.log",
        gpu=True,
    )
    return inspect_trace(db, v, p)


def measure(source, tools, out):
    llama.select_one_device()
    llama.verify(source)
    version = subprocess.check_output(["nsys", "--version"], text=True)
    nsys = re.search(r"version (\d+(?:\.\d+){2,3})", version).group(1)
    layouts = {v: layout for v, layout, _ in gguf.replay(source)}
    if any(layouts[v].length != 1835136 for v in PAIR):
        raise ValueError("expected two 1,835,136-byte files")
    hashes = {v: digest(source / (v + ".gguf")) for v in ("F16", *PAIR)}
    data = []
    device = None
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp).resolve()
        for v in PAIR:
            shutil.copyfile(source / (v + ".gguf"), scratch / (v + ".gguf"))
            if digest(scratch / (v + ".gguf")) != hashes[v]:
                raise ValueError("input changed during staging")
        for b, w, slot, v, p in schedule():
            if p != PHASES[0]:
                continue
            tests = llama.measure(scratch, tools, v, layouts[v], warmup=w == "default")
            for phase, (gpu, row) in zip(PHASES, tests):
                if device is not None and gpu != device:
                    raise ValueError("device changed")
                device = gpu
                data.append(
                    dict(
                        block=b,
                        warmup=w,
                        position=slot,
                        preset=v,
                        phase=phase,
                        **dict(zip(SAMPLES, row["samples_ns"])),
                    )
                )
            print(f"Measured {b + 1}/{BLOCKS} {w} {v}", flush=True)
        verify(data)
        write_rows(out / FILES[0], data)
        traces = [
            profile(scratch, tools, v, p, layouts[v].payload, device)
            for v in PAIR
            for p in PHASES
        ]
        verify_profiles(traces)
        write_rows(out / FILES[1], traces)
    save_manifest(out, protocol(device, nsys, hashes), FILES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=CASE)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--bin", type=Path)
    args = parser.parse_args()
    if args.source or args.bin:
        if not (args.source and args.bin):
            parser.error("supply --source and --bin together")
        measure(args.source.resolve(), args.bin.resolve(), args.folder)
    print(render(args.folder))


if __name__ == "__main__":
    main()
