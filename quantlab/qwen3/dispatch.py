"""Two follow-up controls for the 16-row boundary and the cost of eager execution."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from ..audit import check_manifest, save_manifest
from ..records import rows, write_rows
from . import CASE
from . import timings as t

MODES = ("eager", "graph")
TRIALS = 8
BOUNDARY = (15, 16, 17)
FILES = ("step.csv", "boundary.csv")
FIELDS = "block position version context trial mode wall_ns logits".split()


def protocol(quality):
    p = t.protocol(quality)
    return dict(
        schema="quantlab.qwen3.dispatch.v1",
        quality_sha256=p["quality_sha256"],
        orders=p["orders"],
        contexts=p["contexts"],
        warmup=t.WARMUP,
        trials=TRIALS,
        modes=list(MODES),
        decode=1,
        prefix="fixed",
        batch=1,
        boundary=list(BOUNDARY),
        layer="model.layers.0.mlp.down_proj",
        seed=0,
    )


def schedule():
    for b, order in enumerate(t.ORDERS):
        for s, v in enumerate(order):
            for c in t.contexts(b):
                for i in range(TRIALS):
                    for mode in MODES if i % 2 == 0 else MODES[::-1]:
                        yield b, s, v, c, i, mode


def verify(data):
    for r in t.indexed(data, schedule(), FIELDS):
        if int(r["wall_ns"]) <= 0 or r["logits"] != "exact":
            raise ValueError("failed fixed-prefix comparison")


def classify(names):
    if not names:
        raise ValueError("missing GPU activity")
    tags = {
        "tinygemm_m16n8k16_chunk_kernel": "tinygemm",
        "16x16_128x2_tn": "cutlass_128x2",
        "16x16_64x1_tn": "cutlass_64x1",
    }
    hits = {tag for match, tag in tags.items() if any(match in name for name in names)}
    return (
        hits.pop() if len(hits) == 1 else "other",
        sum("splitKreduce_kernel" in name for name in names),
    )


def render(folder, quality):
    check_manifest(folder, protocol(quality), FILES)
    data = rows(folder / FILES[0], FIELDS)
    verify(data)
    boundary = rows(folder / FILES[1], "version m kernel split_k launches".split())
    if [(r["version"], int(r["m"])) for r in boundary] != [
        (v, m) for v in ("V6", "V8") for m in BOUNDARY
    ]:
        raise ValueError("incomplete boundary trace")
    lines = ["| Prefix | Path | Eager ms | Graph ms |", "| ---: | --- | ---: | ---: |"]
    for c in t.CONTEXTS:
        for v in t.PATHS:
            vals = []
            for mode in MODES:
                subset = [
                    r
                    for r in data
                    if (r["version"], int(r["context"]), r["mode"]) == (v, c, mode)
                ]
                blocks = [
                    median(int(r["wall_ns"]) for r in subset if int(r["block"]) == b)
                    for b in range(len(t.ORDERS))
                ]
                vals.append(median(blocks) / 1e6)
            lines.append(f"| {c} | {v} | {vals[0]:.3f} | {vals[1]:.3f} |")
    lines.extend(
        [
            "",
            "| Path | M | Kernel family | Split-K reductions | CUDA launches |",
            "| --- | ---: | --- | ---: | ---: |",
        ]
    )
    for r in boundary:
        k = r["kernel"]
        if not 0 <= int(r["split_k"]) < int(r["launches"]) or (
            k != "tinygemm"
            if r["version"] == "V8"
            else k not in ("cutlass_128x2", "cutlass_64x1", "other")
        ):
            raise ValueError("invalid CUDA observation")
        lines.append(
            f"| {r['version']} | {r['m']} | {k} | {r['split_k']} | {r['launches']} |"
        )
    return "\n".join(lines)


def fixed_step(model, ids, c):
    import torch
    from transformers.cache_utils import DynamicCache
    from .perf import prefill

    frozen = prefill(model, ids[:, :c]).to_legacy_cache()
    token = ids[:, c : c + 1]

    def predict(cache):
        return model(
            token, past_key_values=cache, use_cache=True, logits_to_keep=1
        ).logits

    # Reconstruct the cache wrapper outside both timed sections. DynamicCache
    # concatenates tensors on update, leaving the frozen prefix intact.
    for _ in range(t.WARMUP):
        ref = predict(DynamicCache.from_legacy_cache(frozen))
    graph = torch.cuda.CUDAGraph()
    cache = DynamicCache.from_legacy_cache(frozen)
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        replayed = predict(cache)
    for _ in range(t.WARMUP):
        graph.replay()
    for i in range(TRIALS):
        for mode in MODES if i % 2 == 0 else MODES[::-1]:
            if mode == "eager":
                cache = DynamicCache.from_legacy_cache(frozen)
            else:
                replayed.fill_(float("nan"))
            torch.cuda.synchronize()
            start = perf_counter_ns()
            if mode == "eager":
                result = predict(cache)
            else:
                graph.replay()
                result = replayed
            torch.cuda.synchronize()
            elapsed = perf_counter_ns() - start
            if not torch.equal(ref, result) or any(k.shape[-2] != c for k, _ in frozen):
                raise ValueError("replay changed logits or prefix")
            del result
            yield dict(context=c, trial=i, mode=mode, wall_ns=elapsed, logits="exact")


def boundary_trace(model, v):
    import torch
    from torch.profiler import profile, ProfilerActivity

    op = model.model.layers[0].mlp.down_proj
    torch.manual_seed(0)
    for m in BOUNDARY:
        x = torch.randn(m, 3072, device="cuda", dtype=torch.bfloat16)
        op(x)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            op(x)
            torch.cuda.synchronize()
        names = [e.name for e in prof.events() if "CUDA" in str(e.device_type)]
        tag, split = classify(names)
        yield dict(version=v, m=m, kernel=tag, split_k=split, launches=len(names))


def measure(root, models, quality, out):
    import torch
    from .inputs import verify_inputs
    from .perf import initialize, matched_inputs, reloaded

    verify_inputs(root)
    initialize()
    config = protocol(quality)
    out.mkdir(parents=True, exist_ok=False)
    data = []
    boundary = []
    with torch.inference_mode():
        calib, ids = matched_inputs(root, models, quality, t.protocol(quality))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for b, order in enumerate(t.ORDERS):
                for s, v in enumerate(order):
                    model = reloaded(models, v, calib)
                    for c in t.contexts(b):
                        data.extend(
                            dict(block=b, position=s, version=v, **r)
                            for r in fixed_step(model, ids, c)
                        )
                    del model
                print(f"Checked block {b + 1} / {len(t.ORDERS)}", flush=True)
        stream.synchronize()
        for v in ("V6", "V8"):
            model = reloaded(models, v, calib)
            boundary.extend(boundary_trace(model, v))
            del model
    verify(data)
    write_rows(out / FILES[0], data)
    write_rows(out / FILES[1], boundary)
    save_manifest(out, config, FILES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=CASE / "dispatch")
    parser.add_argument("--quality", type=Path, default=CASE / "quality")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    if args.inputs or args.models:
        if not (args.inputs and args.models):
            parser.error(
                "supply both --inputs and --models to collect new observations"
            )
        measure(args.inputs, args.models, args.quality, args.folder)
    print(render(args.folder, args.quality))


if __name__ == "__main__":
    main()
