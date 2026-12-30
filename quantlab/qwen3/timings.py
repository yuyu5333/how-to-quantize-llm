"""Derive every latency ratio from complete, balanced paired runs. Standard library only."""

import itertools
import math
from statistics import median

from ..audit import check_manifest, digest, read_json, require_same
from ..records import rows
from .report import COVERED, DENSE, audit as quality_audit

PATHS = ("V0", "V6", "V8")
ORDERS = tuple(itertools.permutations(PATHS))
CONTEXTS = (128, 512)
PHASES = ("prefill", "decode")
DECODE = 32
WARMUP = 3
TRIALS = 7
SHAPES_TO_TIME = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.down_proj",
)
M = (1, 2, 4, 8, 15, 16, 17, 31, 32, 33, 64, 128, 256, 512)
GRAPH_CALLS = 32
GRAPH_TRIALS = 8
MAX_ERROR = 0.015
EVIDENCE = ("timing.csv", "profile.csv", "micro.csv")
TIME_FIELDS = "block slot version context trial phase tokens wall_ns cuda_ns model_B peak_B".split()
PROFILE_FIELDS = "version context phase linear_calls packed_calls tinygemm sdpa_calls cuda_events projection_ns head_ns attention_ns".split()
MICRO_FIELDS = "layer m version trial slot elapsed_ns relative_l2 max_abs".split()


def protocol(quality):
    quality_audit(quality)
    src = read_json(quality / "manifest.json")["protocol"]
    env = {
        k: src[k]
        for k in (
            "gpu",
            "driver",
            "torch",
            "transformers",
            "cuda_build",
            "activation",
            "attention",
            "tf32",
            "reduced_bf16_reduction",
        )
    }
    return dict(
        schema="quantlab.qwen3.performance.v1",
        **env,
        quality_sha256=digest(quality / "manifest.json"),
        mode="eager",
        orders=list(map(list, ORDERS)),
        batch=1,
        cache="dynamic",
        inputs="test-prefix-then-forced-continuation",
        logits_to_keep=1,
        contexts=list(CONTEXTS),
        decode=DECODE,
        warmup=WARMUP,
        trials=TRIALS,
        profile="separate-prefill-and-first-cached-step",
        micro=dict(
            seed=0,
            layer=0,
            projections=list(SHAPES_TO_TIME),
            m=list(M),
            graph_calls=GRAPH_CALLS,
            trials=GRAPH_TRIALS,
            max_relative_l2=MAX_ERROR,
        ),
    )


def verify_protocol(actual, quality):
    require_same(actual, protocol(quality), "Qwen3 performance protocol")


def contexts(block):
    return CONTEXTS if block % 2 == 0 else CONTEXTS[::-1]


def resident(v):
    # The rotary table is a nonpersistent buffer. The packed kernel uses
    # BF16 (scale, offset) pairs even though offset is always zero.
    return (
        DENSE + 256 + (COVERED // 2 + COVERED // 128 * 4 if v == "V8" else COVERED * 2)
    )


def schedule():
    for b, order in enumerate(ORDERS):
        for slot, v in enumerate(order):
            for c, i, p in itertools.product(contexts(b), range(TRIALS), PHASES):
                yield b, slot, v, c, i, p


def profiles():
    return itertools.product(PATHS, CONTEXTS, PHASES)


def micros():
    for layer, m in itertools.product(SHAPES_TO_TIME, M):
        for i in range(GRAPH_TRIALS):
            pair = ("V6", "V8")
            for slot, v in enumerate(pair if i % 2 == 0 else pair[::-1]):
                yield layer, m, v, i, slot


def indexed(data, expected, fields):
    for row, key in itertools.zip_longest(data, expected):
        if (
            row is None
            or key is None
            or any(str(row[k]) != str(x) for k, x in zip(fields, key))
        ):
            raise ValueError(f"missing, duplicate or out-of-order record at {key}")
        yield row


def verify_times(data):
    for r in indexed(data, schedule(), TIME_FIELDS):
        if (
            int(r["tokens"])
            != (int(r["context"]) if r["phase"] == "prefill" else DECODE)
            or int(r["wall_ns"]) <= 0
            or int(r["cuda_ns"]) <= 0
            or int(r["model_B"]) != resident(r["version"])
            or int(r["peak_B"]) < int(r["model_B"])
        ):
            raise ValueError("wrong token count, timing or memory")


def verify_profiles(data):
    for r in indexed(data, profiles(), PROFILE_FIELDS):
        packed = 196 if r["version"] == "V8" else 0
        if (
            int(r["packed_calls"]) != packed
            or int(r["linear_calls"]) != 197 - packed
            or int(r["sdpa_calls"]) != 28
            or int(r["tinygemm"]) != packed
            or int(r["cuda_events"]) < 225
            or min(int(r[k]) for k in ("projection_ns", "head_ns", "attention_ns")) <= 0
        ):
            raise ValueError("incomplete operator or CUDA evidence")


def verify_micro(data):
    errors = {}
    for r in indexed(data, micros(), MICRO_FIELDS):
        key = (r["layer"], r["m"], r["version"])
        error = float(r["relative_l2"]), float(r["max_abs"])
        if (
            not 0 <= error[0] <= MAX_ERROR
            or not 0 <= error[1] < math.inf
            or int(r["elapsed_ns"]) <= 0
            or errors.setdefault(key, error) != error
        ):
            raise ValueError("missing timing or failed FP32 comparison")


def audit(folder, quality):
    config = protocol(quality)
    check_manifest(folder, config, EVIDENCE)
    timed = rows(folder / EVIDENCE[0], TIME_FIELDS)
    profile = rows(folder / EVIDENCE[1], PROFILE_FIELDS)
    micro = rows(folder / EVIDENCE[2], MICRO_FIELDS)
    verify_times(timed)
    verify_profiles(profile)
    verify_micro(micro)
    return timed, profile, micro


def blocks(data, v, p, c, key="wall_ns"):
    selected = [
        r for r in data if (r["version"], r["phase"], int(r["context"])) == (v, p, c)
    ]
    return [
        median(int(r[key]) for r in selected if int(r["block"]) == b)
        for b in range(len(ORDERS))
    ]


def paired(data, p, c, base):
    ratios = [x / y for x, y in zip(blocks(data, base, p, c), blocks(data, "V8", p, c))]
    return dict(
        ratio=median(ratios),
        low=min(ratios),
        high=max(ratios),
        wins=sum(z > 1 for z in ratios),
    )


def summary(data, v, p, c):
    selected = [
        r for r in data if (r["version"], r["phase"], int(r["context"])) == (v, p, c)
    ]
    wall = median(blocks(data, v, p, c))
    return dict(
        wall_ms=wall / 1e6,
        cuda_ms=median(blocks(data, v, p, c, "cuda_ns")) / 1e6,
        rate=(c if p == "prefill" else DECODE) * 1e9 / wall,
        peak=max(int(r["peak_B"]) for r in selected),
    )


def time_table(data):
    lines = [
        "| Input | Path | Wall ms | Event ms | Tokens/s | Peak MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for c, p, v in itertools.product(CONTEXTS, PHASES, PATHS):
        s = summary(data, v, p, c)
        lines.append(
            f"| {p} @ {c} | {v} | {s['wall_ms']:.2f} | {s['cuda_ms']:.2f} | {s['rate']:.1f} | {s['peak'] / 2**20:.1f} |"
        )
    return "\n".join(lines)


def ratio_table(data):
    lines = [
        "| Input | Reference | V8 speedup | Block range | V8 faster |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for c, p, v in itertools.product(CONTEXTS, PHASES, PATHS[:2]):
        r = paired(data, p, c, v)
        lines.append(
            f"| {p} @ {c} | {v} | {r['ratio']:.3f}× | {r['low']:.3f}–{r['high']:.3f} | {r['wins']}/6 |"
        )
    return "\n".join(lines)


def profile_table(data):
    lines = [
        "| Input | Path | Linear / INT4 / tinygemm | Projections µs | Head µs | SDPA µs |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in data:
        counts = " / ".join(
            str(r[k]) for k in ("linear_calls", "packed_calls", "tinygemm")
        )
        us = " | ".join(
            f"{int(r[k]) / 1000:.1f}"
            for k in ("projection_ns", "head_ns", "attention_ns")
        )
        lines.append(
            f"| {r['phase']} @ {r['context']} | {r['version']} | {counts} | {us} |"
        )
    return "\n".join(lines)


def micro_time(data, layer, m, v):
    return (
        median(
            int(r["elapsed_ns"])
            for r in data
            if (r["layer"], int(r["m"]), r["version"]) == (layer, m, v)
        )
        / GRAPH_CALLS
        / 1000
    )


def micro_table(data):
    lines = [
        "| M | Q | K or V shape | O | Gate or up shape | Down |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in M:
        row = []
        for layer in SHAPES_TO_TIME:
            a, b = (micro_time(data, layer, m, v) for v in ("V6", "V8"))
            row.append(f"{a / b:.2f}×")
        lines.append(f"| {m} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def render(timed, profile, micro):
    return "\n\n".join(
        [
            time_table(timed),
            ratio_table(timed),
            profile_table(profile),
            micro_table(micro),
        ]
    )
