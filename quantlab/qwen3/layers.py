"""Do smaller local errors predict better language modeling? Replay paired diagnostics."""

import argparse
import math
from pathlib import Path
from statistics import median

from ..audit import check_manifest, digest, read_json, require_same, save_manifest
from ..records import rows, write_rows
from . import CASE, TARGETS, VERSIONS
from .report import audit

COLUMNS = ("projection", "version", "weights", "outputs")
PAIRS = (("V2", "V1"), ("V4", "V3"), ("V5", "V4"), ("V6", "V3"), ("V6", "V4"))
FILES = ("layers.csv",)


def protocol(quality):
    audit(quality)
    return dict(
        schema="quantlab.qwen3.layers.v1",
        quality_sha256=digest(quality / "manifest.json"),
        inputs="bf16-training-activations",
        error="relative-frobenius",
        compute="fp32",
    )


def verify(data):
    expected = [(name, v) for name in TARGETS for v in VERSIONS[1:]]
    if [(r["projection"], r["version"]) for r in data] != expected:
        raise ValueError("incomplete or reordered projection diagnostics")
    for r in data:
        if not all(0 <= float(r[k]) < math.inf for k in ("weights", "outputs")):
            raise ValueError("invalid relative error")


def wins(data, new, base):
    ref = {r["projection"]: float(r["outputs"]) for r in data if r["version"] == base}
    changes = [
        float(r["outputs"]) - ref[r["projection"]] for r in data if r["version"] == new
    ]
    return sum(x < 0 for x in changes), changes.count(0), sum(x > 0 for x in changes)


def render(folder, quality):
    check_manifest(folder, protocol(quality), FILES)
    data = rows(folder / "layers.csv", COLUMNS)
    verify(data)
    windows = rows(quality / "windows.csv")
    lines = [
        "| Path | Median weight error | Median calibration output error |",
        "| --- | ---: | ---: |",
    ]
    for v in VERSIONS[1:]:
        a, b = [
            median(float(r[key]) for r in data if r["version"] == v)
            for key in ("weights", "outputs")
        ]
        lines.append(f"| {v} | {a:.3%} | {b:.3%} |")
    lines.extend(
        [
            "",
            "| Change | Local error lower / tied / higher | Lower NLL windows | Δ NLL per token |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for new, base in (*PAIRS, ("V8", "V6")):
        counts = " / ".join(map(str, wins(data, new, base))) if new != "V8" else "—"
        left, right = [
            [float(r["nll_sum"]) for r in windows if r["version"] == v]
            for v in (new, base)
        ]
        n = sum(int(r["targets"]) for r in windows if r["version"] == new)
        delta = [a - b for a, b in zip(left, right)]
        lines.append(
            f"| {base} → {new} | {counts} | {sum(x < 0 for x in delta)} / {len(delta)} | {math.fsum(delta) / n:+.6f} |"
        )
    return "\n".join(lines)


def residual(w, decoded, x):
    """Measure the complete residual directly, independently of the search's Gram approximation."""
    import torch

    def norm(tensor):
        return torch.linalg.vector_norm(tensor, dtype=torch.float64)

    x = x.float()
    w = w.float()
    error = decoded.float() - w
    return dict(
        weights=(norm(error) / norm(w)).item(),
        outputs=(norm(x @ error.T) / norm(x @ w.T)).item(),
    )


def measure(root, models, quality, out):
    import torch
    from .archive import WEIGHTS, calibration, environment, initialize
    from .inputs import verify_inputs
    from .score import check_ids, reloaded, tensor_digest

    verify_inputs(root)
    initialize()
    config = protocol(quality)
    env = read_json(quality / "manifest.json")["protocol"]
    if environment() != (env["gpu"], env["driver"]):
        raise ValueError("diagnostic and quality environments differ")
    hashes = read_json(quality / "inputs.json")
    for v in VERSIONS:
        require_same(
            digest(models / v / WEIGHTS), hashes["packages"][v], "diagnostic weights"
        )
    out.mkdir(parents=True, exist_ok=False)
    data = {}
    with torch.inference_mode():
        ids = check_ids(root, models)
        if tensor_digest(ids) != hashes["calibration"]:
            raise ValueError("changed calibration inputs")
        teacher = reloaded(models, "V0", ids)
        inputs = calibration(teacher, ids)
        for v in VERSIONS[1:]:
            model = reloaded(models, v, ids)
            for name in TARGETS:
                result = residual(
                    teacher.get_submodule(name).weight,
                    model.get_submodule(name).weight,
                    inputs[name],
                )
                data[name, v] = dict(projection=name, version=v, **result)
            del model
    ledger = [data[name, v] for name in TARGETS for v in VERSIONS[1:]]
    verify(ledger)
    write_rows(out / "layers.csv", ledger)
    save_manifest(out, config, FILES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=CASE / "layers")
    parser.add_argument("--quality", type=Path, default=CASE / "quality")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    if args.inputs or args.models:
        if not (args.inputs and args.models):
            parser.error("supply both --inputs and --models to collect new diagnostics")
        measure(args.inputs, args.models, args.quality, args.folder)
    print(render(args.folder, args.quality))


if __name__ == "__main__":
    main()
