"""Recompute Qwen3 storage, denominator and accuracy figures without importing Torch."""

import json
import math
import re

from ..audit import check_manifest, gpu_name, read_json, require_same
from ..records import rows
from . import SCORED, TARGETS, VERSIONS, descriptor
from .inputs import BATCH, CALIBRATION, CONTEXT, DATA_REV, LENGTHS, MODEL_REV, windows

EVIDENCE = ("storage.csv", "windows.csv", "reload.csv", "inputs.json")
HOLDOUT = list(windows(LENGTHS["test"]))
COVERED = sum(n * k for n, k in TARGETS.values())
# SHA-256 over ordered, little-endian int64 IDs. Training uses the selected
# windows only. Test covers the full stream, including window beginnings.
TOKEN_HASHES = {
    "calibration": "32ec8dce9234426fe25e9d1f02c033606ec6903ef775e27d52a6456fa2e50cad",
    "test": "8ffcee84dd4b684ec631cb52845e18c9c181ce6fdb8b26d65a4ffdc3d35fbda3",
}
# One tied embedding, two hidden-size norms and two head-size norms per layer,
# then one final hidden-size norm.
DENSE = 2 * (151936 * 1024 + 28 * (2 * 1024 + 2 * 128) + 1024)


def protocol(gpu, driver):
    if not isinstance(driver, str) or not re.fullmatch(r"\d+\.\d+(?:\.\d+)?", driver):
        raise ValueError("invalid driver version")
    return dict(
        schema="quantlab.qwen3.quality.v1",
        model=MODEL_REV,
        wikitext=DATA_REV,
        backend="cuda",
        gpu=gpu_name(gpu),
        driver=driver,
        torch="2.6.0",
        transformers="4.51.3",
        cuda_build="12.4",
        attention="sdpa",
        activation="bf16",
        tf32=False,
        reduced_bf16_reduction=False,
        targets=len(TARGETS),
        group=128,
        calibration_windows=CALIBRATION[0],
        calibration_width=CALIBRATION[1],
        context=CONTEXT,
        batch=BATCH,
        test_tokens=LENGTHS["test"],
        special_tokens=False,
        versions=list(SCORED),
    )


def validate_protocol(value):
    require_same(value, protocol(value["gpu"], value["driver"]), "Qwen3 protocol")


def check_storage(row):
    v = row["version"]
    if v == "V0":
        codes, scales = 2 * COVERED, 0
    elif v in ("V1", "V2"):
        codes = COVERED
        scales = 2 * (
            len(TARGETS) if v == "V1" else sum(n for n, k in TARGETS.values())
        )
    else:
        codes = COVERED // 2
        scales = 2 * (COVERED // 128)
    gains = 2 * sum(k for n, k in TARGETS.values()) if v == "V5" else 0
    payload = DENSE + codes + scales + gains
    # Public model config, tokenizer JSON and tokenizer settings. Every package
    # also contains the UTF-8, LF-terminated, sorted course descriptor.
    aux = (
        726
        + 11422654
        + 9732
        + len(json.dumps(descriptor(v), sort_keys=True, indent=2).encode())
        + 1
    )
    header = int(row["header_B"])
    if (
        v not in VERSIONS
        or header <= 8
        or header % 8
        or int(row["payload_B"]) != payload
        or int(row["weights_B"]) != payload + header
        or int(row["package_B"]) != payload + header + aux
    ):
        raise ValueError(f"unbalanced package for {v}")
    return codes, scales, gains


def check_windows(samples, version):
    if len(samples) != len(HOLDOUT):
        raise ValueError(f"incomplete holdout for {version}")
    for i, ((start, end), r) in enumerate(zip(HOLDOUT, samples)):
        n = end - start - 1
        if (
            r["version"] != version
            or int(r["window"]) != i
            or int(r["targets"]) != n
            or not 0 <= float(r["nll_sum"]) < math.inf
            or not 0 <= int(r["hits"]) <= n
            or not 0 <= int(r["agrees"]) <= n
            or (version == "V0" and int(r["agrees"]) != n)
        ):
            raise ValueError(f"invalid window {i} for {version}")
        if version == "V8":
            if not 0 <= int(r["v6_agrees"]) <= n:
                raise ValueError("invalid native comparison")
        elif r["v6_agrees"] != "":
            raise ValueError("misplaced native comparison")


def summarize(samples):
    count = sum(int(r["targets"]) for r in samples)
    if not count:
        raise ValueError("no next-token targets")
    nll = math.fsum(float(r["nll_sum"]) for r in samples) / count
    return dict(
        targets=count,
        nll=nll,
        ppl=math.exp(nll),
        hit_rate=sum(int(r["hits"]) for r in samples) / count,
        agreement=sum(int(r["agrees"]) for r in samples) / count,
    )


def audit(folder):
    config = read_json(folder / "manifest.json")["protocol"]
    validate_protocol(config)
    check_manifest(folder, config, EVIDENCE)
    ids = read_json(folder / "inputs.json")
    if set(ids) != {"calibration", "test", "packages"} or set(ids["packages"]) != set(
        VERSIONS
    ):
        raise ValueError("incomplete fingerprints")
    if any(ids[key] != expected for key, expected in TOKEN_HASHES.items()):
        raise ValueError("different token fingerprints")
    values = [ids["test"], ids["calibration"], *ids["packages"].values()]
    if len(set(values)) != len(values) or not all(
        re.fullmatch("[0-9a-f]{64}", s) for s in values
    ):
        raise ValueError("invalid fingerprints")
    storage = rows(
        folder / "storage.csv",
        ["version", "payload_B", "header_B", "weights_B", "package_B"],
    )
    checks = rows(
        folder / "reload.csv",
        ["version", "package", "dense_weights", "probe_logits", "native_matrices"],
    )
    raw = rows(
        folder / "windows.csv",
        ["version", "window", "targets", "nll_sum", "hits", "agrees", "v6_agrees"],
    )
    if [r["version"] for r in storage] != list(VERSIONS):
        raise ValueError("incomplete storage table")
    for r in storage:
        check_storage(r)
    costs = {r["version"]: int(r["package_B"]) for r in storage}
    if [r["version"] for r in checks] != list(SCORED) or len(raw) != len(HOLDOUT) * len(
        SCORED
    ):
        raise ValueError("incomplete score or reload table")
    results = {}
    for r in checks:
        v = r["version"]
        if (
            r["package"] != ("V6" if v == "V8" else v)
            or r["dense_weights"] != "exact"
            or r["probe_logits"] != "exact"
            or int(r["native_matrices"]) != (196 if v == "V8" else 0)
        ):
            raise ValueError(f"bad reload evidence for {v}")
        data = [w for w in raw if w["version"] == v]
        check_windows(data, v)
        summary = summarize(data)
        summary["package_B"] = costs[r["package"]]
        if v == "V8":
            summary["differences"] = sum(
                int(w["targets"]) - int(w["v6_agrees"]) for w in data
            )
        results[v] = summary
    return results


def quality_table(results):
    lines = [
        "| Path | Package B | NLL | Perplexity | Next-token hits | Agreement with V0 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v, r in results.items():
        lines.append(
            f"| {v} | {r['package_B']:,} | {r['nll']:.5f} | {r['ppl']:.3f} | {r['hit_rate']:.3%} | {r['agreement']:.3%} |"
        )
    return "\n".join(lines)
