"""V7 reloads and full-test teacher-forced scoring. No text or token IDs are exported."""

import shutil

import torch
from torch.nn import functional as F

from ..audit import digest, read_json, write_json, save_manifest
from ..records import write_rows
from . import SCORED, TARGETS
from .archive import (
    construct,
    environment,
    initialize,
    probe,
    read_package,
    restore,
    state_digest,
    tensor_digest,
)
from .inputs import BATCH, CALIBRATION, CONTEXT, calibration_starts, tokens, windows
from .report import EVIDENCE, audit, protocol, summarize


def measure_logits(logits, labels):
    """Return summed NLL per window, hits per window and predictions on the same prefixes."""
    if logits.shape[:-1] != labels.shape:
        raise ValueError("mismatched targets")
    # Chunk the vocabulary-wide cross entropy to limit temporary FP32 allocations.
    z = logits.flatten(0, 1)
    y = labels.flatten()
    losses = [
        F.cross_entropy(z[i : i + 256].float(), y[i : i + 256], reduction="none")
        for i in range(0, len(y), 256)
    ]
    nll = torch.cat(losses).reshape(labels.shape).sum(1, dtype=torch.float64)
    top = logits.argmax(-1)
    return nll, (top == labels).sum(1), top


def check_ids(root, models):
    train = tokens(root, "train")
    ids = torch.stack(
        [train[i : i + CALIBRATION[1]] for i in calibration_starts(len(train))]
    ).cuda()
    if tensor_digest(ids) != read_json(models / "reference.json")["calibration"]:
        raise ValueError("calibration IDs differ")
    return ids


def reloaded(models, version, calib):
    key = "V6" if version == "V8" else version
    folder = models / key
    ref = read_json(models / "reference.json")["models"][key]
    data = read_package(folder, key)
    dense = restore(key, data)
    if state_digest(dense) != ref["dense"]:
        raise ValueError(f"V7 failed a weight comparison for {key}")
    model = construct(folder, dense)
    if probe(model, calib) != ref["probe"]:
        raise ValueError(f"V7 failed a next-token logits comparison for {key}")
    if version == "V8":
        from .native import install

        install(model, data)
    return model


def groups(ids):
    """No padding. Batch only equal-length windows and keep the last short one."""
    count = len(ids) // CONTEXT
    for batch in ids[: count * CONTEXT].view(count, CONTEXT).split(BATCH):
        if len(batch):
            yield batch
    tail = ids[count * CONTEXT :]
    if len(tail) > 1:
        yield tail[None, :]


@torch.inference_mode()
def score(root, models, out):
    initialize()
    out.mkdir(parents=True, exist_ok=False)
    calib = check_ids(root, models)
    ids = tokens(root, "test")
    seen = set()
    for start, stop in windows(len(ids)):
        segment = tuple(ids[start:stop].tolist())
        if segment in seen:
            raise ValueError("duplicate test window")
        seen.add(segment)
    ids = ids.cuda()
    print(
        f"Test windows {len(seen)}. V7 checks every dense weight and one calibration logit vector before scoring."
    )
    runs = []
    checks = []
    reference = []
    expanded = []
    for version in SCORED:
        model = reloaded(models, version, calib)
        print(f"Reloaded {version}", flush=True)
        rows = []
        for i, batch in enumerate(groups(ids)):
            # Inputs are the ground truth. Only the targets are shifted by one.
            labels = batch[:, 1:]
            logits = model(batch[:, :-1].contiguous(), use_cache=False).logits
            nll, hits, top = measure_logits(logits, labels)
            del logits
            if version == "V0":
                reference.append(top)
            if version == "V6":
                expanded.append(top)
            agrees = (top == reference[i]).sum(1)
            match = (top == expanded[i]).sum(1) if version == "V8" else None
            for j in range(len(batch)):
                value = nll[j].item()
                if not 0 <= value < float("inf"):
                    raise ValueError("invalid NLL")
                rows.append(
                    dict(
                        version=version,
                        window=len(rows),
                        targets=labels.shape[1],
                        nll_sum=f"{value:.9f}",
                        hits=int(hits[j]),
                        agrees=int(agrees[j]),
                        v6_agrees="" if match is None else int(match[j]),
                    )
                )
        del model
        if len(rows) != len(seen):
            raise ValueError("wrong test window count")
        summary = summarize(rows)
        print(version, summary, flush=True)
        runs.extend(rows)
        checks.append(
            dict(
                version=version,
                package="V6" if version == "V8" else version,
                dense_weights="exact",
                probe_logits="exact",
                native_matrices=len(TARGETS) if version == "V8" else 0,
            )
        )
    write_rows(out / "windows.csv", runs)
    write_rows(out / "reload.csv", checks)
    shutil.copyfile(models / "storage.csv", out / "storage.csv")
    write_json(
        out / "inputs.json",
        dict(
            calibration=tensor_digest(calib),
            test=tensor_digest(ids),
            packages={
                stage: digest(models / stage / "model.safetensors")
                for stage in SCORED
                if stage != "V8"
            },
        ),
    )
    save_manifest(out, protocol(*environment()), EVIDENCE)
    audit(out)
