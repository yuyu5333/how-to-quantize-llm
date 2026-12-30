"""Reopen exported projections in a fresh process and check every archived metric."""

import argparse
import math
from pathlib import Path

from safetensors.numpy import load_file

from ..records import rows
from .codec import quantize_activation
from .experiment import dataset, decode, measure
from .report import ERRORS


def gpu_cross_check(tensors, name, w, x, row):
    """Dense FP64 cross-check after CPU decoding. No packed kernel is timed."""
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("select exactly one CUDA device")

    def device(a):
        return torch.as_tensor(a, device="cuda", dtype=torch.float64)

    decoded, rot = decode(name, tensors)
    reference = device(x) @ device(w).T
    a = x if rot is None else x @ rot
    normalized = reference.norm()
    for bits in (None, 8, 6):
        signal = a if bits is None else quantize_activation(a, bits)
        actual = device(signal) @ device(decoded).T
        error = ((actual - reference).norm() / normalized).item()
        key = "output_error" if bits is None else f"a{bits}_error"
        if not math.isclose(error, float(row[key]), abs_tol=1e-7, rel_tol=0):
            raise ValueError(f"CUDA and CPU disagree for {name} {key}")


def verify(folder, cuda=False):
    metrics = rows(folder / "metrics.csv")
    fields = rows(folder / "fields.csv")
    if not metrics or len(metrics) != len(fields):
        raise ValueError("incomplete ledger")
    expected = {f"{int(row['seed'])}-{row['method']}.safetensors" for row in metrics}
    if len(expected) != len(metrics) or expected != {
        p.name for p in folder.glob("*.safetensors")
    }:
        raise ValueError("missing, extra or duplicate projections")
    previous = None
    for record, entry in zip(metrics, fields):
        seed, name = int(record["seed"]), record["method"]
        if seed != previous:
            w, x, _, heldout = dataset(seed)
            previous = seed
        path = folder / f"{seed}-{name}.safetensors"
        tensors = load_file(path)
        if (entry["method"], entry["seed"]) != (name, str(seed)):
            raise ValueError("wrong ledger order")
        saved = {
            k: int(v)
            for k, v in entry.items()
            if k not in ("method", "seed") and int(v)
        }
        if saved != {k: v.nbytes for k, v in tensors.items() if v.nbytes}:
            raise ValueError(f"tensor size mismatch for {name}")
        measured = measure(path, name, w, heldout, x)
        for key, v in measured.items():
            if key in ERRORS:
                if not math.isclose(
                    float(v), float(record[key]), rel_tol=0, abs_tol=1e-7
                ):
                    raise ValueError(f"error mismatch for {name} {key}")
            elif str(v) != record[key]:
                raise ValueError(f"metadata mismatch for {name} {key}")
        if cuda:
            gpu_cross_check(tensors, name, w, heldout, record)
    print(f"Verified {len(metrics)} exports on CPU" + (" and CUDA." if cuda else "."))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument(
        "--cuda",
        action="store_true",
        help="also repeat the three dense held-out products on a GPU",
    )
    args = ap.parse_args()
    verify(args.folder, args.cuda)
