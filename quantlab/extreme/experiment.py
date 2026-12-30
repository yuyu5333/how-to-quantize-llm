"""Keep fitting and held-out evaluation separate and decode only stored tensors."""

from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from ..records import write_rows
from . import EXPERIMENTS, WIDTH
from .codec import bf16, quantize_activation
from .factors import binary, bwla, decode_binary, decode_factors, rotation, subbit
from .scalar import awq, bitnet, decode_integer, decode_ternary, integer, qtea
from .vector import aqlm, decode_aqlm, decode_lattice, lattice


def dataset(seed):
    """Disjoint reproducible streams. Fitting never uses the held-out inputs."""

    def stream(index):
        return np.random.Generator(np.random.PCG64([seed, index]))

    def inputs(n, index):
        x = stream(index).standard_normal((n, WIDTH))
        x[:, 1::2] += 0.5 * x[:, ::2]  # correlated pairs
        x[:, ::16] *= 3
        return bf16(x)

    w = bf16(stream(0).standard_normal((WIDTH, WIDTH)) / np.sqrt(WIDTH))
    x = inputs(512, 1)
    # Gradient at the teacher output for 1/2 ||output - target||^2.
    delta = x @ w.T - stream(2).standard_normal((len(x), WIDTH))
    return w, x, delta, inputs(128, 3)


def fit(method, w, x, delta, seed):
    rng = np.random.Generator(np.random.PCG64([seed, 4]))
    if method == "baseline":
        # Each BF16 input weight already has 16 trailing zero float32 bits.
        raw = (w.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        return [{"codes": raw}, integer(w, 3), integer(w, 2), binary(w)]
    if method == "awq":
        return [awq(w, x)]
    if method == "gptq":
        return [integer(w, 3, x)]
    if method == "qtea":
        return list(qtea(w, x))
    if method == "bitnet":
        return list(bitnet(w, x, rng))
    if method == "aqlm":
        return [aqlm(w, x, rng)]
    if method in ("quip", "e8"):
        return list(lattice(w, x, rng, qat=method == "e8"))
    if method == "bwla":
        return list(bwla(w, rng))
    if method in ("nanoquant", "shaman"):
        return [subbit(w, x, delta, dense=method == "shaman")]
    raise ValueError(method)


def decode(name, t):
    """Return a matrix and the optional input-side rotation."""
    if name == "bf16":
        w = (t["codes"].astype(np.uint32) << 16).view(np.float32).astype(float)
    elif name in ("rtn3", "awq3", "gptq3", "rtn2"):
        w = decode_integer(t, int(name[-1]))
    elif name.startswith(("bitnet", "qtea")):
        w = decode_ternary(t)
    elif name == "aqlm":
        w = decode_aqlm(t)
    elif name.startswith(("quip", "e8")):
        w = decode_lattice(t)
    elif name == "binary" or name.startswith("bwla"):
        w = decode_binary(t)
    elif name in ("nanoquant", "shaman"):
        w = decode_factors(t)
    else:
        raise ValueError(name)
    return w, rotation(t) if "left" in t else None


def measure(path, name, reference, heldout, calibration):
    """Read the exported file independently of the solver's internal state."""
    t = load_file(path)
    w, r = decode(name, t)
    effective = w if r is None else w @ r.T
    x = heldout if r is None else heldout @ r
    y = heldout @ reference.T

    def error(candidate, baseline):
        result = np.linalg.norm(candidate - baseline) / np.linalg.norm(baseline)
        if not np.isfinite(result):
            raise ValueError(f"nonfinite result for {name}")
        return f"{result:.8f}"

    code = sum(t[k].nbytes for k in ("codes", "u_sign", "v_sign") if k in t)
    payload = sum(a.nbytes for a in t.values())
    row = dict(
        method=name,
        code_B=code,
        side_B=payload - code,
        payload_B=payload,
        file_B=Path(path).stat().st_size,
        escapes=len(t["positions"]) if "positions" in t else "",
        weight_error=error(effective, reference),
        calibration_error=error(calibration @ effective.T, calibration @ reference.T),
        output_error=error(x @ w.T, y),
    )
    # Activation quantization is a separate perturbation on the same decoder path.
    for bits in (8, 6):
        row[f"a{bits}_error"] = error(quantize_activation(x, bits) @ w.T, y)
    return row


def run(folder, methods, seeds):
    folder.mkdir(parents=True, exist_ok=False)
    results, ledger = [], []
    for seed in seeds:
        w, x, delta, heldout = dataset(seed)
        for method in methods:
            solutions = fit(method, w, x, delta, seed)
            if len(solutions) != len(EXPERIMENTS[method]):
                raise ValueError(f"missing result from {method}")
            for name, t in zip(EXPERIMENTS[method], solutions):
                path = folder / f"{seed}-{name}.safetensors"
                t = {k: np.ascontiguousarray(v) for k, v in t.items()}
                save_file(t, path)
                row = measure(path, name, w, heldout, x)
                results.append(dict(seed=seed, **row))
                # Tensor sizes in bytes. Absent fields are zero in the wide ledger.
                ledger.append(
                    dict(seed=seed, method=name, **{k: v.nbytes for k, v in t.items()})
                )
    fields = sorted(set().union(*ledger) - {"seed", "method"})
    ledger = [
        dict(seed=r["seed"], method=r["method"], **{k: r.get(k, 0) for k in fields})
        for r in ledger
    ]

    write_rows(folder / "metrics.csv", results)
    write_rows(folder / "fields.csv", ledger)
    return results
