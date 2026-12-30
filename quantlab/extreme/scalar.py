"""Small linear-layer solvers with explicit stored scales and packed codes."""

import ml_dtypes
import numpy as np

from . import WIDTH
from .codec import (
    half,
    inverse_factor,
    pack,
    quantize_activation,
    trits,
    unpack,
    untrits,
)

GROUP = 128


def integer(w, bits, calibration=None):
    # An eight-level (or four-level) grid with a midpoint between central levels.
    # This convention fixes the zero offset and needs no per-group zero-point.
    center = (2**bits - 1) / 2
    peaks = np.abs(w.reshape(WIDTH, -1, GROUP)).max(axis=2)
    scales = half(np.maximum(peaks / center, 2**-20))
    d = scales.repeat(GROUP, axis=1)

    def encode(x, step):
        return np.clip(np.rint(x / step + center), 0, 2 * center)

    if calibration is None:
        codes = encode(w, d)
    else:
        # GPTQ in natural column order. A code is final before the next update.
        upper = inverse_factor(calibration)
        pending = w.copy()
        codes = np.empty_like(w)
        for j in range(WIDTH):
            codes[:, j] = encode(pending[:, j], d[:, j])
            quant = (codes[:, j] - center) * d[:, j]
            err = (pending[:, j] - quant) / upper[j, j]
            pending[:, j + 1 :] -= np.outer(err, upper[j, j + 1 :])
    return {"codes": pack(codes, bits), "scales": scales.astype(np.float16)}


def decode_integer(t, bits):
    x = unpack(t["codes"], bits, (WIDTH, WIDTH)) - (2**bits - 1) / 2
    w = x * t["scales"].repeat(GROUP, axis=1).astype(float)
    if "channel" in t:
        w /= t["channel"].astype(float)
    return w


def awq(w, calibration):
    """Search the activation-only family of channel scalings including identity."""
    importance = np.maximum(np.mean(np.abs(calibration), axis=0), 1e-9)
    gram = calibration.T @ calibration
    best_loss = np.inf
    for exponent in np.linspace(0, 1, 21):
        s = importance**exponent
        s = half(s / np.sqrt(s.min() * s.max()))
        t = integer(w * s, 3)
        # There is no preceding norm to fold this into in a stand-alone matrix.
        t["channel"] = s.astype(np.float16)
        e = w - decode_integer(t, 3)
        loss = np.sum((e @ gram) * e)
        if loss < best_loss:
            best_loss, best = loss, t
    return best


def ternary(x):
    scale = half(max(float(np.abs(x).mean()), 2**-20))
    codes = np.clip(np.rint(x / scale), -1, 1)
    return codes, scale


def bitnet(w, calibration, rng):
    """A randomly initialized BitLinear student learns a synthetic regression."""
    x = quantize_activation(calibration, 8)
    target = calibration @ w.T
    student = rng.standard_normal(w.shape) / np.sqrt(WIDTH)
    # The largest eigenvalue bounds the curvature of the unquantized problem.
    rate = 0.9 / np.linalg.eigvalsh(x.T @ x / len(x))[-1]
    for step in range(81):
        codes, scale = ternary(student)
        if step in (0, 80):
            yield {"codes": trits(codes), "scale": np.array([scale], np.float16)}
        if step < 80:
            # Identity STE through the ternary weight path, with a fixed step.
            grad = (x @ (codes * scale).T - target).T @ x / len(x)
            student -= rate * grad


def decode_ternary(t):
    if "scale" in t:
        return untrits(t["codes"]) * float(t["scale"][0])
    alpha = t["alpha"].astype(float).repeat(GROUP, axis=1)
    beta = t["beta"].astype(float).repeat(GROUP, axis=1)
    w = beta + alpha * untrits(t["codes"]) * t["column"]
    if "mask" in t:
        idx = np.flatnonzero(unpack(t["mask"], 1, (WIDTH,)))
        pos = unpack(t["position"], 2, (len(idx), WIDTH // 4))
        rows = 4 * np.arange(WIDTH // 4) + pos
        w[rows, idx[:, None]] += (
            t["residual"].view(ml_dtypes.float8_e4m3fn).astype(float)
        )
    return w


def qtea(w, calibration):
    """Column refinement, damped error propagation and sparse FP8 correction."""
    x = w.reshape(WIDTH, -1, GROUP)
    beta = x.mean(axis=-1, keepdims=True)
    alpha = np.maximum(np.abs(x - beta).mean(axis=-1, keepdims=True), 1e-6)
    # Fit two parameters to the provisional ternary assignments within each row group.
    for _ in range(5):
        code = np.sign(x - beta) * (np.abs(x - beta) > alpha / 2)
        alpha = np.maximum(
            np.sum(code * (x - beta), axis=-1, keepdims=True)
            / np.maximum(np.sum(code**2, axis=-1, keepdims=True), 1),
            1e-6,
        )
        beta = (x - alpha * code).mean(axis=-1, keepdims=True)
    alpha, beta = half(alpha[:, :, 0]), half(beta[:, :, 0])
    upper = inverse_factor(calibration)
    diag = np.sum(upper**2, axis=0)
    current = w.copy()
    v = np.ones(WIDTH)
    codes = np.empty_like(w)
    for j in range(WIDTH):
        g = j // GROUP
        centered = (current[:, j] - beta[:, g]) / alpha[:, g]
        for _ in range(2):
            active = np.abs(centered) > v[j] / 2
            if active.any():
                v[j] = np.mean(np.abs(centered[active]))
        v[j] = half(v[j])
        codes[:, j] = np.sign(centered) * (np.abs(centered) > v[j] / 2)
        q = beta[:, g] + v[j] * alpha[:, g] * codes[:, j]
        decay = np.exp(-(j % GROUP) / GROUP * diag[j] / diag.mean())
        err = decay * (current[:, j] - q) / upper[j, j]
        current[:, j + 1 :] -= np.outer(err, upper[j, j + 1 :])

    base = dict(
        codes=trits(codes),
        alpha=alpha.astype(np.float16),
        beta=beta.astype(np.float16),
        column=v.astype(np.float16),
    )
    yield base
    # Use the original weights and calibration energy for saliency, then
    # keep one residual among each four output rows of each selected column.
    score = (w**2).max(axis=0) * (calibration**2).mean(axis=0) ** 2
    idx = np.sort(np.argsort(-score, kind="stable")[: round(0.05 * WIDTH)])
    mask = np.zeros(WIDTH, dtype=np.uint8)
    mask[idx] = 1
    residual = (w - decode_ternary(base))[:, idx].T.reshape(len(idx), -1, 4)
    position = np.abs(residual).argmax(axis=-1)
    values = np.take_along_axis(residual, position[:, :, None], axis=-1)[:, :, 0]
    yield dict(
        base,
        mask=pack(mask, 1),
        position=pack(position, 2),
        residual=values.astype(ml_dtypes.float8_e4m3fn).view(np.uint8),
    )
