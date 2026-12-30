"""Shared array conventions. Input and output channel counts are both WIDTH."""

import numpy as np
import ml_dtypes

from . import WIDTH, pack_trits, unpack_trits


def half(x):
    """Round metadata to its stored precision before choosing final codes."""
    return np.asarray(x, dtype=np.float16).astype(np.float64)


def bf16(x):
    return np.asarray(x, dtype=ml_dtypes.bfloat16).astype(np.float64)


def signs(x):
    return np.where(x < 0, -1.0, 1.0)


def pack(x, bits):
    a = np.asarray(x).ravel()
    if (
        not 1 <= bits <= 8
        or np.any(a < 0)
        or np.any(a >= 1 << bits)
        or np.any(a != np.floor(a))
    ):
        raise ValueError("code outside its field")
    planes = (a.astype(np.uint8)[:, None] >> np.arange(bits, dtype=np.uint8)) & 1
    return np.packbits(planes.ravel(), bitorder="little")


def unpack(data, bits, shape):
    n = int(np.prod(shape)) * bits
    if not 1 <= bits <= 8 or len(data) != (n + 7) // 8:
        raise ValueError("wrong number of code bytes")
    planes = np.unpackbits(data, bitorder="little")
    if planes[n:].any():
        raise ValueError("nonzero tail padding")
    return (planes[:n].reshape(-1, bits) @ (1 << np.arange(bits))).reshape(shape)


def trits(x):
    return np.frombuffer(b"".join(pack_trits(r.tolist()) for r in x), dtype=np.uint8)


def untrits(x):
    return np.array(
        [unpack_trits(row.tolist(), WIDTH) for row in x.reshape(WIDTH, -1)],
        dtype=np.float64,
    )


def quantize_activation(x, bits):
    """Symmetric, per input vector, with a floating scale. No stored activations."""
    limit = 2 ** (bits - 1) - 1
    step = np.maximum(np.abs(x).max(axis=1, keepdims=True) / limit, 1e-12)
    return np.clip(np.rint(x / step), -limit, limit) * step


def inverse_factor(calibration):
    """Damped inverse Hessian in the upper-triangular form used by GPTQ."""
    h = calibration.T @ calibration / len(calibration)
    h += np.eye(len(h)) * (0.01 * np.diag(h).mean())
    return np.linalg.cholesky(np.linalg.inv(h)).T


def rotate(x, signs_in, signs_out):
    # Orthogonal changes of coordinates on both axes. Broadcasting multiplies
    # matrix rows or columns by the stored random signs before the Hadamards.
    h = hadamard(len(signs_in))
    return h @ (signs_out[:, None] * x * signs_in) @ h.T


def hadamard(n):
    if n < 1 or n & (n - 1):
        raise ValueError("Walsh-Hadamard order must be a power of two")
    h = np.ones((1, 1))
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)
