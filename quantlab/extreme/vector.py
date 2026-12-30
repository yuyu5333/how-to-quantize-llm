"""Additive and lattice codebooks for groups of eight consecutive weights."""

import itertools
from functools import lru_cache
import math

import numpy as np

from . import WIDTH
from .codec import half, hadamard, inverse_factor, pack, rotate, signs, unpack


def nearest(x, table):
    """Exact nearest squared Euclidean distance. Chunk the temporary score matrix."""
    norm = np.sum(table * table, axis=1)
    return np.concatenate(
        [
            np.argmin(norm - 2 * (x[i : i + 128] @ table.T), axis=1)
            for i in range(0, len(x), 128)
        ]
    )


def decode_aqlm(t):
    a, b = t["books"].astype(float)
    i, j = t["codes"]
    return (a[i] + b[j]).reshape(WIDTH, WIDTH)


def aqlm(w, calibration, rng):
    """Residual k-means, width-one local code search, fixed-code refinement."""
    target = w.reshape(-1, 8)
    books = []
    codes = []
    residual = target.copy()
    for _ in range(2):
        book = residual[rng.choice(len(target), 256, replace=False)]
        for _ in range(7):
            idx = nearest(residual, book)
            counts = np.bincount(idx, minlength=256)
            sums = np.zeros_like(book)
            np.add.at(sums, idx, residual)
            used = counts > 0
            book[used] = sums[used] / counts[used, None]
        book = half(book)
        idx = nearest(residual, book)
        residual -= book[idx]
        books.append(book)
        codes.append(idx.reshape(WIDTH, -1))

    # For a fixed row, score all 256 replacements of a single index against
    # the activation-weighted reconstruction error. The other book stays fixed.
    h = calibration.T @ calibration / len(calibration)
    e = -residual.reshape(w.shape)
    for book, idx in zip(books, codes):
        for g in range(idx.shape[1]):
            sl = slice(8 * g, 8 * g + 8)
            old = book[idx[:, g]]
            e[:, sl] -= old
            score = 2 * (e @ h[:, sl]) @ book.T + np.sum(
                (book @ h[sl, sl]) * book, axis=1
            )
            idx[:, g] = score.argmin(axis=1)
            e[:, sl] += book[idx[:, g]]

    # One book at a time. The largest index frequency bounds the norm
    # of the gather operator squared, giving a conservative step size.
    lipschitz = np.linalg.eigvalsh(h)[-1]
    for _ in range(4):
        for book, idx in zip(books, codes):
            grad = np.zeros_like(book)
            np.add.at(grad, idx.ravel(), (e @ h).reshape(-1, 8))
            step = grad / (lipschitz * np.bincount(idx.ravel()).max())
            e -= step[idx].reshape(w.shape)
            book -= step
    return {"books": np.array(books, np.float16), "codes": np.array(codes, np.uint8)}


@lru_cache(maxsize=1)
def e8p():
    """QuIP# E8P point set, with a simple local index order."""
    # Absolute half-integers in the squared-radius-10 ball. The other 29
    # norm-12 masks select coordinates equal to 1.5 instead of 0.5.
    # Point set: Cornell-RelaxML/quip-sharp, latticee8_padded12.py, get_norm12.
    shell = [
        31,
        47,
        55,
        79,
        115,
        117,
        118,
        121,
        122,
        124,
        143,
        181,
        182,
        185,
        186,
        188,
        206,
        211,
        213,
        214,
        217,
        218,
        220,
        227,
        229,
        230,
        233,
        234,
        236,
    ]
    core = [
        v for v in itertools.product((1, 3, 5), repeat=8) if sum(i * i for i in v) <= 40
    ]
    extra = np.unpackbits(np.array(shell, np.uint8)[:, None], axis=1)
    magnitudes = np.vstack([np.array(core) * 0.5, extra + 0.5])
    # Seven signs are free. Choose the last one to make the sum even.
    flips = np.array(list(itertools.product((-1, 1), repeat=7)))
    half_grid = np.repeat(magnitudes[:, None, :], 128, axis=1)
    half_grid[:, :, :7] *= flips
    odd = (half_grid.sum(axis=2) % 2) != 0
    half_grid[:, :, 7][odd] *= -1
    return np.concatenate([half_grid - 0.25, half_grid + 0.25]).reshape(65536, 8)


@lru_cache(maxsize=1)
def e8_core():
    """First 65,536 E8 vectors by norm then lexicographic order, in doubled units."""
    points = []

    def visit(prefix, parity, remaining):
        if len(prefix) == 8:
            if sum(prefix) % 4 == 0:
                points.append((48 - remaining, prefix))
            return
        limit = math.isqrt(remaining)
        for i in range(-limit, limit + 1):
            if i % 2 == parity:
                visit(prefix + (i,), parity, remaining - i * i)

    for parity in (0, 1):
        visit((), parity, 48)
    points.sort()
    return np.asarray([p for _, p in points[:65536]], dtype=np.int16)


def project_e8(x):
    """Nearest point in D8 or D8 + 1/2. Use the integer candidate on a tie."""

    def candidate(shift):
        y = np.rint(x - shift) + shift
        fix = np.flatnonzero(y.sum(axis=1) % 2)
        residual = x[fix] - y[fix]
        j = np.abs(residual).argmax(axis=1)
        y[fix, j] += signs(x[fix, j] - y[fix, j])
        return y

    a, b = candidate(0), candidate(0.5)
    take_a = np.sum((x - a) ** 2, axis=1) <= np.sum((x - b) ** 2, axis=1)
    return np.where(take_a[:, None], a, b)


def encode_e8(points):
    # The last shell is only partially included. A norm test would be wrong.
    coords = 2 * points
    if (
        not np.all(np.isfinite(coords))
        or np.any(np.abs(coords) > 32767)
        or np.any(coords != np.rint(coords))
    ):
        raise ValueError("cannot encode these coordinates")
    coords = coords.astype(np.int16)
    if np.any(coords.sum(axis=1) % 4) or np.any(coords % 2 != coords[:, :1] % 2):
        raise ValueError("point outside E8")
    core = {row.tobytes(): i for i, row in enumerate(e8_core())}
    idx = np.array([core.get(row.tobytes(), -1) for row in coords])
    escape = np.flatnonzero(idx < 0)
    # int32 positions plus 8 int16 doubled coordinates = 20 bytes per escape.
    return {
        "codes": np.maximum(idx, 0).astype(np.uint16),
        "positions": escape.astype(np.int32),
        "coordinates": coords[escape],
    }


def decode_e8(t):
    doubled = e8_core()[t["codes"]].copy()
    doubled[t["positions"]] = t["coordinates"]
    return doubled * 0.5


def block_ldl(w, x, table):
    """Process eight columns at a time and compensate the remaining blocks."""
    upper = inverse_factor(x)
    work = w.copy()
    codes = []
    for j in range(0, WIDTH, 8):
        sl = slice(j, j + 8)
        idx = nearest(work[:, sl], table)
        codes.append(idx)
        err = np.linalg.solve(upper[sl, sl].T, (work[:, sl] - table[idx]).T)
        work[:, j + 8 :] -= err.T @ upper[sl, j + 8 :]
    return np.stack(codes, axis=1).astype(np.uint16).ravel()


def lattice(w, calibration, rng, qat):
    si, so = signs(rng.standard_normal((2, WIDTH)))
    h = hadamard(WIDTH)
    mixed = rotate(w, si, so)
    x = (calibration * si) @ h.T
    scale = half(np.sqrt(np.mean(mixed**2)) / 0.9)
    common = dict(
        in_sign=pack(si > 0, 1),
        out_sign=pack(so > 0, 1),
        scale=np.array([scale], np.float16),
    )
    table = e8_core() * 0.5 if qat else e8p()
    indices = block_ldl(mixed / scale, x, table)
    if not qat:
        yield dict(common, codes=indices)
        return

    latent = table[indices].reshape(w.shape)
    yield dict(common, **encode_e8(latent.reshape(-1, 8)))
    # Keep the rotation and scalar fixed. The identity STE updates shadow
    # weights in normalized coordinates using a linear teacher loss.
    gram = x.T @ x / len(x)
    rate = 0.9 / np.linalg.eigvalsh(gram)[-1]
    for _ in range(24):
        hard = project_e8(latent.reshape(-1, 8)).reshape(w.shape)
        grad = (hard - mixed / scale) @ gram
        latent -= rate * grad
    final = project_e8(latent.reshape(-1, 8))
    packed = encode_e8(final)
    np.testing.assert_array_equal(decode_e8(packed), final)
    yield dict(common, **packed)


def decode_lattice(t):
    codes = decode_e8(t) if "positions" in t else e8p()[t["codes"]]
    si, so = [2 * unpack(t[k], 1, (WIDTH,)) - 1 for k in ("in_sign", "out_sign")]
    w = codes.reshape(WIDTH, WIDTH) * float(t["scale"][0])
    h = hadamard(WIDTH)
    return (h.T @ w @ h) * so[:, None] * si
