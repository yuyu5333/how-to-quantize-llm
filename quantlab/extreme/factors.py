"""Binary factors and rotations. These solvers operate on one synthetic layer."""

import numpy as np

from . import WIDTH
from .codec import half, pack, signs, unpack

RANK = 64
SIDE = 16


def polar(matrix):
    u, _, vt = np.linalg.svd(matrix, full_matrices=False)
    return u @ vt


def centers(x):
    """One symmetric two-component Gaussian mixture per centered row."""
    c = np.abs(x).mean(axis=1, keepdims=True)
    energy = (x * x).mean(axis=1, keepdims=True)
    for _ in range(3):
        var = np.maximum(energy - c * c, 1e-10)
        expectation = np.tanh(x * c / var)
        c = (x * expectation).mean(axis=1, keepdims=True)
    return c, np.maximum(energy - c * c, 1e-10)


def centered(x):
    return x - x.mean(axis=1, keepdims=True)


def mixture_step(x):
    # Negative gradient of the symmetric mixture loss at fixed centers and
    # variances, with one step bounded by the smallest row variance.
    z = centered(x)
    c, var = centers(z)
    direction = centered((c * np.tanh(z * c / var) - z) / var)
    return var.min() * direction


def binary(w):
    return dict(codes=pack(w >= 0, 1), scale=np.abs(w).mean(axis=1).astype(np.float16))


def bwla(w, rng):
    # Two small orthogonal factors. Fit a local quadratic target by alternating
    # Procrustes updates. Use the serialized rotations to form the final grid.
    a, b = [polar(rng.standard_normal((SIDE, SIDE))) for _ in range(2)]
    blocks = w.reshape(WIDTH, SIDE, SIDE)
    for _ in range(8):
        x = w @ np.kron(a, b)
        target = (x + mixture_step(x)).reshape(blocks.shape)
        a = polar(((blocks @ b) @ target.transpose(0, 2, 1)).sum(axis=0))
        b = polar(((blocks.transpose(0, 2, 1) @ a) @ target).sum(axis=0))
    a, b = half(a), half(b)
    x = w @ np.kron(a, b)

    def encode(z):
        offset = half(z.mean(axis=1))
        return dict(
            binary(z - offset[:, None]),
            offset=offset.astype(np.float16),
            left=a.astype(np.float16),
            right=b.astype(np.float16),
        )

    yield encode(x)
    # Rank-two proximal correction in rotated coordinates. One rank-constrained
    # SVD per step. The final residual is decoded from two separate FP16 factors.
    correction = np.zeros_like(x)
    for _ in range(5):
        y = correction - mixture_step(x - correction)
        u, s, vt = np.linalg.svd(y, full_matrices=False)
        left, right = u[:, :2] * s[:2], vt[:2]
        correction = left @ right
    left, right = half(left), half(right)
    yield dict(
        encode(x - left @ right), u=left.astype(np.float16), v=right.astype(np.float16)
    )


def decode_binary(t):
    w = (2 * unpack(t["codes"], 1, (WIDTH, WIDTH)) - 1) * t["scale"][:, None].astype(
        float
    )
    if "left" in t:
        w += t["offset"][:, None]
    if "u" in t:
        w += t["u"].astype(float) @ t["v"].astype(float)
    return w


def rotation(t):
    return np.kron(t["left"].astype(float), t["right"].astype(float))


def kl_statistics(x, delta):
    """Fit both Kronecker statistics without constructing a 65536-square matrix."""

    def update(data, partner, metric):
        projected = np.linalg.solve(metric, partner.T).T
        weights = np.sum(partner * projected, axis=1) / partner.shape[1]
        stat = (data.T * weights) @ data / len(data)
        return stat / np.diag(stat).mean()

    a = np.eye(x.shape[1])
    for _ in range(3):
        g = update(delta, x, a)
        a = update(x, delta, g)
    return a, g


def precondition(stat):
    """Shrink, transport into scaled coordinates and temper eigenvalues."""
    n = stat.shape[0]
    shrunk = 0.8 * stat + 0.2 * np.diag(stat).mean() * np.eye(n)
    d = np.sqrt(np.diag(shrunk))
    values, vectors = np.linalg.eigh(shrunk / np.outer(d, d))
    values = np.sqrt(np.maximum(values, 0))
    return d, (values / values.mean(), vectors)


def solve_metric(left, right, rhs, penalty):
    """Solve L X R + penalty X = rhs via two small eigensystems."""
    c, q = left
    lam, s = np.linalg.eigh(right)
    y = (q.T @ rhs @ s) / (np.outer(c, np.maximum(lam, 0)) + penalty)
    return q @ y @ s.T


def svid(x):
    """Keep the signs and fit a rank-one magnitude."""
    u, s, vt = np.linalg.svd(np.abs(x), full_matrices=False)
    return signs(x) * np.abs(np.outer(u[:, 0] * s[0], vt[0]))


def subbit(w, x, delta, dense):
    # Compare the same rank, scales, number of updates and projection rule.
    if dense:
        a, g = kl_statistics(x, delta)
    else:
        a = np.diag(np.mean(x**2, axis=0))
        g = np.diag(np.mean(delta**2, axis=0))
    di, input_metric = precondition(a)
    do, output_metric = precondition(g)
    target = do[:, None] * w * di
    # A single scalar normalization keeps the fixed penalty schedule meaningful.
    rms = np.sqrt(np.mean(target**2))
    target /= rms
    c, q = input_metric
    b, p = output_metric
    a = (q * c) @ q.T
    g = (p * b) @ p.T
    m = g @ target @ a
    u, s, vt = np.linalg.svd(target, full_matrices=False)
    u, v = u[:, :RANK] * np.sqrt(s[:RANK]), vt.T[:, :RANK] * np.sqrt(s[:RANK])
    zu, zv = svid(u), svid(v)
    du, dv = np.zeros_like(u), np.zeros_like(v)
    for rho in np.linspace(1, 24, 16):
        u = solve_metric(
            output_metric, v.T @ a @ v, m @ v + rho * (zu - du), rho + 0.01
        )
        v = solve_metric(
            input_metric, u.T @ g @ u, m.T @ u + rho * (zv - dv), rho + 0.01
        )
        pu, pv = u + du, v + dv
        zu, zv = svid(pu), svid(pv)
        du, dv = pu - zu, pv - zv
    pu = pu / do[:, None] * np.sqrt(rms)
    pv = pv / di[:, None] * np.sqrt(rms)
    eta = np.sqrt(np.linalg.norm(pv) / np.linalg.norm(pu))
    return dict(
        u_sign=pack(pu >= 0, 1),
        v_sign=pack(pv >= 0, 1),
        output_scale=(eta * np.abs(pu).mean(axis=1)).astype(np.float16),
        input_scale=(np.abs(pv).mean(axis=1) / eta).astype(np.float16),
    )


def decode_factors(t):
    u, v = [2 * unpack(t[name], 1, (WIDTH, RANK)) - 1 for name in ("u_sign", "v_sign")]
    a, b = t["output_scale"].astype(float), t["input_scale"].astype(float)
    return (a[:, None] * u) @ (b[:, None] * v).T
