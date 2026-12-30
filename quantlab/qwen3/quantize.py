"""Small, explicit W8/W4 solvers. All scores are computed on the BF16 teacher's inputs."""

import torch

GROUP = 128
CLIPS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)
EXPONENTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def pack(codes):
    """Store the even position in the high nibble, offset by 8 for the CUDA packer."""
    if (
        codes.dtype != torch.int8
        or codes.shape[-1] % 2
        or ((codes < -7) | (codes > 7)).any()
    ):
        raise ValueError("expected pairs of signed codes in [-7, 7]")
    u = (codes + 8).to(torch.uint8)
    packed = (u[..., ::2] << 4) | u[..., 1::2]
    if not torch.equal(unpack(packed), codes):
        raise ValueError("integer codes changed during nibble packing")
    return packed


def unpack(data):
    nibbles = torch.stack((data >> 4, data & 15), dim=-1).flatten(-2)
    return nibbles.to(torch.int8) - 8


def step(peak, limit):
    # Choose and round the stored step *before* choosing any code.
    return torch.where(peak > 0, peak / limit, 1.0).bfloat16()


def round_codes(w, scale, limit):
    return (w / scale.float()).round().clamp_(-limit, limit).to(torch.int8)


def rtn(w, version):
    if version in ("V1", "V2"):
        peak = w.abs().amax() if version == "V1" else w.abs().amax(1, keepdim=True)
        scales = step(peak.reshape(-1, 1), 127)
        return {"codes": round_codes(w, scales, 127), "scales": scales}
    if version != "V3":
        raise ValueError(version)
    groups = w.unflatten(1, (-1, GROUP))
    scales = step(groups.abs().amax(2), 7)
    codes = round_codes(groups, scales.unsqueeze(-1), 7)
    return {"codes": pack(codes.flatten(1)), "scales": scales}


def decode(record):
    """Materialize exactly the BF16 matrix consumed by V0–V6 dense inference."""
    data, scales = record["codes"], record["scales"]
    if data.dtype == torch.int8:
        return (data.float() * scales.float()).bfloat16()
    codes = unpack(data).unflatten(1, (-1, GROUP))
    w = (codes.float() * scales.float().unsqueeze(-1)).flatten(1)
    if "gain" in record:
        w = w / record["gain"].float()
    return w.bfloat16()


def clip(w, blocks, gain):
    """Minimize group output error with the matching diagonal block of X^T X."""
    source = w.unflatten(1, (-1, GROUP))
    g = gain.float().reshape(1, -1, GROUP)
    scaled = source * g
    peak = scaled.abs().amax(2, keepdim=True)
    best = torch.full_like(peak, torch.inf)
    scales = torch.zeros_like(peak, dtype=torch.bfloat16)
    for ratio in CLIPS:
        s = step(peak * ratio, 7)
        q = round_codes(scaled, s, 7)
        # Round once at the same point as decode(). Cross-group terms are
        # omitted here and included again when comparing the gain vectors.
        error = (q.float() * s.float() / g).bfloat16().float() - source
        cost = (torch.bmm(error.transpose(0, 1), blocks).transpose(0, 1) * error).sum(
            2, keepdim=True
        )
        scales = torch.where(cost < best, s, scales)
        best = torch.minimum(cost, best)
    codes = round_codes(scaled, scales, 7)
    return {"codes": pack(codes.flatten(1)), "scales": scales.squeeze(2)}


def gptq(w, h, scales):
    """Natural-order GPTQ with fixed V3 steps and 128-column lazy updates."""
    damped = h.clone()
    damped.diagonal().add_(0.01 * h.diagonal().mean().clamp_min(1e-9))
    inv = torch.cholesky_inverse(torch.linalg.cholesky(damped))
    upper = torch.linalg.cholesky(inv, upper=True)
    work = w.clone()
    codes = torch.empty_like(w, dtype=torch.int8)
    for start in range(0, w.shape[1], GROUP):
        stop = start + GROUP
        tile = work[:, start:stop].contiguous()
        errors = torch.empty_like(tile)
        scale = scales[:, start // GROUP].float()
        for k in range(GROUP):
            j = start + k
            col = tile[:, k]
            q = (col / scale).round().clamp_(-7, 7)
            codes[:, j] = q
            # Propagate the error actually incurred by the BF16 reconstruction.
            err = (col - (q * scale).bfloat16().float()) / upper[j, j]
            errors[:, k] = err
            if k + 1 < GROUP:
                tile[:, k + 1 :].addcmul_(
                    err[:, None], upper[j, j + 1 : stop], value=-1
                )
        if stop < work.shape[1]:
            work[:, stop:].addmm_(errors, upper[start:stop, stop:], alpha=-1)
    return {"codes": pack(codes), "scales": scales}


def fit(w, x):
    """Fit the six independent variants of one projection using only training inputs."""
    w = w.float()
    x = x.float()
    h = (x.T @ x) / len(x)
    groups = w.shape[1] // GROUP
    blocks = (
        h.reshape(groups, GROUP, groups, GROUP)
        .diagonal(dim1=0, dim2=2)
        .movedim(-1, 0)
        .contiguous()
    )
    result = {v: rtn(w, v) for v in ("V1", "V2", "V3")}
    amplitude = x.abs().mean(0).clamp_min(1e-6)
    best_loss = float("inf")
    for alpha in EXPONENTS:
        a = amplitude.pow(alpha)
        gain = (a / (a.min() * a.max()).sqrt()).bfloat16()
        candidate = clip(w, blocks, gain)
        if alpha == 0:
            result["V4"] = candidate
        record = dict(candidate, gain=gain)
        error = decode(record).float() - w
        loss = ((error @ h) * error).sum(dtype=torch.float64).item()
        if loss < best_loss:
            best_loss, best = loss, record
    result["V5"] = best
    result["V6"] = gptq(w, h, result["V3"]["scales"])
    return result
