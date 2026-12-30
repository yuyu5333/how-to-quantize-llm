"""Isolate a one-byte MXFP4 scale change on a deterministic synthetic tile."""

import argparse
import math
from bisect import bisect_left
from dataclasses import replace

from .cases.common import errors, project, relative_error, vectors
from .formats import E2M1, Encoded, encode, nearest

BLOCK = 32
FOCUS = 287  # Zero-based block index in the flattened 128 x 128 tile.
LIMITS = tuple(math.ldexp(6.0, b - 127) for b in range(255))


def covering_byte(peak):
    """Smallest finite E8M0 byte whose E2M1 range covers a nonnegative peak."""
    if not 0 <= peak <= LIMITS[-1]:
        raise ValueError("Peak must be nonnegative, finite and within range")
    # The lab uses scale one for zero blocks.
    return bisect_left(LIMITS, peak) if peak else 127


def recode_block(row, values, index, byte):
    """Change one scale and re-encode just its 32 elements, low nibble first."""
    start = BLOCK * index
    step = math.ldexp(1.0, byte - 127)
    codes = [nearest(x / step, E2M1) for x in values[start : start + BLOCK]]
    data, scales = bytearray(row.data), bytearray(row.scales)
    scales[index] = byte
    for i in range(0, BLOCK, 2):
        data[(start + i) // 2] = codes[i] | (codes[i + 1] << 4)
    return replace(row, data=bytes(data), scales=bytes(scales))


def differences(reference: Encoded, trial: Encoded):
    """Count changed scale bytes, packed bytes and individual four-bit codes."""
    if len(reference.scales) != len(trial.scales) or len(reference.data) != len(
        trial.data
    ):
        raise ValueError("Payload sizes differ")
    xor = [a ^ b for a, b in zip(reference.data, trial.data)]
    return (
        sum(a != b for a, b in zip(reference.scales, trial.scales)),
        sum(x != 0 for x in xor),
        sum(bool(x & 15) + bool(x & 240) for x in xor),
    )


def output_error(row, inputs, baseline):
    flat = row.decode()
    tile = [flat[i : i + 128] for i in range(0, len(flat), 128)]
    trial = project(tile, inputs)
    return relative_error([errors(a, b) for a, b in zip(baseline, trial)])


def torch_probe(torch, values, reference, device):
    """Probe scale selection on this device. The downstream encoder stays fixed."""
    blocks = torch.tensor(values, dtype=torch.float64, device=device).reshape(-1, BLOCK)
    peaks = blocks.abs().amax(dim=1, keepdim=True)
    ratios = torch.where(peaks == 0, 1.0, peaks / 6)
    logs = torch.log2(ratios)
    exponents = torch.ceil(logs)
    # Count strictly smaller endpoints. Equality stays at the smaller scale.
    endpoints = torch.tensor(LIMITS, dtype=torch.float64, device=device)
    slots = (peaks > endpoints).sum(dim=1, keepdim=True)
    direct = torch.where(peaks == 0, 127, slots)
    if bytes(direct.flatten().tolist()) != reference.scales:
        raise RuntimeError("The device's endpoint test disagrees with the reference")
    trial = reference
    for i, byte in enumerate((exponents + 127).flatten().tolist()):
        if i == FOCUS or byte != reference.scales[i]:
            print(
                f"block {i}: peak={peaks[i].item():.17g}, "
                f"ratio={ratios[i].item():.17g}, log2={logs[i].item():.17g}, "
                f"log byte={int(byte)}, endpoint byte={reference.scales[i]}"
            )
        if byte != reference.scales[i]:
            trial = recode_block(trial, values, i, int(byte))
    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], help="also probe PyTorch scale selection"
    )
    args = parser.parse_args()
    tile = vectors(11, 128, 128)
    inputs = vectors(13, 8, 128)
    baseline = project(tile, inputs)
    flat = [x for row in tile for x in row]
    reference = encode(flat, "mxfp4")
    peaks = [max(map(abs, flat[i : i + BLOCK])) for i in range(0, len(flat), BLOCK)]
    if bytes(map(covering_byte, peaks)) != reference.scales:
        raise RuntimeError("The endpoint test disagrees with the reference")
    byte = reference.scales[FOCUS]
    print(f"Block {FOCUS} (zero-based), peak {peaks[FOCUS]}, reference byte {byte}")
    print("Changes vs. reference: scale bytes / packed bytes / element codes")
    # This is a controlled intervention, independent of the machine running it.
    rows = [
        ("Reference", reference),
        ("Force next scale", recode_block(reference, flat, FOCUS, byte + 1)),
    ]
    if args.device:
        try:
            import torch
        except ImportError:
            parser.error("--device requires PyTorch in the current environment")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("--device cuda requires an available CUDA device")
        rows.append(
            ("Local log2 probe", torch_probe(torch, flat, reference, args.device))
        )
    for label, row in rows:
        counts = " / ".join(map(str, differences(reference, row)))
        pct = output_error(row, inputs, baseline)
        print(f"{label:18} {counts:14} relative output error {pct:.5f}%")


if __name__ == "__main__":
    main()
