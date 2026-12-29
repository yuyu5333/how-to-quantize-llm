"""Extract one linear weight from a local safetensors shard and pack it as INT4."""

import argparse
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open


def pack_matrix(weight: np.ndarray, group_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized version of linear.encode, with groups restarting on each row."""
    if weight.ndim != 2 or not weight.size or group_size <= 0:
        raise ValueError("Expected a nonempty matrix and positive group size")
    if weight.dtype not in (np.float16, ml_dtypes.bfloat16, np.float32):
        raise ValueError("Use unpacked FP16, BF16 or FP32 source weights")
    if not np.isfinite(weight).all():
        raise ValueError("Non-finite source weights")
    rows, width = weight.shape
    group_size = min(group_size, width)
    pad = -width % group_size
    padded = np.pad(weight.astype(np.float32), ((0, 0), (0, pad)))
    blocks = padded.reshape(rows, -1, group_size)
    peaks = np.max(np.abs(blocks), axis=-1)
    if peaks.max() > 65504 * 7:
        raise ValueError("A scale would overflow FP16")
    scale = np.where(peaks == 0, 1, np.maximum(peaks / 7, 2.0**-24)).astype(np.float16)
    codes = np.rint(blocks / scale[..., None]).clip(-7, 7).astype(np.int8)
    # Remove group padding before pairing adjacent codes, even across row boundaries.
    flat = codes.reshape(rows, -1)[:, :width].flatten().view(np.uint8) & 15
    if flat.size % 2:
        flat = np.append(flat, np.uint8(0))
    return flat[::2] | (flat[1::2] << 4), scale


def restore(path: Path) -> np.ndarray:
    """Read a teaching archive produced below and reconstruct floating-point weights."""
    with np.load(path, allow_pickle=False) as archive:
        packed = archive["packed"]
        rows, width = archive["shape"]
        scales = archive["scales"]
        group = int(archive["group_size"])
    codes = np.empty(packed.size * 2, dtype=np.int8)
    codes[::2], codes[1::2] = packed & 15, packed >> 4
    codes[codes >= 8] -= 16
    weights = codes[: rows * width].reshape(rows, width).astype(np.float32)
    weights *= scales[:, np.arange(width) // group]
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--key", help="omit to list two-dimensional tensor names")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.key) != bool(args.output):
        parser.error("supply --key and --output together")
    with safe_open(str(args.shard), framework="numpy") as source:
        names = source.keys()
        if not args.key:
            for key in names:
                shape = source.get_slice(key).get_shape()
                if len(shape) == 2:
                    print(key, shape)
            return
        if args.key not in names:
            parser.error("tensor missing from this shard")
        weight = source.get_tensor(args.key)
    packed, scales = pack_matrix(weight, args.group_size)
    with args.output.open("xb") as f:
        np.savez(
            f,
            packed=packed,
            scales=scales,
            shape=weight.shape,
            group_size=args.group_size,
            key=args.key,
        )
    print(f"Source tensor      {weight.nbytes:12,d} B")
    print(f"Codes and scales   {packed.nbytes + scales.nbytes:12,d} B")
    print(f"Complete archive   {args.output.stat().st_size:12,d} B")


if __name__ == "__main__":
    main()
