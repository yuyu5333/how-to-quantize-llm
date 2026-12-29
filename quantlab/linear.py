"""Follow a single linear output through quantization, packing and decoding."""

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

from .packing import pack_int4, unpack_int4


def fp16(value: float) -> float:
    """Round to the value that actually survives a binary16 round trip."""
    return struct.unpack("<e", struct.pack("<e", value))[0]


def quantize_group(values: Sequence[float], bits: int) -> tuple[list[int], float]:
    """Symmetric round-to-nearest with a stored FP16 scale."""
    if bits not in (4, 8):
        raise ValueError("Choose 4 or 8 bits")
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Expected a nonempty group of finite weights")
    limit = (1 << (bits - 1)) - 1
    peak = max(abs(v) for v in values)
    if peak == 0:
        return [0] * len(values), 1.0
    # The smallest positive FP16 subnormal keeps tiny groups from dividing by zero.
    scale = fp16(max(peak / limit, 2.0**-24))
    codes = [max(-limit, min(limit, round(v / scale))) for v in values]
    return codes, scale


@dataclass(frozen=True)
class Row:
    bits: int
    count: int
    group_size: int
    weights: bytes
    scales: bytes

    def codes(self) -> list[int]:
        if self.bits == 4:
            return unpack_int4(self.weights, self.count)
        return list(struct.unpack(f"<{self.count}b", self.weights))

    def decode(self) -> list[float]:
        scales = [v for (v,) in struct.iter_unpack("<e", self.scales)]
        return [q * scales[i // self.group_size] for i, q in enumerate(self.codes())]


def encode(weights: Sequence[float], bits: int, group_size: int) -> Row:
    if group_size <= 0 or not weights:
        raise ValueError("Provide weights and a positive group size")
    codes, scales = [], bytearray()
    for start in range(0, len(weights), group_size):
        group = weights[start : start + group_size]
        integers, scale = quantize_group(group, bits)
        codes.extend(integers)
        scales.extend(struct.pack("<e", scale))
    data = pack_int4(codes) if bits == 4 else struct.pack(f"<{len(codes)}b", *codes)
    return Row(bits, len(weights), group_size, data, bytes(scales))


def dot(x: Sequence[float], w: Sequence[float]) -> float:
    if len(x) != len(w):
        raise ValueError("Input and weight widths differ")
    return math.fsum(a * b for a, b in zip(x, w))
