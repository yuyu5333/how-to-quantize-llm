"""Inspect plain and block-scaled FP4 and FP8 codes on a CPU."""

import argparse
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass


def positive_grid(mantissa: int, bias: int, last_code: int) -> tuple[float, ...]:
    """Enumerate magnitudes in code order, stopping before any special values."""
    values = []
    for code in range(last_code + 1):
        exponent, fraction = divmod(code, 1 << mantissa)
        significand = (1 if exponent else 0) + fraction / (1 << mantissa)
        values.append(math.ldexp(significand, max(exponent, 1) - bias))
    return tuple(values)


E2M1 = positive_grid(1, 1, 7)
E4M3 = positive_grid(3, 7, 126)  # E4M3FN, max finite 448
E5M2 = positive_grid(2, 15, 123)  # max finite 57344
# Each entry gives the element grid and block size. Size 1 means unscaled.
FORMATS = {
    "fp4": (E2M1, 1),  # unscaled, no scale bytes
    "fp8": (E4M3, 1),
    "fp8-e5m2": (E5M2, 1),
    "nvfp4": (E2M1, 16),
    "mxfp4": (E2M1, 32),
    "mxfp8": (E4M3, 32),
    "mxfp8-e5m2": (E5M2, 32),
}
COMPARISON = ("fp8", "mxfp8", "fp4", "nvfp4", "mxfp4")
EXAMPLE = [0.125, -0.25, 0.75, 1.5] * 4 + [-0.5, 1.0, 3.0, 12.0] * 4


def nearest(value, grid):
    """Round to nearest, prefer even codes at ties and saturate at the endpoints."""
    magnitude = min(abs(value), grid[-1])
    index = min(range(len(grid)), key=lambda i: (abs(magnitude - grid[i]), i % 2))
    sign = 8 if grid == E2M1 else 128
    return index | sign if math.copysign(1, value) < 0 else index


def decode_element(code, grid):
    sign = 8 if grid == E2M1 else 128
    magnitude = grid[code & (sign - 1)]
    return -magnitude if code & sign else magnitude


def mx_scale(peak: float, maximum: float) -> int:
    """Return the E8M0 byte for this lab's round-up policy, clamped to finite scales."""
    if peak == 0:
        return 127  # any finite scale decodes an all-zero block, so choose 1
    if peak <= math.ldexp(maximum, -127):
        return 0
    mantissa, exponent = math.frexp(peak / maximum)
    if mantissa == 0.5:  # exact power of two
        exponent -= 1
    return max(0, min(254, exponent + 127))


@dataclass(frozen=True)
class Encoded:
    kind: str
    count: int
    data: bytes
    scales: bytes
    global_bytes: bytes

    def size(self) -> int:
        return len(self.data) + len(self.scales) + len(self.global_bytes)

    def steps(self) -> list[float]:
        if FORMATS[self.kind][1] == 1:
            return [1.0] * self.count
        if self.kind == "nvfp4":
            multiplier = struct.unpack("<f", self.global_bytes)[0]
            return [E4M3[code] / multiplier for code in self.scales]
        if 255 in self.scales:
            raise ValueError("E8M0 scale 255 represents NaN")
        return [2.0 ** (code - 127) for code in self.scales]

    def decode(self) -> list[float]:
        grid, block_size = FORMATS[self.kind]
        steps = self.steps()
        codes = list(self.data)
        if grid == E2M1:
            codes = [q for byte in self.data for q in (byte & 15, byte >> 4)]
        return [
            decode_element(code, grid) * steps[i // block_size]
            for i, code in enumerate(codes[: self.count])
        ]


def encode(values: Sequence[float], kind: str) -> Encoded:
    """Encode one logical vector, padding its final block with zeros."""
    if kind not in FORMATS:
        raise ValueError(f"Unknown format {kind}")
    if not values or not all(math.isfinite(x) and abs(x) <= 3.4e38 for x in values):
        raise ValueError("Supply finite values in the FP32 range")
    grid, block_size = FORMATS[kind]
    global_bytes = b""
    if kind == "nvfp4":
        peak = max(map(abs, values))
        multiplier = min(3.4e38, 448 * 6 / peak) if peak else 1.0
        global_bytes = struct.pack("<f", multiplier)
        multiplier = struct.unpack("<f", global_bytes)[0]

    padded = list(values) + [0.0] * (-len(values) % block_size)
    codes, scales = [], bytearray()
    for start in range(0, len(padded), block_size):
        block = padded[start : start + block_size]
        peak = max(map(abs, block))
        if kind == "nvfp4":
            local = nearest(max(2.0**-9, peak * multiplier / 6), E4M3)
            scales.append(local)
            step = E4M3[local] / multiplier
        elif kind.startswith("mx"):
            exponent_byte = mx_scale(peak, grid[-1])
            scales.append(exponent_byte)
            step = 2.0 ** (exponent_byte - 127)
        else:
            step = 1.0
        codes.extend(nearest(value / step, grid) for value in block)

    if grid == E2M1:
        if len(codes) % 2:
            codes.append(0)
        codes = [a | (b << 4) for a, b in zip(codes[::2], codes[1::2])]
    return Encoded(kind, len(values), bytes(codes), bytes(scales), global_bytes)


def reconstruction_error(
    values: Sequence[float], row: Encoded
) -> tuple[int, float, float]:
    """Return the clipped count, clipped SSE and in-range SSE in input units."""
    if len(values) != row.count:
        raise ValueError("Input and decoded lengths differ")
    grid, block = FORMATS[row.kind]
    scales = row.steps()
    clipped, in_range = [], []
    for i, (x, y) in enumerate(zip(values, row.decode())):
        # Match nearest(): a value exactly at a finite endpoint still fits.
        outside = abs(x / scales[i // block]) > grid[-1]
        (clipped if outside else in_range).append((x - y) ** 2)
    return len(clipped), math.fsum(clipped), math.fsum(in_range)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--format", choices=FORMATS, help="inspect one format in detail"
    )
    parser.add_argument(
        "--peak",
        type=float,
        default=12,
        help="set the last value in each [-0.5, 1, 3, peak] group (default 12). "
        "With this lab's MXFP4 round-up policy, 12.00 gives scale 2 and 12.01 gives 4.",
    )
    args = parser.parse_args()
    if not 0 <= args.peak <= 3.4e38:
        parser.error("choose a finite nonnegative peak within the FP32 range")
    # Four entries change together. All 32 values share one MXFP4 scale.
    values = EXAMPLE[:16] + [-0.5, 1, 3, args.peak] * 4
    print("Input (each quartet repeats four times):", values[:4], values[16:20])
    print(
        "format         code B  scale B  global B  total B  clipped       RMSE  scales (hex)"
    )
    for kind in [args.format] if args.format else COMPARISON:
        row = encode(values, kind)
        clipped, outside, inside = reconstruction_error(values, row)
        rmse = math.sqrt((outside + inside) / len(values))
        print(
            f"{kind:13} {len(row.data):7} {len(row.scales):8} {len(row.global_bytes):9}"
            f" {row.size():8} {clipped:8}  {rmse:9.5f}  {row.scales.hex(' ') or '-'}"
        )
        if args.format:
            restored = row.decode()
            print(
                f"Sum of squared errors: clipped={outside:.8g}, in-range={inside:.8g}"
            )
            if kind == "mxfp4":
                print("Format: 32 E2M1 values share one E8M0 scale.")
                print("Lab scale policy: round max(abs(x)) / 6 up to a power of two.")
                print(
                    "Element rounding: nearest E2M1 for x / scale, ties to even, saturate at ±6."
                )
            print("Data (hex):", row.data.hex(" "))
            if row.global_bytes:
                print("FP32 multiplier:", struct.unpack("<f", row.global_bytes)[0])
            print("Dequantization scales:", row.steps() if row.scales else "unscaled")
            print("Reconstructed quartets:", restored[:4], restored[16:20])
    print(
        "B = bytes. Clipped counts out-of-range inputs. RMSE includes all 32 weights."
    )


if __name__ == "__main__":
    main()
