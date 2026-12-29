"""Count logical weight and scale bytes for complete, unpadded matrices."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    bits: int
    block: tuple[int, int] = (1, 1)
    block_bytes: int = 0
    tensor_bytes: int = 0

    def payload(self, rows: int, cols: int) -> tuple[int, int] | None:
        """Return (element bytes, scale bytes), or None for an incomplete block."""
        if rows < 1 or cols < 1:
            raise ValueError("Matrix dimensions must be positive")
        h, w = self.block
        if rows % h or cols % w:
            return None
        elements = (rows * cols * self.bits + 7) // 8
        scales = (rows // h) * (cols // w) * self.block_bytes + self.tensor_bytes
        return elements, scales


# The integer rows share a symmetric scheme with one FP16 scale per group.
LAYOUTS = {
    "bf16": Layout(16),
    "int8": Layout(8, (1, 32), 2),
    "int4": Layout(4, (1, 32), 2),
    "fp8": Layout(8),
    "fp8-tensor": Layout(8, tensor_bytes=4),
    "fp8-1d": Layout(8, (1, 128), 4),
    "fp8-2d": Layout(8, (128, 128), 4),
    "mxfp8": Layout(8, (1, 32), 1),
    "fp4": Layout(4),
    "nvfp4": Layout(4, (1, 16), 1, 4),
    "mxfp4": Layout(4, (1, 32), 1),
}


def comparison():
    """Use a full matrix for all ratios, including any per-tensor metadata."""
    baseline = sum(LAYOUTS["bf16"].payload(256, 256))
    for name, layout in LAYOUTS.items():
        small = layout.payload(1, 32)
        data, scales = layout.payload(256, 256)
        total = data + scales
        yield (
            name,
            sum(small) if small else None,
            data,
            scales,
            total,
            100 * total / baseline,
        )


def main():
    print("Weight storage in bytes. Data, scales and BF16 ratios refer to 256 x 256.")
    print("layout          1x32      data    scales    256x256    of BF16")
    for name, small, data, scales, total, percent in comparison():
        print(
            f"{name:13} {small or '-':>6} {data:9,} {scales:9,} {total:10,} {percent:9.4f}%"
        )


if __name__ == "__main__":
    main()
