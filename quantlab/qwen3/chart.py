"""Render the measured 512-token tradeoff and the layer-0 shape sweep as plain SVG."""

import argparse
import math

from . import CASE
from .timings import M, SHAPES_TO_TIME, audit, micro_time, summary


def svg(timed, micro):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 588" role="img">',
        "<title>Qwen3-0.6B on one RTX 5880 Ada. Eager prefill and separate graph-replayed projections.</title>",
        '<rect width="1120" height="588" rx="15" fill="#101e30"/>',
        '<g font-family="system-ui,sans-serif" fill="#f4f7fa">',
    ]

    def text(x, y, value, size=16, fill="#f4f7fa", bold=False, anchor="start"):
        weight = "700" if bold else "400"
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{value}</text>'
        )

    def rect(x, y, w, h, color):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{color}"/>'
        )

    dim = "#b7cadd"
    text(
        30,
        40,
        "Qwen3-0.6B   /   One INT4 checkpoint, two execution paths",
        25,
        bold=True,
    )
    text(1088, 40, "RTX 5880 Ada", 17, dim, anchor="end")
    text(30, 77, "512-token prefill    ·    Eager, batch 1", 19, bold=True)
    for x, field, label, fmt in (
        (30, "wall_ms", "Wall time", "{:.2f} ms"),
        (575, "peak", "Peak allocated memory", "{:,.1f} MiB"),
    ):
        text(x, 109, label, 16, dim)
        pair = [summary(timed, v, "prefill", 512)[field] for v in ("V6", "V8")]
        for i, value in enumerate(pair):
            y = 124 + 34 * i
            text(x, y + 15, ("V6 dense", "V8 packed")[i], 16)
            rect(
                x + 106,
                y,
                round(255 * value / max(pair)),
                19,
                ("#8ebdfc", "#e9b45e")[i],
            )
            text(
                x + 375,
                y + 15,
                fmt.format(value / 2**20 if field == "peak" else value),
                16,
                bold=True,
            )
    rect(30, 204, 1060, 1, "#405066")
    text(
        30,
        244,
        "Isolated projections    ·    V6 time divided by V8 time",
        19,
        bold=True,
    )
    text(
        1088,
        244,
        "Teal above 1 means faster packed execution",
        16,
        "#78e9d3",
        anchor="end",
    )
    text(30, 278, "Input rows", 16, dim)
    left, step = 143, 68
    for j, m in enumerate(M):
        text(left + j * step + 32, 278, m, 16, dim, True, "middle")
    for i, (layer, label) in enumerate(
        zip(SHAPES_TO_TIME, ("Q", "K", "O", "Gate", "Down"))
    ):
        y = 291 + i * 44
        text(30, y + 25, label, 17, bold=True)
        for j, m in enumerate(M):
            x = left + j * step
            a, b = [micro_time(micro, layer, m, v) for v in ("V6", "V8")]
            ratio = a / b
            # A symmetric log scale treats a doubling and a halving equally.
            base = (39, 55, 74)
            target = (5, 111, 100) if ratio > 1 else (146, 60, 62)
            u = min(1, abs(math.log2(ratio)))
            color = "#" + "".join(
                f"{round(lo + (hi - lo) * u):02x}" for lo, hi in zip(base, target)
            )
            rect(x, y, 64, 39, color)
            text(x + 32, y + 25, f"{ratio:.2f}×", 15, anchor="middle")
    text(
        30,
        541,
        "Each cell compares one CUDA Graph projection at the same shape and weights. Red below 1 means slower packed execution.",
        16,
        dim,
    )
    text(
        30,
        568,
        "The bars use whole-model measurements. The cells exclude attention, cache updates, the output head and eager dispatch.",
        16,
        dim,
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="regenerate the published chart"
    )
    args = parser.parse_args()
    timed, _, micro = audit(CASE / "performance", CASE / "quality")
    result = svg(timed, micro).encode("utf-8")
    path = CASE / "inference.svg"
    if args.write:
        path.write_bytes(result)
    if result != path.read_bytes():
        parser.error("stale inference chart")
    print("Verified eager bars and all 70 isolated comparisons.")


if __name__ == "__main__":
    main()
