"""Rebuild the Qwen comparison from grouped historical observations."""

import argparse
import csv
from pathlib import Path

CASE = Path(__file__).resolve().parents[1] / "cases" / "qwen-27b"


def summary():
    with (CASE / "observations.csv").open() as f:
        observations = list(csv.DictReader(f))
    with (CASE / "packages.csv").open() as f:
        packages = list(csv.DictReader(f))
    for package in packages:
        name = package["precision"]
        rows = [r for r in observations if r["precision"] == name]
        tokens = sum(int(r["tokens"]) for r in rows)
        same = sum(int(r["same_as_bf16"]) for r in rows)
        correct = sum(int(r["correct"]) for r in rows)
        nll = sum(float(r["mean_nll"]) * int(r["tokens"]) for r in rows) / tokens
        yield name, int(package["bytes"]) / 2**30, tokens, same, correct, nll


def render_chart() -> str:
    """Draw two zero-based scales so the units stay distinct."""
    data = list(summary())
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 246" role="img">',
        "<title>Qwen3.8-27B package size and top-1 agreement with BF16</title>",
        '<rect width="860" height="246" rx="12" fill="#101e30"/>',
        '<g font-family="system-ui,sans-serif" font-size="15" fill="#e6eff9">',
        '<text x="26" y="35" font-weight="bold">Qwen3.8-27B</text>',
        '<text x="158" y="35" fill="#5de2c5">Full package · GiB</text>',
        '<text x="510" y="35" fill="#ffc277">Top-1 agreement · %</text>',
    ]
    for i, (name, size, tokens, same, _, _) in enumerate(data):
        y = 73 + i * 48
        svg.append(f'<text x="26" y="{y + 5}">{name}</text>')
        for x, value, limit, color in [
            (158, size, 60, "#5de2c5"),
            (510, 100 * same / tokens, 100, "#ffc277"),
        ]:
            length = 236 * value / limit
            svg.extend(
                [
                    f'<rect x="{x}" y="{y - 7}" width="236" height="14" rx="3" fill="#29394e"/>',
                    f'<rect x="{x}" y="{y - 7}" width="{length:.2f}" height="14" rx="3" fill="{color}"/>',
                    f'<text x="{x + 308}" text-anchor="end" y="{y + 5}">{value:.2f}</text>',
                ]
            )
    svg.extend(
        [
            '<text x="26" y="221" font-size="14" fill="#bfd0e2">12 held-out prompts · 561 teacher-forced positions · Different sets of layers were quantized</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(svg) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="refresh the README chart")
    args = parser.parse_args()
    print("format     GiB   agreement   label hits    NLL")
    for name, size, n, same, correct, nll in summary():
        print(f"{name:7} {size:6.2f}  {same / n:10.2%}  {correct / n:11.2%}  {nll:.4f}")
    if args.plot:
        (CASE / "comparison.svg").write_text(render_chart(), encoding="utf-8")


if __name__ == "__main__":
    main()
