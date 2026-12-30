"""Validate the retained measurements and render the course table."""

import math
import statistics

from ..records import rows
from . import CASE, EXPERIMENTS, SEEDS, WIDTH

ERRORS = ("weight_error", "calibration_error", "output_error", "a8_error", "a6_error")
ESCAPE_BYTES = 4 + 8 * 2  # uint32 group index and eight int16 coordinates


def escape_budget(records, counts):
    """Vary only the number of E8 overrides, keeping the stored layout fixed."""

    def payload(method):
        sizes = {int(r["payload_B"]) for r in records if r["method"] == method}
        if len(sizes) != 1:
            raise ValueError(f"expected a single payload size for {method}")
        return sizes.pop()

    base, limit = payload("e8-initial"), payload("rtn3")
    lines = [
        f"Tensor bytes only. RTN3 = {limit:,} B. E8 = {base:,} B + {ESCAPE_BYTES} B per exception.",
        "Hypothetical exceptions    E8 payload    E8 minus RTN3",
    ]
    groups = WIDTH**2 // 8
    for n in counts:
        if not 0 <= n <= groups:
            raise ValueError(f"expected 0 to {groups} exceptions")
        size = base + n * ESCAPE_BYTES
        lines.append(f"{n:>23,}  {size:>11,} B  {size - limit:>+12,} B")
    lines.append(
        "Recorded exceptions after STE: "
        + ", ".join(
            f"seed {r['seed']} = {r['escapes']}"
            for r in records
            if r["method"] == "e8-ste"
        )
    )
    return "\n".join(lines)


def read_results(folder, methods, seeds):
    names = [name for m in methods for name in EXPERIMENTS[m]]
    order = [(seed, name) for seed in seeds for name in names]
    metrics = rows(folder / "metrics.csv")
    ledger = rows(folder / "fields.csv")
    for records in (metrics, ledger):
        if [(int(r["seed"]), r["method"]) for r in records] != order:
            raise ValueError("missing or out-of-order cases")
    for r, t in zip(metrics, ledger):
        fields = {k: int(v) for k, v in t.items() if k not in ("seed", "method")}
        payload = sum(fields.values())
        code = sum(fields.get(k, 0) for k in ("codes", "u_sign", "v_sign"))
        if (
            min(fields.values()) < 0
            or code <= 0
            or payload != int(r["payload_B"])
            or code != int(r["code_B"])
            or payload - code != int(r["side_B"])
            or int(r["file_B"]) <= payload
        ):
            raise ValueError(f"bad byte count for {r['method']}")
        if r["method"].startswith("e8-") != bool(r["escapes"]):
            raise ValueError("missing or unexpected escape count")
        if r["escapes"] and (
            not 0 <= int(r["escapes"]) <= WIDTH**2 // 8
            or int(r["escapes"]) * ESCAPE_BYTES
            != fields["coordinates"] + fields["positions"]
        ):
            raise ValueError("inconsistent escape storage")
        if any(not 0 <= float(r[k]) < math.inf for k in ERRORS):
            raise ValueError("invalid relative error")
    return metrics


def table(records):
    lines = [
        "| Run | Codes B | Side B | Payload bpw | File B | Weight | Calib. | Held out | A8 | A6 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in dict.fromkeys(r["method"] for r in records):
        group = [r for r in records if r["method"] == name]

        def span(k, bpw=False):
            vals = [int(r[k]) for r in group]

            def fmt(n):
                return f"{8 * n / WIDTH**2:.4f}" if bpw else f"{n:,}"

            return (
                fmt(min(vals))
                if min(vals) == max(vals)
                else f"{fmt(min(vals))}–{fmt(max(vals))}"
            )

        errors = " | ".join(
            f"{statistics.mean(float(r[k]) for r in group):.3%}" for k in ERRORS
        )
        lines.append(
            f"| {name} | {span('code_B')} | {span('side_B')} | {span('payload_B', True)} | {span('file_B')} | {errors} |"
        )
    return "\n".join(lines)


def compare(actual):
    expected = {
        (r["seed"], r["method"]): r for r in read_results(CASE, EXPERIMENTS, SEEDS)
    }
    for r in actual:
        ref = expected[r["seed"], r["method"]]
        for k, value in r.items():
            if k in ERRORS:
                if abs(float(value) - float(ref[k])) > 0.0005:
                    raise ValueError(
                        f"{r['seed']} {r['method']} {k} differs from reference"
                    )
            elif value != ref[k]:
                raise ValueError(f"{r['seed']} {r['method']} {k} changed")


def chart(records):
    """Stack fixed-width codes and all other tensor fields on the same axis."""
    labels = [
        ("rtn2", "RTN · 2 bit"),
        ("aqlm", "AQLM"),
        ("quip", "QuIP#"),
        ("e8-initial", "E8 · initial"),
        ("e8-ste", "E8 · after STE"),
        ("rtn3", "RTN · 3 bit"),
    ]
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 466" role="img" aria-labelledby="title desc">',
        '<title id="title">How much space do two-bit indices really take?</title>',
        '<desc id="desc">Codes plus side data per original weight on a synthetic matrix. The E8 run after STE exceeds three-bit RTN due to escape records.</desc>',
        '<rect width="980" height="466" rx="18" fill="#101b2b"/>',
        '<g font-family="system-ui, sans-serif" fill="#eef5fb">',
        '<text x="32" y="44" font-size="26" font-weight="700">Where do the extra bits go?</text>',
        '<text x="32" y="75" font-size="17" fill="#b9cbe1">One 256 × 256 projection · mean tensor payload across three seeds · excludes the file header</text>',
    ]
    for x, color, label in [
        (32, "#5de2c5", "Packed codes"),
        (226, "#ffc277", "Scales, codebooks and other stored fields"),
    ]:
        items.append(f'<rect x="{x}" y="96" width="14" height="14" fill="{color}"/>')
        items.append(f'<text x="{x + 22}" y="109" font-size="16">{label}</text>')
    for tick in range(5):
        x = 220 + 150 * tick
        items.append(f'<path d="M{x} 137 V411" stroke="#35475d"/>')
        items.append(
            f'<text x="{x}" y="440" font-size="16" text-anchor="middle" fill="#b9cbe1">{tick}</text>'
        )
    items.append(
        '<text x="942" y="440" font-size="16" text-anchor="end" fill="#b9cbe1">bits / weight</text>'
    )
    for i, (k, name) in enumerate(labels):
        y = 147 + 46 * i

        def cost(column):
            return (
                8
                * statistics.mean(int(r[column]) for r in records if r["method"] == k)
                / WIDTH**2
            )

        codes, side = cost("code_B"), cost("side_B")
        items.append(f'<text x="32" y="{y + 18}" font-size="18">{name}</text>')
        items.append(
            f'<rect x="220" y="{y}" width="{150 * codes:.3f}" height="22" fill="#5de2c5"/>'
        )
        items.append(
            f'<rect x="{220 + 150 * codes:.3f}" y="{y}" width="{150 * side:.3f}" height="22" fill="#ffc277"/>'
        )
        items.append(
            f'<text x="942" y="{y + 18}" font-size="18" font-weight="600" text-anchor="end">{codes + side:.3f}</text>'
        )
    return "\n".join(items + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    print(chart(read_results(CASE, EXPERIMENTS, SEEDS)), end="")
