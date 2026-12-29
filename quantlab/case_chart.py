"""Render two independently scaled metrics as a standalone SVG."""

import math
from html import escape

PANELS = ((248, "#5de2c5"), (612, "#ffc277"))
TRACK = 212


def _number(value: float) -> str:
    if value == 0:
        return "0"
    if value < 0.001:
        return f"{value:.3g}"
    if value >= 1000:
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return f"{value:.4g}"


def _label(value, x, y, size, room, color="#f2f7fc", bold=False) -> str:
    """Constrain unusually wide labels without shrinking everyday text."""
    if not value.strip() or not value.isprintable():
        raise ValueError("Use nonempty single-line labels")
    # Estimate the width in ems for the sans-serif fallback fonts.
    ems = sum(1 if c in "MW@%mw" else 0.73 if c.isupper() else 0.58 for c in value)
    fit = ""
    if ems * size > room:
        fit = f' textLength="{room}" lengthAdjust="spacingAndGlyphs"'
    weight = ' font-weight="bold"' if bold else ""
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}"'
        f"{weight}{fit}>{escape(value)}</text>"
    )


def render_chart(title, subtitle, metrics, rows) -> str:
    """Compare two nonnegative metrics in input order, with a shared row label."""
    first, second = metrics
    rows = list(rows)
    if not rows:
        raise ValueError("Supply at least one row")
    if any(not math.isfinite(v) or v < 0 for _, a, b in rows for v in (a, b)):
        raise ValueError("Metrics must be finite and nonnegative")

    height = 180 + 46 * len(rows)
    baseline = height - 48
    description = [subtitle, f"Metrics in order are {first} and {second}."]
    description.extend(f"{key}, {_number(a)} and {_number(b)}." for key, a, b in rows)
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" '
            'role="img" aria-labelledby="title" aria-describedby="description">'
        ),
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="description">{escape(" ".join(description))}</desc>',
        f'<rect width="960" height="{height}" rx="14" fill="#101e30"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#f2f7fc">',
        _label(title, 26, 39, 25, 908, bold=True),
        _label(subtitle, 26, 67, 17, 908, "#c7d8e9"),
        '<path d="M26 86H934" stroke="#394c62"/>',
        '<text x="26" y="118" font-size="17" fill="#c7d8e9">Variant</text>',
    ]
    for i, (key, _, _) in enumerate(rows):
        svg.append(_label(key, 26, 160 + 46 * i, 17, 204))

    for col, (x, color) in enumerate(PANELS, start=1):
        metric = (first, second)[col - 1]
        limit = max(row[col] for row in rows) or 1
        svg.append(_label(metric, x, 118, 18, 320, color, bold=True))
        for i, row in enumerate(rows):
            y = 154 + 46 * i
            value = row[col]
            width = (value / limit) * TRACK
            svg.append(
                f'<rect x="{x}" y="{y - 8}" width="{TRACK}" height="16" '
                'rx="3" fill="#2a4056"/>'
            )
            if width:
                svg.append(
                    f'<rect x="{x}" y="{y - 8}" width="{width:.8g}" height="16" '
                    f'rx="3" fill="{color}"/>'
                )
            svg.append(
                f'<text x="{x + 322}" y="{y + 6}" text-anchor="end" '
                f'font-size="17">{_number(value)}</text>'
            )
        svg.extend(
            [
                f'<path d="M{x} {baseline + 5}v-5h{TRACK}v5" stroke="#7690aa" fill="none"/>',
                '<g font-size="15" fill="#bfd0e2">',
                f'<text x="{x}" y="{baseline + 26}">0</text>',
                (
                    f'<text x="{x + TRACK}" y="{baseline + 26}" '
                    f'text-anchor="end">{_number(limit)}</text>'
                ),
                "</g>",
            ]
        )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"
