"""Hold a companion FP8 tile fixed while varying one synthetic expert tile."""

from ..formats import E4M3, decode_element, encode, mx_scale, nearest
from .common import Study, errors, int4, payload, project, relative_error, vectors


def fp8_tile(rows):
    """Use one covering E8M0 scale for the entire rectangular tile."""
    peak = max(abs(value) for row in rows for value in row)
    scale = bytes([mx_scale(peak, E4M3[-1])])
    step = 2.0 ** (scale[0] - 127)
    data = bytes(nearest(x / step, E4M3) for row in rows for x in row)
    restored = [decode_element(q, E4M3) * step for q in data]
    return restored, len(data) + len(scale)


def run(fields):
    q = fields["quantization_config"]
    if q.get("quant_method") != "fp8" or q.get("activation_scheme") != "dynamic":
        raise ValueError("Expected quant_method=fp8 and activation_scheme=dynamic")
    if (fields["expert_dtype"], q["fmt"], q["scale_fmt"]) != ("fp4", "e4m3", "ue8m0"):
        raise ValueError("Expected the published mixed-precision declarations")
    if q["weight_block_size"] != [128, 128]:
        raise ValueError("The two-tile example requires weight_block_size=[128, 128]")
    m, k = q["weight_block_size"]
    expert = vectors(11, m, k)
    companion = vectors(12, m, k)
    probes = vectors(13, 8, k)
    reference = project(expert, probes)
    restored, fixed = fp8_tile(companion)
    companion_error = relative_error(
        [errors([v for row in companion for v in row], restored)]
    )
    mx = [encode(w, "mxfp4") for w in expert]
    alternatives = [
        ("FP16 expert", expert, m * k * 2, 0),
        (
            "MXFP4",
            [r.decode() for r in mx],
            sum(len(r.data) for r in mx),
            sum(len(r.scales) for r in mx),
        ),
    ]
    for group in (128, 64, 32):
        rows = int4(expert, group)
        scales = sum(len(r.scales) for r in rows)
        alternatives.append(
            (
                f"INT4 / {group}",
                [r.decode() for r in rows],
                payload(rows) - scales,
                scales,
            )
        )

    results, observations = [], []
    for name, decoded, codes, scales in alternatives:
        trial = [
            {"variant": name, "probe": i, **errors(y, z)}
            for i, (y, z) in enumerate(zip(reference, project(decoded, probes)))
        ]
        observations.extend(trial)
        results.append(
            {
                "Expert": name,
                "Codes (B)": codes,
                "Scales (B)": scales,
                "Pair bytes": codes + scales + fixed,
                "Expert error (%)": relative_error(trial),
            }
        )
    return Study(
        "DeepSeek-V4-Flash / Two precision domains",
        f"Synthetic tiles, {m} × {k} each. The FP8 tile uses {fixed:,} bytes with {companion_error:.2f}% weight error.",
        ("Pair bytes", "Expert error (%)"),
        results,
        observations,
    )
