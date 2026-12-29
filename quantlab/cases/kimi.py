"""Compare provenance paths into identical four-bit destination layouts."""

from ..inspect_config import inspect
from .common import Study, errors, int4, payload, project, relative_error, vectors


def run(fields):
    quant = inspect(fields)["declared_quantization"][0]
    group = quant["weight_groups"][0]
    if group.get("symmetric") is not True:
        raise ValueError("The signed INT4 example requires symmetric=true")
    if quant.get("quant_method") != "compressed-tensors" or group["group_size"] != 32:
        raise ValueError("Expected quant_method=compressed-tensors and group_size=32")
    if (quant["location"], quant["format"], group["num_bits"], group["type"]) != (
        "text",
        "pack-quantized",
        4,
        "int",
    ):
        raise ValueError("Expected packed text weights")
    size = group["group_size"]
    weights = vectors(21, 24, 4 * size)
    inputs = vectors(22, 16, 4 * size)
    reference = project(weights, inputs)
    packed = int4(weights, size)
    decoded = [row.decode() for row in packed]
    first = project(decoded, inputs)
    results, observations = [], []
    for name, rows in (
        (f"Original / {size}", packed),
        (f"Repack / {size}", int4(decoded, size)),
        (f"Direct / {size * 2}", int4(weights, size * 2)),
        (f"Via INT4 / {size * 2}", int4(decoded, size * 2)),
        (f"Direct / {size * 4}", int4(weights, size * 4)),
        (f"Via INT4 / {size * 4}", int4(decoded, size * 4)),
    ):
        trial = []
        actual = project([row.decode() for row in rows], inputs)
        for i, (ref, start, end) in enumerate(zip(reference, first, actual)):
            change = errors(start, end)
            trial.append(
                {
                    "variant": name,
                    "probe": i,
                    **errors(ref, end),
                    "change_from_packed": change["squared_error"],
                    "packed_energy": change["reference_energy"],
                }
            )
        observations.extend(trial)
        delta = relative_error(
            [
                {
                    "squared_error": t["change_from_packed"],
                    "reference_energy": t["packed_energy"],
                }
                for t in trial
            ]
        )
        results.append(
            {
                "Path": name,
                "Weight bytes": payload(rows),
                "Vs FP16 (%)": relative_error(trial),
                "Vs original (%)": delta,
            }
        )
    return Study(
        "Kimi-K2.5 / Requantizing packed weights",
        "Synthetic text projection. Compare each path with the same FP16 source.",
        ("Weight bytes", "Vs FP16 (%)"),
        results,
        observations,
    )
