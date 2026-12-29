"""Separate weight and activation perturbations with a fixed four-expert mix."""

import math
import struct

from ..formats import E4M3, decode_element, nearest
from ..inspect_config import inspect
from ..linear import dot
from .common import Study, errors, int4, payload, relative_error, vectors


def activation(values):
    """Return one E4M3 vector with a dynamic FP32 scale and its payload length."""
    peak = max(map(abs, values))
    scale = struct.pack("<f", peak / E4M3[-1] if peak else 1.0)
    step = struct.unpack("<f", scale)[0]
    codes = bytes(nearest(v / step, E4M3) for v in values)
    return [decode_element(c, E4M3) * step for c in codes], len(codes) + len(scale)


def mix(bank, x, active):
    """Use the same four coefficients and ordered expert IDs for every path."""
    coefficients = (0.4, 0.3, 0.2, 0.1)
    if len(active) != len(coefficients):
        raise ValueError("The example uses exactly four active experts")
    return [
        math.fsum(c * dot(bank[e][j], x) for e, c in zip(active, coefficients))
        for j in range(len(bank[0]))
    ]


def run(fields):
    meta = inspect(fields)
    if (
        meta["routed_layers"] != 57
        or fields["text_config"]["moe_layer_freq"] != [0] * 3 + [1] * 57
    ):
        raise ValueError(
            "Expected moe_layer_freq with three dense and 57 routed layers"
        )
    stored, active = meta["experts_per_layer"], meta["selected_per_token"]
    width, outputs = 128, 4
    if active != 4 or stored % active:
        raise ValueError("This schedule covers a whole bank in groups of four")
    bank = [vectors(1000 + i, outputs, width) for i in range(stored)]
    packed = [int4(expert, 32) for expert in bank]
    decoded = [[row.decode() for row in expert] for expert in packed]
    packed_bytes = sum(payload(rows) for rows in packed)
    inputs = vectors(31, stored // active, width)
    acts = [activation(x) for x in inputs]
    routes = [range(i * active, (i + 1) * active) for i in range(len(inputs))]
    refs = [mix(bank, x, route) for x, route in zip(inputs, routes)]

    results, observations = [], []
    for name, weights, size, vectors_in, input_size in (
        ("FP16 / FP16", bank, stored * outputs * width * 2, inputs, width * 2),
        (
            "FP16 / FP8",
            bank,
            stored * outputs * width * 2,
            [a[0] for a in acts],
            acts[0][1],
        ),
        ("INT4 / FP16", decoded, packed_bytes, inputs, width * 2),
        ("INT4 / FP8", decoded, packed_bytes, [a[0] for a in acts], acts[0][1]),
    ):
        trial = []
        for i, (ref, route, x) in enumerate(zip(refs, routes, vectors_in)):
            y = mix(weights, x, route)
            trial.append(
                {
                    "variant": name,
                    "probe": i,
                    "first_expert": route.start,
                    **errors(ref, y),
                    "max_abs": max(abs(a - b) for a, b in zip(ref, y)),
                }
            )
        observations.extend(trial)
        results.append(
            {
                "Weights / inputs": name,
                "Bank bytes": size,
                "Input bytes": input_size,
                "Mix error (%)": relative_error(trial),
                "Max abs": max(t["max_abs"] for t in trial),
            }
        )
    return Study(
        "MiniMax-M3 / Keep the route fixed",
        f"Synthetic expert bank. Each probe reads {active} of {stored} experts with identical mixing weights.",
        ("Bank bytes", "Mix error (%)"),
        results,
        observations,
    )
