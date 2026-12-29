"""Deterministic, small reference calculations. No model loader is involved."""

import math
import random
from dataclasses import dataclass

from ..linear import dot, encode, fp16


@dataclass
class Study:
    title: str
    subtitle: str
    metrics: tuple[str, str]
    results: list[dict]
    observations: list[dict]


def vectors(seed, count, width):
    """Dyadic inputs with a different magnitude and one peak per 32 entries."""
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        row = []
        while len(row) < width:
            unit = 2.0 ** rng.randrange(-9, -5)
            block = [rng.randint(-63, 63) * unit for _ in range(32)]
            block[rng.randrange(32)] = rng.choice((-1, 1)) * rng.randint(96, 255) * unit
            row.extend(block)
        rows.append(list(map(fp16, row[:width])))
    return rows


def int4(rows, group):
    return [encode(row, 4, group) for row in rows]


def payload(rows):
    return sum(len(row.weights) + len(row.scales) for row in rows)


def project(weights, inputs):
    return [[dot(row, x) for row in weights] for x in inputs]


def errors(reference, actual):
    """Retain the numerator and denominator for pooling across probes."""
    if len(reference) != len(actual):
        raise ValueError("Output lengths differ")
    sse = math.fsum((a - b) ** 2 for a, b in zip(reference, actual))
    energy = math.fsum(x * x for x in reference)
    return {"squared_error": sse, "reference_energy": energy}


def relative_error(observations):
    sse = math.fsum(row["squared_error"] for row in observations)
    energy = math.fsum(row["reference_energy"] for row in observations)
    if energy == 0:
        raise ValueError("Cannot normalize against a zero reference")
    return 100 * math.sqrt(sse / energy)
