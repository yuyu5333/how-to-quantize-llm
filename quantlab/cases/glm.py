"""Exercise expert selection on a mixed split/fused index with known truth."""

import re

from ..inspect_config import inspect
from .common import Study

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
ROUTED = re.compile(r"routed\.(?:[0-9]+|stack)\.(?:gate|up|down)_proj")


def inventory(fields, layer):
    """Yield a local key, its logical multiplicity and independent eligibility."""
    yield "attention.index_proj", 1, False
    if layer < fields["first_k_dense_replace"]:
        for proj in PROJECTIONS:
            yield f"dense.{proj}", 1, False
        return
    yield "router.weight", 1, False
    for proj in PROJECTIONS:
        yield f"shared.{proj}", fields["n_shared_experts"], False
    count = fields["n_routed_experts"]
    for proj in PROJECTIONS:
        if layer % 3 == 0:
            yield f"routed.stack.{proj}", count, True
        else:
            for expert in range(count):
                yield f"routed.{expert}.{proj}", 1, True


def run(fields):
    if fields.get("moe_layer_freq") != 1:
        raise ValueError(
            "This inventory assumes moe_layer_freq=1 after the dense prefix"
        )
    policies = {
        "Projection suffix": lambda key: key.endswith("_proj"),
        "Shared or routed": lambda key: key.startswith(("shared.", "routed.")),
        "Numbered only": lambda key: (
            key.startswith("routed.") and key.split(".")[1].isdigit()
        ),
        "Split and stacked": lambda key: ROUTED.fullmatch(key) is not None,
    }
    expected = inspect(fields)["expert_instances"] * len(PROJECTIONS)
    width, height = fields["hidden_size"], fields["moe_intermediate_size"]
    if width % 32 or height % 32:
        raise ValueError("This estimate requires complete groups in either orientation")
    elements = width * height
    packed = elements // 2 + 2 * (elements // 32)
    results, observations = [], []
    layers = [list(inventory(fields, i)) for i in range(fields["num_hidden_layers"])]
    for name, accepts in policies.items():
        trial = []
        for layer, entries in enumerate(layers):
            selected = hits = missed = spill = 0
            for key, replicas, wanted in entries:
                if accepts(key):
                    selected += 1
                    if wanted:
                        hits += replicas
                    else:
                        spill += replicas
                elif wanted:
                    missed += replicas
            trial.append(
                {
                    "variant": name,
                    "layer": layer,
                    "selected_keys": selected,
                    "routed_hits": hits,
                    "missed": missed,
                    "spill": spill,
                }
            )
        observations.extend(trial)
        hits = sum(t["routed_hits"] for t in trial)
        missed = sum(t["missed"] for t in trial)
        if hits + missed != expected:
            raise ValueError("Manifest does not reconcile with the public expert count")
        results.append(
            {
                "Policy": name,
                "Keys": sum(t["selected_keys"] for t in trial),
                "Routed hits": hits,
                "Missed": missed,
                "Spill": sum(t["spill"] for t in trial),
                "Routed GiB": (hits * packed + missed * 2 * elements) / 2**30,
            }
        )
    return Study(
        "GLM-5.1 / Audit expert coverage",
        "Synthetic index. Count logical matrices, including all experts inside a stack.",
        ("Missed", "Spill"),
        results,
        observations,
    )
