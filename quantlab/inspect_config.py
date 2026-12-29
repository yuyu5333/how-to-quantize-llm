"""Read a local model config as JSON without loading model code or weights."""

import argparse
import json
from pathlib import Path


def routed_layers(text):
    """Interpret an explicit binary layer mask or a dense prefix with unit frequency."""
    depth = text.get("num_hidden_layers")
    freq = text.get("moe_layer_freq")
    if not isinstance(depth, int) or depth < 1:
        return None
    if isinstance(freq, list):
        if len(freq) != depth or any(x not in (0, 1) for x in freq):
            return None
        return sum(freq)
    dense = text.get("first_k_dense_replace")
    if freq == 1 and isinstance(dense, int) and 0 <= dense <= depth:
        return depth - dense
    return None


def inspect(config):
    """Extract only recognized fields. Leave unspecified or ambiguous layouts open."""
    text = config.get("text_config", config)
    count = text.get("n_routed_experts", text.get("num_local_experts"))
    layers = routed_layers(text)
    result = {
        "text_config": "nested" if "text_config" in config else "top-level",
        "vision_config_present": "vision_config" in config,
        "experts_per_layer": count,
        "selected_per_token": text.get("num_experts_per_tok"),
        "routed_layers": layers,
        "expert_instances": layers * count
        if layers is not None and isinstance(count, int)
        else None,
    }
    formats = []
    for location, section in [("root", config), ("text", text)]:
        if location == "text" and text is config:
            continue
        if "expert_dtype" in section:
            result[f"{location}_expert_dtype"] = section["expert_dtype"]
        quant = section.get("quantization_config")
        if not isinstance(quant, dict):
            continue
        entry = {"location": location}
        for key in ("quant_method", "format", "weight_block_size", "scale_fmt"):
            if key in quant:
                entry[key] = quant[key]
        for group in (quant.get("config_groups") or {}).values():
            weights = group.get("weights") or {}
            entry.setdefault("weight_groups", []).append(
                {
                    k: weights[k]
                    for k in ("num_bits", "type", "group_size")
                    if k in weights
                }
            )
        formats.append(entry)
    result["declared_quantization"] = formats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="path to config.json")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as f:
        config = json.load(f)
    print(json.dumps(inspect(config), indent=2))


if __name__ == "__main__":
    main()
