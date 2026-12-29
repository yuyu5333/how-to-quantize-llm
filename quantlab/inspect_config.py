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
    if not isinstance(config, dict):
        raise TypeError("Expected a JSON object")
    excerpt = isinstance(config.get("url"), str) and isinstance(
        config.get("fields"), dict
    )
    if excerpt:
        config = config["fields"]
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise TypeError("Expected text_config to be an object")
    vision = "vision_config" in config
    count = text.get("n_routed_experts", text.get("num_local_experts"))
    layers = routed_layers(text)
    result = {
        "input_kind": "excerpt" if excerpt else "config",
        "text_config": "nested" if "text_config" in config else "top-level",
        "vision_config_present": None if excerpt and not vision else vision,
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
        entry = {}
        for key in (
            "quant_method",
            "format",
            "fmt",
            "weight_block_size",
            "scale_fmt",
            "activation_scheme",
            "ignore",
            "exclusions",
            "modules_to_not_convert",
        ):
            if key in quant:
                entry[key] = quant[key]
        groups = []
        for group in (quant.get("config_groups") or {}).values():
            weights = group.get("weights") or {}
            group_fields = {
                k: weights[k]
                for k in ("num_bits", "type", "group_size", "symmetric")
                if k in weights
            }
            groups.append(group_fields)
        if groups and (entry or any(groups)):
            entry["weight_groups"] = groups
        if entry:
            formats.append({"location": location, **entry})
    result["declared_quantization"] = formats
    if formats:
        result["quantization_evidence"] = "declared"
    elif excerpt:
        result["quantization_evidence"] = "none recognized in excerpt"
    else:
        result["quantization_evidence"] = "none recognized in config"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="local config.json or case source.json"
    )
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        print(json.dumps(inspect(config), indent=2))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        parser.error(f"Cannot inspect configuration ({exc})")


if __name__ == "__main__":
    main()
