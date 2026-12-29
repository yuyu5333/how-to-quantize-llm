import json
import unittest
from pathlib import Path

from quantlab.inspect_config import inspect


class ConfigTests(unittest.TestCase):
    def test_malformed_input(self):
        for config in ([], None, {"text_config": "unknown"}):
            with self.subTest(config=config), self.assertRaises(TypeError):
                inspect(config)

    def test_mask_counts_all_experts(self):
        text = {
            "num_hidden_layers": 4,
            "moe_layer_freq": [0, 1, 0, 1],
            "num_local_experts": 7,
            "num_experts_per_tok": 2,
        }
        summary = inspect({"text_config": text, "vision_config": {}})
        self.assertEqual(summary["expert_instances"], 14)
        self.assertEqual(summary["selected_per_token"], 2)
        self.assertTrue(summary["vision_config_present"])

    def test_dense_prefix(self):
        cfg = {
            "num_hidden_layers": 9,
            "first_k_dense_replace": 2,
            "moe_layer_freq": 1,
            "n_routed_experts": 5,
        }
        self.assertEqual(inspect(cfg)["expert_instances"], 35)

    def test_unknown_layout(self):
        for freq in (None, 2, [1, 1], [1, 2, 3]):
            cfg = {
                "num_hidden_layers": 3,
                "moe_layer_freq": freq,
                "n_routed_experts": 4,
            }
            self.assertIsNone(inspect(cfg)["expert_instances"])

    def test_both_metadata_levels(self):
        weights = {"num_bits": 4, "type": "int", "group_size": 8}
        text = {"quantization_config": {"config_groups": {"a": {"weights": weights}}}}
        cfg = {
            "text_config": text,
            "quantization_config": {"quant_method": "fp8"},
            "expert_dtype": "fp4",
            "unused_field": "ignored",
        }
        summary = inspect(cfg)
        self.assertEqual(summary["root_expert_dtype"], "fp4")
        root, nested = summary["declared_quantization"]
        self.assertEqual(root["quant_method"], "fp8")
        self.assertEqual(nested["weight_groups"], [weights])
        self.assertNotIn("unused_field", summary)

    def test_original_config_preserves_exclusions_and_explicit_false(self):
        weights = {"num_bits": 4, "symmetric": False}
        quant = {
            "config_groups": {"a": {"weights": None}, "b": {"weights": weights}},
            "ignore": ["head"],
            "exclusions": ["projector"],
        }
        result = inspect({"text_config": {"quantization_config": quant}})
        self.assertEqual(result["input_kind"], "config")
        self.assertIs(result["vision_config_present"], False)
        (entry,) = result["declared_quantization"]
        self.assertEqual(entry["weight_groups"], [{}, weights])
        self.assertEqual(entry["ignore"], ["head"])
        self.assertEqual(entry["exclusions"], ["projector"])

    def test_missing_metadata_is_scoped_to_the_input(self):
        raw = inspect({})
        excerpt = inspect({"url": "example", "fields": {}})
        self.assertIsNone(excerpt["vision_config_present"])
        self.assertEqual(excerpt["declared_quantization"], [])
        self.assertEqual(excerpt["quantization_evidence"], "none recognized in excerpt")
        self.assertEqual(raw["quantization_evidence"], "none recognized in config")
        self.assertNotIn("url", excerpt)
        fields = {"vision_config": {}, "quantization_config": {"quant_method": "fp8"}}
        partial = inspect({"url": "example", "fields": fields})
        self.assertIs(partial["vision_config_present"], True)
        self.assertNotIn("ignore", partial["declared_quantization"][0])

    def test_bundled_excerpts(self):
        cases = Path(__file__).resolve().parents[1] / "cases"

        def read(name):
            source = json.loads(
                (cases / name / "source.json").read_text(encoding="utf-8")
            )
            result = inspect(source)
            self.assertEqual(result["input_kind"], "excerpt")
            self.assertIsNone(result["vision_config_present"])
            return result

        self.assertEqual(read("glm-5.1")["expert_instances"], 19200)
        self.assertEqual(read("minimax-m3")["expert_instances"], 7296)
        deepseek = read("deepseek-v4-flash")
        self.assertEqual(deepseek["root_expert_dtype"], "fp4")
        (fp8,) = deepseek["declared_quantization"]
        self.assertEqual(fp8["fmt"], "e4m3")
        self.assertEqual(fp8["activation_scheme"], "dynamic")
        kimi = read("kimi-k2.5")
        self.assertEqual(kimi["quantization_evidence"], "declared")
        (packed,) = kimi["declared_quantization"]
        self.assertEqual(packed["location"], "text")
        (group,) = packed["weight_groups"]
        self.assertIs(group["symmetric"], True)
        self.assertEqual(group["group_size"], 32)
