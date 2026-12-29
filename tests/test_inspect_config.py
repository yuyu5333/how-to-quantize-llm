import unittest

from quantlab.inspect_config import inspect


class ConfigTests(unittest.TestCase):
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
