import csv
import io
import json
import math
import unittest
from copy import deepcopy
from xml.etree import ElementTree

from quantlab.cases import deepseek, glm, minimax
from quantlab.cases.__main__ import CASES, ROOT, artifacts, compare_fields, table
from quantlab.cases.common import errors, int4, relative_error, vectors
from quantlab.linear import encode


class ModelCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fields, cls.studies = {}, {}
        for name, (directory, build) in CASES.items():
            meta = json.loads(
                (ROOT / directory / "source.json").read_text(encoding="utf-8")
            )
            cls.fields[name] = meta["fields"]
            cls.studies[name] = build(meta["fields"])

    def test_artifacts_and_public_revisions(self):
        for name, study in self.studies.items():
            with self.subTest(case=name):
                root = ROOT / CASES[name][0]
                guide = (root / "README.md").read_text(encoding="utf-8")
                url = json.loads((root / "source.json").read_text(encoding="utf-8"))[
                    "url"
                ]
                self.assertRegex(
                    url,
                    r"^https://huggingface\.co/[^/]+/[^/]+/blob/[a-f0-9]{40}/config\.json$",
                )
                self.assertIn(url, guide)
                self.assertIn(table(study.results), guide)
                expected = artifacts(study)
                for path, contents in expected.items():
                    self.assertEqual((root / path).read_bytes(), contents.encode())
                svg = ElementTree.fromstring(expected["comparison.svg"])
                self.assertFalse(svg.findall(".//{*}metadata"))
                self.assertEqual(
                    len(
                        list(csv.DictReader(io.StringIO(expected["observations.csv"])))
                    ),
                    len(study.observations),
                )

    def test_reject_inconsistent_case_assumptions(self):
        for case, path, value in [
            ("deepseek", "quantization_config.quant_method", "int8"),
            ("glm", "moe_layer_freq", 2),
            (
                "kimi",
                "text_config.quantization_config.config_groups.group_0.weights.symmetric",
                False,
            ),
            ("minimax", "text_config.moe_layer_freq", [0] * 60),
        ]:
            with self.subTest(case=case):
                fields = deepcopy(self.fields[case])
                current = fields
                *parents, field = path.split(".")
                for parent in parents:
                    current = current[parent]
                current[field] = value
                with self.assertRaisesRegex(ValueError, field):
                    CASES[case][1](fields)

    def test_compare_fields_validates_only_the_excerpt(self):
        selected = {"text_config": {"symmetric": True, "ignore": ["head"]}}
        compare_fields(
            selected,
            {"other": 5, "text_config": {**selected["text_config"], "extra": 8}},
        )
        for wrong in (False, 1, None):
            with self.assertRaisesRegex(ValueError, "text_config.symmetric"):
                compare_fields(selected, {"text_config": {"symmetric": wrong}})
        for wrong in ({}, {"ignore": []}, {"ignore": ["another"]}):
            with self.assertRaisesRegex(ValueError, "text_config.ignore"):
                compare_fields(selected, {"text_config": {"symmetric": True, **wrong}})

    def test_routing_mask_checks_types_order_and_length(self):
        for mask in ([False, True], [1, 0], [0], None):
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, "mask"):
                compare_fields({"mask": [0, 1]}, {"mask": mask})

    def test_error_is_pooled_before_normalization(self):
        self.assertAlmostEqual(relative_error([errors([3], [0]), errors([4], [4])]), 60)
        with self.assertRaises(ValueError):
            relative_error([errors([0], [1])])
        with self.assertRaises(ValueError):
            errors([1], [1, 2])

    def test_fp8_companion_uses_one_scale_for_the_tile(self):
        values, size = deepseek.fp8_tile([[448.0, -224.0], [0.0, 1.0]])
        self.assertEqual(values, [448.0, -224.0, 0.0, 1.0])
        self.assertEqual(size, 5)
        self.assertEqual(deepseek.fp8_tile([[0.0]]), ([0.0], 2))

    def test_equal_budget_includes_fixed_companion(self):
        data = self.studies["deepseek"]
        rows = data.results
        self.assertEqual(len(data.observations), 5 * 8)
        for r in rows:
            self.assertEqual(
                r["Pair bytes"] - r["Codes (B)"] - r["Scales (B)"], 128**2 + 1
            )
        self.assertEqual(rows[1]["Pair bytes"], rows[3]["Pair bytes"])
        self.assertEqual(rows[1]["Scales (B)"], 512)
        self.assertAlmostEqual(rows[1]["Expert error (%)"], 15.9556, places=4)

    def test_count_logical_experts_before_deciding_coverage(self):
        f = self.fields["glm"]
        for index, target in ((2, 0), (3, 3), (4, 768)):
            entries = [n for _, n, wanted in glm.inventory(f, index) if wanted]
            self.assertEqual(len(entries), target)
            self.assertEqual(sum(entries), 768 if target else 0)
        self.assertIsNone(glm.ROUTED.fullmatch("shared.gate_proj"))
        self.assertIsNone(glm.ROUTED.fullmatch("routed.stack.gate_proj.extra"))
        self.assertIsNone(glm.ROUTED.fullmatch("attention.index_proj"))
        loose, shared, split, complete = self.studies["glm"].results
        self.assertEqual([loose["Spill"], shared["Spill"]], [312, 225])
        self.assertEqual(split["Missed"], 25 * 3 * 256)
        self.assertEqual(complete["Keys"] - split["Keys"], 75)
        self.assertEqual(complete["Routed hits"], 75 * 256 * 3)
        self.assertEqual(complete["Missed"] + complete["Spill"], 0)
        self.assertEqual(split["Routed GiB"] - complete["Routed GiB"], 323.4375)

    def test_packed_round_trip_and_changed_group_boundaries(self):
        rows = int4(vectors(21, 24, 128), 32)
        self.assertEqual(int4([row.decode() for row in rows], 32), rows)
        source = [0.375, 1.0] + [0.0] * 30 + [2.0] + [0.0] * 31
        decoded = encode(source, 4, 32).decode()
        self.assertEqual(max(decoded), 1.99951171875)
        self.assertEqual(encode(source, 4, 64).scales, encode(decoded, 4, 64).scales)
        self.assertEqual(encode(source, 4, 64).codes()[0], 1)
        self.assertEqual(encode(decoded, 4, 64).codes()[0], 2)
        data = self.studies["kimi"].results
        self.assertEqual(
            [row["Weight bytes"] for row in data], [1728, 1728, 1632, 1632, 1584, 1584]
        )
        self.assertEqual(data[1]["Vs original (%)"], 0)
        self.assertGreater(data[4]["Vs FP16 (%)"], 0)
        self.assertNotEqual(data[4]["Vs FP16 (%)"], data[5]["Vs FP16 (%)"])

    def test_activation_control_and_route_order(self):
        self.assertEqual(minimax.activation([0.0] * 128), ([0.0] * 128, 132))
        self.assertEqual(
            minimax.activation([-448.0, 0.0, 224.0]), ([-448.0, 0.0, 224.0], 7)
        )
        bank = [[[float(i)]] for i in range(4)]
        self.assertEqual(minimax.mix(bank, [1.0], [0, 1, 2, 3]), [1.0])
        self.assertEqual(minimax.mix(bank, [1.0], [3, 2, 1, 0]), [2.0])
        data = self.studies["minimax"]
        for r in data.results:
            obs = [
                t for t in data.observations if t["variant"] == r["Weights / inputs"]
            ]
            self.assertEqual([t["first_expert"] for t in obs], list(range(0, 128, 4)))
            self.assertTrue(math.isfinite(r["Mix error (%)"]))
        self.assertEqual(
            [r["Bank bytes"] for r in data.results], [131072] * 2 + [36864] * 2
        )
        self.assertEqual([r["Input bytes"] for r in data.results], [256, 132] * 2)
        self.assertEqual(data.results[0]["Mix error (%)"], 0)
