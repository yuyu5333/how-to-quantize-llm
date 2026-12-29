import unittest
from xml.etree import ElementTree

from quantlab.report import CASE, render_chart, summary


class ReportTests(unittest.TestCase):
    def test_grouped_totals_match_recorded_replay(self):
        self.assertEqual(
            [
                (name, round(gib, 2), n, same, hits, round(nll, 4))
                for name, gib, n, same, hits, nll in summary()
            ],
            [
                ("BF16", 51.77, 561, 561, 353, 1.6353),
                ("FP8", 28.77, 561, 538, 355, 1.6419),
                ("NVFP4", 18.56, 561, 485, 346, 1.7254),
            ],
        )

    def test_nvfp4_package_inventory(self):
        total, packed = 27_781_427_952, 24_806_453_248
        payload = packed // 2 + packed // 16 + 606 * 8 + (total - packed) * 2
        self.assertEqual(payload, 19_903_584_208)
        extra_bf16 = (total - packed) * 12 // 8
        self.assertEqual(extra_bf16, 4_462_462_056)
        self.assertEqual(total // 2 + extra_bf16 + packed // 16 + 606 * 8, payload)
        self.assertEqual(payload + 23_712_992, 19_927_297_200)

    def test_chart_is_current(self):
        svg = render_chart()
        ElementTree.fromstring(svg)
        self.assertEqual(svg.encode("utf-8"), (CASE / "comparison.svg").read_bytes())
