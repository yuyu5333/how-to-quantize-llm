import unittest
from xml.etree import ElementTree as ET

from quantlab.case_chart import render_chart


def chart(rows):
    return render_chart(
        "Two encodings", "Illustrative values", ("Bytes", "Error"), rows
    )


class CaseChartTests(unittest.TestCase):
    def test_independent_zero_based_scales(self):
        rows = [("One", 200000, 0), ("Two", 50000, 1e-11), ("Three", 0, 2e-11)]
        svg = chart(rows)
        self.assertEqual(svg, chart(iter(rows)))
        self.assertTrue(svg.endswith("</svg>\n"))
        root = ET.fromstring(svg)
        labels = [node.text for node in root.findall(".//{*}text")]
        for label in ("One", "Two", "Three", "Bytes", "Error"):
            self.assertEqual(labels.count(label), 1)
        self.assertIn("200,000", labels)
        self.assertIn("1e-11", labels)
        self.assertEqual(labels.count("0"), 4)  # Two values and two origins.

        # Each metric has its own full-width maximum and a proportional bar.
        bars = root.findall(".//{*}rect")
        for color, fraction in [("#5de2c5", 0.25), ("#ffc277", 0.5)]:
            series = [b for b in bars if b.get("fill") == color]
            self.assertEqual(len(series), 2)
            self.assertEqual(series[0].get("x"), series[1].get("x"))
            widths = sorted(float(bar.get("width")) for bar in series)
            self.assertEqual(widths[0], fraction * widths[1])

    def test_all_zero_column_and_long_labels(self):
        rows = [("W" * 21 + str(i), 0, i) for i in range(6)]
        root = ET.fromstring(chart(rows))
        labels = root.findall(".//{*}text")
        self.assertEqual(sum(t.get("textLength") is not None for t in labels), 6)
        self.assertFalse(root.findall(".//{*}rect[@fill='#5de2c5']"))
        self.assertIn("0", [t.text for t in labels])

    def test_accessible_text_is_escaped(self):
        title = 'A & B <script>"test"</script>'
        rows = [("A < B", 1, 2), ("A > B", 2, 1), ("A & B", 1, 1)]
        svg = render_chart(title, "A & B", ("Bytes < cap", "Error > 0"), rows)
        root = ET.fromstring(svg)
        self.assertEqual(root.get("role"), "img")
        self.assertEqual(root.find("{*}title").text, title)
        description = root.find("{*}desc").text
        self.assertIn("Bytes < cap", description)
        self.assertIn("A & B, 1 and 1", description)
        tags = {node.tag.split("}")[-1] for node in root.iter()}
        self.assertTrue(tags <= {"svg", "title", "desc", "g", "text", "rect", "path"})
        self.assertNotIn("href=", svg)
        self.assertNotIn("<!--", svg)

    def test_invalid_inputs(self):
        for value in [-1, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                chart([("Invalid", value, 0)])
        for rows in [[], [("Label\x00", 0, 1)]]:
            with self.assertRaises(ValueError):
                chart(rows)
