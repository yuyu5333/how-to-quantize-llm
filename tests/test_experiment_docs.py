"""Keep the published evidence, command summaries and teaching tables in sync."""

import unittest
from pathlib import Path

from quantlab import gguf_pair
from quantlab.qwen3 import CASE, dispatch, layers, report, timings


class ExperimentDocs(unittest.TestCase):
    def check_tables(self, filename, content):
        source = filename.read_text(encoding="utf-8")
        for table in content.split("\n\n"):
            self.assertIn(table, source, filename)

    def test_quality_and_diagnostics(self):
        q = CASE / "quality"
        self.check_tables(CASE / "README.md", report.quality_table(report.audit(q)))
        self.check_tables(CASE / "methods.md", layers.render(CASE / "layers", q))

    def test_performance_and_dispatch(self):
        q = CASE / "quality"
        perf = CASE / "performance.md"
        self.check_tables(perf, timings.render(*timings.audit(CASE / "performance", q)))
        self.check_tables(perf, dispatch.render(CASE / "dispatch", q))

    def test_gguf_pair(self):
        folder = gguf_pair.CASE
        self.check_tables(folder / "README.md", gguf_pair.render(folder))

    def test_offline_route(self):
        root = Path(__file__).resolve().parents[1]
        page = (root / "README.md").read_text(encoding="utf-8")
        for label in (
            "cases/qwen3-0.6b/README.md",
            "cases/qwen3-0.6b/performance.md",
            "cases/gguf/pair/README.md",
            "make audit",
        ):
            self.assertIn(label, page)
        self.assertIn(
            "make audit",
            (root / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
        )
