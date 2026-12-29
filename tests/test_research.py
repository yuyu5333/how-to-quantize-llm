"""Keep the research guide, its cross-model section and the CSV in sync."""

import csv
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ResearchIndex(unittest.TestCase):
    def test_paper_catalog_matches_both_guides(self):
        folder = ROOT / "research"
        papers = {}
        for guide in ("README.md", "other-models.md"):
            topic = None
            for line in (folder / guide).read_text(encoding="utf-8").splitlines():
                if line.startswith("## "):
                    topic = line[3:]
                for method, url, paper_id in re.findall(
                    r"\[([^]]+)\]\((https://arxiv.org/abs/(\d{4}\.\d+))\)", line
                ):
                    self.assertIsNotNone(topic)
                    self.assertNotIn(url, papers)
                    year = "20" + paper_id[:2]
                    if guide == "README.md":
                        self.assertIn(f"]({url}) · {year}", line)
                    papers[url] = topic, method, year
        with (folder / "papers.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), len(papers))
        self.assertEqual({row["Source"] for row in rows}, set(papers))
        for row in rows:
            self.assertTrue(row["Title"].strip())
            self.assertEqual(
                papers[row["Source"]], (row["Topic"], row["Method"], row["Year"])
            )
        home = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"{len(rows)} papers and technical reports", home)
