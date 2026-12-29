"""Rebuild a case from public metadata and generated numbers, without a network."""

import argparse
import csv
import io
import json
from pathlib import Path

from ..case_chart import render_chart
from . import deepseek, glm, kimi, minimax

CASES = {
    "deepseek": ("deepseek-v4-flash", deepseek.run),
    "glm": ("glm-5.1", glm.run),
    "kimi": ("kimi-k2.5", kimi.run),
    "minimax": ("minimax-m3", minimax.run),
}
ROOT = Path(__file__).resolve().parents[2] / "cases"


def csv_text(records):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue()


def format_value(value):
    if isinstance(value, float):
        return f"{value:,.4f}"
    if isinstance(value, int):
        return f"{value:,}"
    return value


def table(records):
    def row(items):
        return "| " + " | ".join(map(format_value, items)) + " |"

    return "\n".join(
        [
            row(records[0]),
            row(["---"] + ["---:"] * (len(records[0]) - 1)),
            *(row(entry.values()) for entry in records),
        ]
    )


def artifacts(study):
    a, b = study.metrics
    rows = [(next(iter(row.values())), row[a], row[b]) for row in study.results]
    return {
        "observations.csv": csv_text(study.observations),
        "results.csv": csv_text(study.results),
        "comparison.svg": render_chart(
            study.title, study.subtitle, study.metrics, rows
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*CASES, "all"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--write", action="store_true", help="replace the two CSV files and chart"
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="verify the saved artifacts and README table",
    )
    args = parser.parse_args()
    for key in CASES if args.case == "all" else [args.case]:
        folder, build = CASES[key]
        case = ROOT / folder
        source = json.loads((case / "source.json").read_text(encoding="utf-8"))
        study = build(source["fields"])
        print(study.title)
        print(study.subtitle)
        print(table(study.results), end="\n\n")
        if args.write or args.check:
            for name, text in artifacts(study).items():
                path = case / name
                if args.write:
                    path.write_bytes(text.encode())
                elif path.read_bytes() != text.encode():
                    parser.error(f"{folder}/{name} differs from the recomputed result")
        if args.check:
            guide = (case / "README.md").read_text(encoding="utf-8")
            if table(study.results) not in guide or source["url"] not in guide:
                parser.error(f"Check the table or source link in {folder}/README.md")


if __name__ == "__main__":
    main()
