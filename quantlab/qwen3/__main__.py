"""Build and check a complete local Qwen3-0.6B comparison."""

import argparse
from pathlib import Path

from . import CASE
from .inputs import verify_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser(
        "audit", help="validate the archived window, storage and reload ledgers"
    )
    p.add_argument("directory", type=Path, nargs="?", default=CASE / "quality")
    p = commands.add_parser("build", help="fit and pack seven complete models")
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = commands.add_parser(
        "score", help="verify complete reloads and score the fixed test set"
    )
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--models", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = commands.add_parser(
        "benchmark", help="compare V0, expanded V6 and native V8 on CUDA"
    )
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--models", required=True, type=Path)
    p.add_argument("--quality", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = commands.add_parser(
        "performance", help="replay the matched inference measurements offline"
    )
    p.add_argument("directory", type=Path, nargs="?", default=CASE / "performance")
    p.add_argument("--quality", type=Path, default=CASE / "quality")
    args = parser.parse_args()
    try:
        if args.command == "performance":
            from .timings import audit, render

            print(render(*audit(args.directory, args.quality)))
            return
        if args.command == "audit":
            from .report import audit, quality_table

            results = audit(args.directory)
            print(quality_table(results))
            print(
                f"V7 verified 7 reloads. V6 and V8 differ at {results['V8']['differences']:,} of {results['V8']['targets']:,} top-1 predictions."
            )
            return
        verify_inputs(args.inputs)
        if args.command == "build":
            from .archive import build

            build(args.inputs, args.out)
        elif args.command == "benchmark":
            from .perf import benchmark

            benchmark(args.inputs, args.models, args.quality, args.out)
        else:
            from .score import score

            score(args.inputs, args.models, args.out)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
