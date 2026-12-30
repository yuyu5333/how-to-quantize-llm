"""Audit archived measurements or fit, export and reload the synthetic projection."""

import argparse
import math
from pathlib import Path
import tempfile

from . import CASE, EXPERIMENTS, SEEDS, WIDTH, pack_trits, unpack_trits
from .report import chart, compare, escape_budget, read_results, table


def packing_demo():
    sample = ([-1, 0, 1, 1, 0] * 52)[:WIDTH]
    packed = pack_trits(sample)
    if unpack_trits(packed, WIDTH) != sample:
        raise ValueError("trit round trip failed")
    print(
        f"3 symbols: log2(3) = {math.log2(3):.5f}, 5 per byte = 1.6 bpw, "
        f"{WIDTH} per row = {len(packed)} bytes ({8 * len(packed) / WIDTH} bpw before scales)."
    )
    print("Errors are relative norms. Read the controls before comparing rows.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--escapes",
        type=int,
        nargs="+",
        metavar="COUNT",
        help="vary hypothetical E8 exception counts and compare tensor bytes with RTN3",
    )
    mode.add_argument(
        "--run",
        choices=["all", *EXPERIMENTS],
        help="fit and export with the optional dependencies",
    )
    ap.add_argument(
        "--seed",
        type=int,
        help="choose one nonnegative seed instead of the three reference seeds",
    )
    ap.add_argument("--out", type=Path, help="keep reloadable files in a new directory")
    ap.add_argument(
        "--check",
        action="store_true",
        help="verify the saved table or compare a fresh run against it",
    )
    args = ap.parse_args()
    if args.run is None and (args.seed is not None or args.out):
        ap.error("--out and --seed require --run")
    if args.escapes:
        if args.check:
            ap.error(
                "run --check separately from the hypothetical --escapes calculation"
            )
        try:
            print(escape_budget(read_results(CASE, EXPERIMENTS, SEEDS), args.escapes))
        except ValueError as exc:
            ap.error(str(exc))
        return
    if args.seed is not None and (
        args.seed < 0 or (args.check and args.seed not in SEEDS)
    ):
        ap.error("use a nonnegative seed, and use a recorded seed with --check")
    packing_demo()
    if not args.run:
        saved = read_results(CASE, EXPERIMENTS, SEEDS)
        summary = table(saved)
        if args.check and chart(saved) != (CASE / "storage.svg").read_text(
            encoding="utf-8"
        ):
            raise ValueError("the saved chart is stale")
        if args.check and summary not in (CASE / "README.md").read_text(
            encoding="utf-8"
        ):
            raise ValueError("the saved table is stale")
        print(summary)
        return
    from .experiment import run

    methods = (
        list(EXPERIMENTS)
        if args.run == "all"
        else list(dict.fromkeys(["baseline", args.run]))
    )
    seeds = SEEDS if args.seed is None else (args.seed,)
    with tempfile.TemporaryDirectory() as base:
        folder = args.out if args.out else Path(base) / "replay"
        run(folder, methods, seeds)
        results = read_results(folder, methods, seeds)
        print(table(results))
        if args.check:
            compare(results)
            print("Verified bytes and errors against the recorded measurements.")


if __name__ == "__main__":
    main()
