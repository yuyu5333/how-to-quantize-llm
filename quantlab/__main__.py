"""Change one variable and inspect every code in the row."""

import argparse

from .linear import dot, encode, fp16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outlier", type=float, default=8.0, help="last weight")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--last-input", type=float, default=0.0)
    args = parser.parse_args()
    if args.group_size < 1:
        parser.error("group size must be positive")
    if not all(-65504 <= v <= 65504 for v in (args.outlier, args.last_input)):
        parser.error("inputs must fit in finite FP16")

    x = [1, -1, 1, 1, 0, 0, 0, fp16(args.last_input)]
    w = [0.125, -0.25, 0.375, 0.4375, 0.5, -0.25, 0, fp16(args.outlier)]
    reference = dot(x, w)
    print(f"input   {x}\nweights {w}\n")
    print("method       bytes    output   abs error   integer codes")
    print(f"FP16         {2 * len(w):5}  {reference:8.4f}      0.0000")
    for bits, group, label in [
        (8, len(w), "INT8 row"),
        (4, len(w), "INT4 row"),
        (4, args.group_size, f"INT4 g{args.group_size}"),
    ]:
        row = encode(w, bits, group)
        output = dot(x, row.decode())
        size = len(row.weights) + len(row.scales)
        print(
            f"{label:12} {size:5}  {output:8.4f}  {abs(output - reference):10.4f}   {row.codes()}"
        )
    print(
        "\nBytes include weight codes and FP16 scales. Arithmetic uses Python floats."
    )


if __name__ == "__main__":
    main()
