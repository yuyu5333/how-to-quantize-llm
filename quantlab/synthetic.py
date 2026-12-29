"""Two synthetic INT4 examples with exact, hand-checkable arithmetic."""

from .linear import dot, encode

BUDGET = 47


def layer_choices() -> list[tuple[int, int, int, float, float]]:
    """Return group widths, payload bytes, output and absolute error."""
    x = [1] * 6
    first = [[7, -7, 1, 3.5, 1.5, 0] for _ in range(6)]
    last = [7, -1, 1, 1.75, 0.75, 0]
    target = dot([dot(x, row) for row in first], last)

    results = []
    for width_a, width_b in [(6, 6), (3, 6), (6, 3), (3, 3)]:
        a = [encode(row, 4, width_a) for row in first]
        b = encode(last, 4, width_b)
        size = sum(len(row.weights) + len(row.scales) for row in [*a, b])
        hidden = [dot(x, row.decode()) for row in a]
        output = dot(hidden, b.decode())
        results.append((width_a, width_b, size, output, abs(output - target)))
    return results


def sum_errors() -> list[tuple[int, float, float, float]]:
    """Compare squared reconstruction error with absolute error in a sum."""
    original = [7, 0.25, 1.75, 1]
    results = []
    for width in (4, 2):
        decoded = encode(original, 4, width).decode()
        squared = sum((x - y) ** 2 for x, y in zip(original, decoded))
        total = sum(decoded)
        results.append((width, squared, total, abs(total - sum(original))))
    return results


def main() -> None:
    print(f"Synthetic layers, budget {BUDGET} bytes")
    print("Group A  Group B  Bytes  Output  Abs error  Fits")
    for a, b, size, output, error in layer_choices():
        fits = "yes" if size <= BUDGET else "no"
        print(f"{a:7}  {b:7}  {size:5}  {output:6g}  {error:9g}  {fits}")

    print("\nSynthetic vector")
    print("Group  Squared error  Sum    Abs sum error")
    for width, squared, total, error in sum_errors():
        print(f"{width:5}  {squared:13g}  {total:5g}  {error:13g}")


if __name__ == "__main__":
    main()
