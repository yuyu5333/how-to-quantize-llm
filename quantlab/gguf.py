"""Audit little-endian GGUF v3 on disk. No tensor payloads are needed for sizes."""

import argparse
import json
import math
import statistics
import struct
from dataclasses import dataclass
from pathlib import Path

from .records import rows

CASE = Path(__file__).resolve().parents[1] / "cases" / "gguf"

# ggml type ID -> name, weights in a block, bytes including the block headers.
# Keep this subset in sync with the pinned gguf-py constants in the integration run.
TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}
BLOCKS = {name: (width, size) for name, width, size in TYPES.values()}


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    kind: str
    offset: int  # relative to the aligned start of tensor data

    @property
    def count(self):
        return math.prod(self.shape)

    @property
    def size(self):
        width, size = BLOCKS[self.kind]
        if not self.shape or min(self.shape) < 1 or self.shape[0] % width:
            raise ValueError(f"invalid {self.kind} row in {self.name}")
        return self.count // width * size


@dataclass(frozen=True)
class Layout:
    tensors: tuple
    directory: int  # header, metadata and tensor entries, before alignment
    start: int
    length: int

    @property
    def count(self):
        return sum(t.count for t in self.tensors)

    @property
    def payload(self):
        return sum(t.size for t in self.tensors)

    @property
    def gaps(self):
        return self.length - self.start - self.payload


class Reader:
    """Bound all reads and skip unused metadata, including tokenizer arrays."""

    widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def __init__(self, stream):
        self.stream = stream
        self.length = stream.seek(0, 2)
        stream.seek(0)

    def unpack(self, fmt):
        n = struct.calcsize("<" + fmt)
        data = self.stream.read(n)
        if len(data) != n:
            raise ValueError("truncated GGUF header or directory")
        return struct.unpack("<" + fmt, data)

    def name(self):
        (n,) = self.unpack("Q")
        if not 0 < n <= 65535:
            raise ValueError("invalid GGUF name length")
        (raw,) = self.unpack(f"{n}s")
        return raw.decode("utf-8")

    def skip(self, n):
        if n > self.length - self.stream.tell():
            raise ValueError("metadata extends past EOF")
        self.stream.seek(n, 1)

    def skip_value(self, kind):
        if kind in self.widths:
            self.skip(self.widths[kind])
        elif kind == 8:
            self.skip(self.unpack("Q")[0])
        elif kind == 9:
            element, n = self.unpack("IQ")
            if element in self.widths:
                self.skip(n * self.widths[element])
            elif element == 8 and n <= 10_000_000:
                for _ in range(n):
                    self.skip_value(8)
            else:
                raise ValueError("unsupported or excessive metadata array")
        else:
            raise ValueError(f"unsupported metadata type {kind}")

    def read(self):
        magic, version, count, pairs = self.unpack("4sIQQ")
        if (
            magic != b"GGUF"
            or version != 3
            or not 1 <= count <= 1_000_000
            or pairs > 100_000
        ):
            raise ValueError("expected one nonempty little-endian GGUF v3 file")
        alignment = 32
        seen = set()
        for _ in range(pairs):
            key = self.name()
            if key in seen:
                raise ValueError(f"duplicate metadata key {key}")
            seen.add(key)
            (kind,) = self.unpack("I")
            if key == "general.alignment":
                if kind != 4:
                    raise ValueError("expected uint32 alignment")
                (alignment,) = self.unpack("I")
                if not alignment or alignment % 8:
                    raise ValueError("invalid alignment")
            else:
                self.skip_value(kind)

        tensors = []
        seen.clear()
        for _ in range(count):
            name = self.name()
            (rank,) = self.unpack("I")
            if name in seen or not 1 <= rank <= 4:
                raise ValueError("duplicate tensor name or unsupported rank")
            seen.add(name)
            shape = self.unpack("Q" * rank)  # fastest axis first in the file
            kind, offset = self.unpack("IQ")
            if kind not in TYPES or offset % alignment:
                raise ValueError(
                    f"unsupported type {kind} or unaligned offset in {name}"
                )
            tensors.append(Tensor(name, shape, TYPES[kind][0], offset))

        directory = self.stream.tell()
        start = directory + (-directory % alignment)
        end = 0
        for t in sorted(tensors, key=lambda x: x.offset):
            if t.offset < end:
                raise ValueError("overlapping tensors")
            end = t.offset + t.size
        if start + end > self.length:
            raise ValueError("truncated tensor data")
        return Layout(tuple(tensors), directory, start, self.length)


def decode_q4k(block):
    """Unpack a single Q4_K super-block in logical weight order."""
    if len(block) != 144:
        raise ValueError("expected one 144-byte Q4_K block")
    d, dmin = struct.unpack_from("<ee", block)
    header = block[4:16]
    values = []
    for group in range(8):
        j = group % 4
        if group < 4:
            scale, minimum = header[j] & 63, header[4 + j] & 63
        else:
            scale = (header[8 + j] & 15) | ((header[j] >> 6) << 4)
            minimum = (header[8 + j] >> 4) | ((header[4 + j] >> 6) << 4)
        base = 16 + (group // 2) * 32
        for packed in block[base : base + 32]:
            code = (packed >> (4 * (group % 2))) & 15
            values.append(d * scale * code - dmin * minimum)
    return values


def replay(folder=CASE):
    """Recompute each payload from stored shapes and actual types, not preset names."""
    tensors = rows(folder / "tensors.csv")
    records = rows(folder / "runs.csv")
    if (
        not tensors
        or not records
        or len({r["tensor"] for r in tensors}) != len(tensors)
    ):
        raise ValueError("empty or duplicate layout")
    presets = [r["preset"] for r in records]
    if list(tensors[0])[2:] != presets or len(set(presets)) != len(presets):
        raise ValueError("preset columns do not match")
    for r in records:
        p = r["preset"]
        directory, start, file_size = (
            int(r[k]) for k in ("directory_B", "start_B", "file_B")
        )
        plan = tuple(
            Tensor(t["tensor"], tuple(map(int, t["shape"].split("x"))), t[p], 0)
            for t in tensors
        )
        layout = Layout(plan, directory, start, file_size)
        if (
            layout.count != int(r["values"])
            or layout.payload != int(r["payload_B"])
            or directory + (-directory % 32) != start
            or layout.gaps != int(r["gaps_B"])
            or layout.gaps < 0
            or not math.isfinite(float(r["KL_nats"]))
        ):
            raise ValueError(f"inconsistent accounting for {p}")
        yield p, layout, r["KL_nats"]


def trace(folder=CASE):
    sample = json.loads((folder / "q4k.json").read_text(encoding="utf-8"))
    raw = bytes.fromhex(sample["hex"])
    values = decode_q4k(raw)
    if (
        any(
            not math.isclose(a, b, rel_tol=0, abs_tol=1e-7)
            for a, b in zip(values, sample["decoded"])
        )
        or len(sample["decoded"]) != 256
    ):
        raise ValueError("Q4_K decode differs from the upstream values")
    d, dmin = struct.unpack_from("<ee", raw)
    print(f"{sample['tensor']}, first 256 values, d={d}, dmin={dmin}")
    print(f"scale={raw[4] & 63} min={raw[8] & 63} q={raw[16] & 15} -> w[0]={values[0]}")
    print(
        f"scale={raw[5] & 63} min={raw[9] & 63} q={raw[16] >> 4} -> w[32]={values[32]}"
    )


def timings(csv_file):
    for row in rows(csv_file):
        pp, tg = int(row["pp"]), int(row["tg"])
        samples = [int(ns) for k, ns in row.items() if k.startswith("ns_")]
        if (
            (pp, tg) not in [(128, 0), (0, 64)]
            or len(samples) != 7
            or min(samples) <= 0
        ):
            raise ValueError("unexpected benchmark task or samples")
        rates = [(pp + tg) * 1e9 / ns for ns in samples]
        yield (
            row["preset"],
            ("pp128" if pp else "tg64"),
            statistics.median(rates),
            min(rates),
            max(rates),
        )


def compare(first, second, *, tensors=False):
    """Use the same two saved runs for storage, CPU drift and separate CUDA tasks."""
    runs = {p: (layout, kl) for p, layout, kl in replay()}
    rates = {
        (p, task): (mid, lo, hi)
        for p, task, mid, lo, hi in timings(CASE / "timing.csv")
    }
    lines = ["Recorded runs. CPU mean KL in nats. CUDA median [min, max] in tokens/s."]
    for p in (first, second):
        if p not in runs:
            raise ValueError(f"unknown preset {p}, choose from {', '.join(runs)}")
        layout, kl = runs[p]
        lines.append(
            f"{p}  payload={layout.payload:,} B  file={layout.length:,} B  KL={kl}"
        )
        for task in ("pp128", "tg64"):
            mid, lo, hi = rates[p, task]
            lines.append(f"  {task}  {mid:,.1f} [{lo:,.1f}, {hi:,.1f}]")
    a, b = runs[first][0], runs[second][0]
    changed = [(x, y) for x, y in zip(a.tensors, b.tensors) if x.kind != y.kind]
    lines.append(
        f"Second minus first: {len(changed)} tensor type changes, "
        f"payload {b.payload - a.payload:+,} B, file {b.length - a.length:+,} B."
    )
    if any(x.name == "token_embd.weight" for x, _ in changed):
        lines.append(
            "The embedding type also changes. This comparison includes its cost."
        )
    if tensors:
        for x, y in changed:
            lines.append(f"  {x.name}  {x.kind} -> {y.kind}  {y.size - x.size:+,} B")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    choice = ap.add_mutually_exclusive_group()
    choice.add_argument(
        "--compare",
        nargs=2,
        metavar=("FIRST", "SECOND"),
        help="compare two saved presets by size, KL and timing",
    )
    choice.add_argument(
        "--file",
        type=Path,
        help="inspect one local GGUF v3 file instead of saved layouts",
    )
    choice.add_argument(
        "--timing",
        type=Path,
        nargs="?",
        const=CASE / "timing.csv",
        help="summarize seven repetitions per task, optionally from a new CSV",
    )
    ap.add_argument(
        "--tensors",
        action="store_true",
        help="show tensor details or list type changes with --compare",
    )
    args = ap.parse_args()
    if args.compare:
        try:
            print(compare(*args.compare, tensors=args.tensors))
        except ValueError as exc:
            ap.error(str(exc))
        return
    if args.timing:
        if args.tensors:
            ap.error("--tensors needs a layout, not a timing report")
        print("preset  task   median [min, max] tokens/s")
        for preset, task, mid, low, high in timings(args.timing):
            print(f"{preset:<18} {task:5} {mid:.1f} [{low:.1f}, {high:.1f}]")
        return
    if args.file:
        with args.file.open("rb") as f:
            layout = Reader(f).read()
        items = [(args.file.name, layout, "-")]
    else:
        trace()
        items = replay()
    print("preset      values  payload_B file_B  payload_bpw file_bpw  KL_nats")
    for p, layout, kl in items:
        n = layout.count
        print(
            f"{p:<13} {n} {layout.payload:9} {layout.length:8} "
            f"{8 * layout.payload / n:9.4f} {8 * layout.length / n:9.4f} {kl:>10}"
        )
        if args.file:
            print(
                f"directory={layout.directory} alignment_bytes={layout.start - layout.directory} "
                f"other_gaps_and_tail={layout.gaps}"
            )
        if args.tensors:
            for t in layout.tensors:
                print(f"  {t.name} {t.shape} {t.kind} {t.size} B")


if __name__ == "__main__":
    main()
