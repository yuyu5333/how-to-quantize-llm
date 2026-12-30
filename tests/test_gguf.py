"""Independent layout fixtures and cross-checks for the native GGUF/EXL2 replays."""

import io
import struct
import unittest
from collections import Counter
from contextlib import redirect_stdout

from quantlab import exl2, gguf, llama
from quantlab.records import rows


def string(value):
    return struct.pack("<Q", len(value)) + value


def fixture(*, width=32, kind=2, offset=64, align=64):
    # An array of strings forces the reader to skip nested variable-length fields.
    meta = (
        string(b"tokens") + struct.pack("<IIQ", 9, 8, 2) + string(b"a") + string(b"bb")
    )
    meta += string(b"general.alignment") + struct.pack("<II", 4, align)
    header = struct.pack("<4sIQQ", b"GGUF", 3, 2, 2) + meta
    # Out of physical order, with a deliberate gap and three trailing bytes.
    header += string(b"a") + struct.pack("<IQQIQ", 2, width, 2, kind, offset)
    header += string(b"b") + struct.pack("<IQIQ", 1, 4, 0, 0)
    return header + bytes(-len(header) % 64) + bytes(64 + 36 + 3)


def read(data):
    return gguf.Reader(io.BytesIO(data)).read()


class GGUFTest(unittest.TestCase):
    def test_skip_metadata_nondefault_alignment_and_gaps(self):
        data = fixture()
        model = read(data)
        self.assertEqual(model.start % 64, 0)
        self.assertEqual(model.payload, 36 + 16)
        self.assertEqual(model.gaps, 48 + 3)
        self.assertEqual(model.count, 68)
        self.assertEqual(model.start + model.payload + model.gaps, len(data))

    def test_invalid_files_fail_instead_of_guessing(self):
        for data in (
            b"",
            b"FUGG" + fixture()[4:],
            fixture()[:54],
            fixture()[:-4],
            fixture(kind=99),
            fixture(width=16),
            fixture(offset=0),
            fixture(offset=1),
            fixture(align=0),
            fixture(align=3),
            fixture()[:24] + b"\xff" * 8,
        ):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                read(data)

    def test_q4k_pair_order_and_upper_bits(self):
        # A and E share one byte in the header, but *not* among the codes.
        raw = struct.pack("<ee", 0.5, 0.25) + bytes(
            [65, 0, 0, 0, 129, 0, 0, 0, 0x23, 0, 0, 0]
        )
        decoded = gguf.decode_q4k(raw + bytes([0x21]) * 128)
        self.assertEqual(decoded[:32], [0.25] * 32)
        self.assertEqual(decoded[32], 0)
        self.assertEqual(decoded[128], 0.5 * 19 - 0.25 * 34)
        with self.assertRaises(ValueError):
            gguf.decode_q4k(raw)

    def test_fixed_coverage_and_preset_mix(self):
        layouts = {p: layout for p, layout, _ in gguf.replay()}
        self.assertEqual(tuple(layouts), llama.PRESETS)
        self.assertEqual({x.count for x in layouts.values()}, {2_885_888})
        for p in llama.PURE:
            counts = Counter(t.kind for t in layouts[p].tensors)
            self.assertEqual(counts, {p: 29, "F32": 9, "F16": 1})
        for name, q5, q6 in [("Q4_K_S", 4, 1), ("Q4_K_M", 0, 5)]:
            counts = Counter(t.kind for t in layouts[name].tensors)
            self.assertEqual((counts["Q5_K"], counts["Q6_K"]), (q5, q6))
        self.assertEqual(
            layouts["Q4_K_M"].tensors, layouts["Q4_K_M-no-imatrix"].tensors
        )
        self.assertEqual(layouts["Q4_0"].length, layouts["Q4_K"].length)
        self.assertEqual(layouts["IQ1_S-stock"].payload, 705536)
        with redirect_stdout(io.StringIO()) as block:
            gguf.trace()
        self.assertIn(
            "scale=58 min=61 q=11 -> w[32]=0.03862357139587402", block.getvalue()
        )

    def test_paired_evidence_and_tensor_changes(self):
        report = gguf.compare("Q4_0", "Q4_K")
        self.assertEqual(report.count("file=1,835,136 B"), 2)
        self.assertIn("29 tensor type changes, payload +0 B, file +0 B", report)
        self.assertIn("KL=0.018326", report)
        self.assertIn("5,553.2 [4,759.0, 5,569.5]", report)
        policy = gguf.compare("Q4_K_S", "Q4_K_M", tensors=True)
        self.assertIn("6 tensor type changes, payload +68,608 B", policy)
        self.assertEqual(policy.count(" -> "), 6)
        self.assertIn("blk.2.ffn_down.weight  Q4_K -> Q6_K  +33,792 B", policy)
        calibration = gguf.compare("Q4_K_M-no-imatrix", "Q4_K_M")
        self.assertIn("0 tensor type changes, payload +0 B, file +224 B", calibration)
        self.assertIn("embedding type", gguf.compare("Q4_K_M", "Q4_K_M-stock"))
        with self.assertRaises(ValueError):
            gguf.compare("not-a-preset", "F16")

    def test_all_cuda_samples(self):
        stats = list(gguf.timings(gguf.CASE / "timing.csv"))
        self.assertEqual(
            [(p, task) for p, task, *_ in stats],
            [(p, t) for p in llama.PRESETS for t in ("pp128", "tg64")],
        )
        for _, _, mid, lo, hi in stats:
            self.assertLessEqual(lo, mid)
            self.assertLessEqual(mid, hi)

    def test_reader_tables_follow_recorded_measurements(self):
        page = (gguf.CASE / "README.md").read_text(encoding="utf-8").splitlines()
        rates = {
            (p, task): mid
            for p, task, mid, *_ in gguf.timings(gguf.CASE / "timing.csv")
        }
        for p, layout, kl in gguf.replay():
            suffix = (
                f" | {8 * layout.payload / layout.count:.4f} | "
                f"{8 * layout.length / layout.count:.4f} | {kl} |"
            )
            if p in gguf.BLOCKS:
                width, size = gguf.BLOCKS[p]
                prefix = f"| {p} | {width} | {size} | {8 * size / width:.4f}"
            else:
                name = p.split("-")[0] + (" stock" if p.endswith("-stock") else "")
                embedding = next(
                    t.kind for t in layout.tensors if t.name == "token_embd.weight"
                )
                prefix = f"| {name} | {embedding} | {'No' if p.endswith('no-imatrix') else 'Yes'}"
            self.assertIn(prefix + suffix, page)
            if p in ("F16", "Q8_0", "Q4_0", "Q4_K", "IQ1_S"):
                self.assertIn(
                    f"| {p} | {layout.length:,} | {rates[p, 'pp128']:,.1f} | "
                    f"{rates[p, 'tg64']:,.1f} |",
                    page,
                )

    def test_exl2_equal_budget(self):
        totals = {
            name: sum(exl2.ledger(plan).values()) for name, plan in exl2.PLANS.items()
        }
        self.assertEqual(totals["uniform3"], totals["mixed3"])
        self.assertEqual(totals["mixed3.5"], 114688 + 1024 + 8 + 16 + 2048)
        guide = gguf.CASE.parents[1] / "toolkits" / "exl2.md"
        lines = guide.read_text(encoding="utf-8").splitlines()
        for record in rows(gguf.CASE / "exl2.csv"):
            name = record["plan"]
            bits = exl2.PLANS[name]
            self.assertIn(
                f"| {name} | {', '.join(map(str, bits))} | {sum(bits) / len(bits):.1f} | "
                f"{totals[name]:,} | {int(record['file_B']):,} | {float(record['relative_error']):.4%} |",
                lines,
            )
        with redirect_stdout(io.StringIO()):
            exl2.replay()
