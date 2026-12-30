"""Test bit streams, finite codebooks, byte accounting and fresh model-free runs."""

import contextlib
import io
import itertools
import shutil
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from quantlab.extreme import CASE, EXPERIMENTS, SEEDS, WIDTH, pack_trits, unpack_trits
from quantlab.extreme.report import chart, compare, escape_budget, read_results, table

try:
    import ml_dtypes
    import numpy as np
    from safetensors.numpy import load_file
except ModuleNotFoundError:
    np = None
else:
    from quantlab.extreme.codec import inverse_factor, pack, unpack
    from quantlab.extreme.experiment import dataset, run
    from quantlab.extreme.factors import solve_metric
    from quantlab.extreme.scalar import decode_integer, decode_ternary, integer, qtea
    from quantlab.extreme.vector import e8_core, e8p, encode_e8, decode_e8, project_e8
    from quantlab.extreme.verify import verify


class SavedRuns(unittest.TestCase):
    def test_trits_cover_all_bytes_in_the_base_three_alphabet(self):
        seen = set()
        for x in itertools.product((-1, 0, 1), repeat=5):
            data = pack_trits(x)
            self.assertEqual(unpack_trits(data, 5), list(x))
            seen.add(data[0])
        self.assertEqual(seen, set(range(243)))
        self.assertEqual(len(pack_trits([1] * 256)), 52)
        self.assertEqual(unpack_trits(b"\x02", 1), [1])
        with self.assertRaises(ValueError):
            pack_trits([2])
        for raw, n in [(b"\xff", 5), (b"\x03", 1), (b"", 2)]:
            with self.assertRaises(ValueError):
                unpack_trits(raw, n)

    def test_ledger_table_and_plot(self):
        data = read_results(CASE, EXPERIMENTS, SEEDS)
        self.assertEqual(len(data), 54)
        self.assertIn(table(data), (CASE / "README.md").read_text(encoding="utf-8"))
        svg = chart(data)
        ElementTree.fromstring(svg)
        self.assertEqual(svg, (CASE / "storage.svg").read_text(encoding="utf-8"))
        for row in data:
            p = row["method"]
            if p in ("gptq3", "rtn3"):
                self.assertEqual(int(row["payload_B"]), 25600)
            if p in ("nanoquant", "shaman"):
                self.assertEqual(8 * int(row["payload_B"]) / WIDTH**2, 0.625)
            if p.startswith("e8"):
                self.assertEqual(int(row["side_B"]), 66 + 20 * int(row["escapes"]))
            if p == "aqlm":
                self.assertEqual(int(row["side_B"]), 2 * 256 * 8 * 2)
            if p == "bf16":
                self.assertEqual(float(row["output_error"]), 0)

    def test_e8_budget_boundary_and_paired_errors(self):
        data = read_results(CASE, EXPERIMENTS, SEEDS)
        report = escape_budget(data, [457, 458])
        self.assertIn("25,600 B", report)
        self.assertRegex(report, r"457\s+25,590 B\s+-10 B")
        self.assertRegex(report, r"458\s+25,610 B\s+\+10 B")
        self.assertIn("seed 11 = 781, seed 23 = 808, seed 37 = 795", report)
        for n in (-1, 8193):
            with self.assertRaises(ValueError):
                escape_budget(data, [n])
        for seed in SEEDS:
            pair = {r["method"]: r for r in data if int(r["seed"]) == seed}
            a, b = pair["rtn3"], pair["gptq3"]
            self.assertEqual(a["file_B"], b["file_B"])
            self.assertLess(
                float(b["calibration_error"]), float(a["calibration_error"])
            )
            self.assertGreater(float(b["output_error"]), float(a["output_error"]))

    def test_reject_corrupt_or_incomplete_ledgers(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            for name in ("fields.csv", "metrics.csv"):
                shutil.copy(CASE / name, path / name)
            fields = path / "fields.csv"
            data = fields.read_text(encoding="utf-8")
            for broken in (
                data.replace("131072", "131071", 1),
                data.splitlines()[0] + "\n",
            ):
                fields.write_text(broken, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_results(path, EXPERIMENTS, SEEDS)


@unittest.skipIf(
    np is None, "install requirements-extreme.txt for the projection experiments"
)
class ProjectionLab(unittest.TestCase):
    def test_pack_widths_and_padding(self):
        rng = np.random.default_rng(9)
        for bits in range(1, 9):
            x = rng.integers(0, 1 << bits, (7, 5))
            encoded = pack(x, bits)
            self.assertEqual(encoded.nbytes, (x.size * bits + 7) // 8)
            np.testing.assert_array_equal(x, unpack(encoded, bits, x.shape))
        self.assertEqual(pack([7, 1, 2], 3).tolist(), [143, 0])
        with self.assertRaises(ValueError):
            pack([8], 3)
        with self.assertRaises(ValueError):
            unpack(np.array([255], dtype=np.uint8), 3, (2,))

    def test_block_inverse_and_no_correlation_control(self):
        w, _, _, _ = dataset(11)
        x = np.eye(WIDTH)
        u = inverse_factor(x)
        np.testing.assert_allclose(u.T @ u, x * (WIDTH / 1.01))
        a, b = integer(w, 3), integer(w, 3, x)
        np.testing.assert_array_equal(decode_integer(a, 3), decode_integer(b, 3))

    def test_qtea_position_and_scalar_storage(self):
        w, x, _, _ = dataset(11)
        plain, extra = qtea(w, x)
        diff = decode_ternary(extra) - decode_ternary(plain)
        mask = unpack(extra["mask"], 1, (WIDTH,))
        self.assertEqual(mask.sum(), 13)
        self.assertFalse(diff[:, mask == 0].any())
        groups = diff[:, mask == 1].T.reshape(-1, 4)
        self.assertLessEqual(np.count_nonzero(groups, axis=1).max(), 1)
        self.assertEqual(extra["residual"].view(ml_dtypes.float8_e4m3fn).size, 13 * 64)

    def test_lattices_and_sparse_override(self):
        points = e8_core()
        self.assertEqual(points.shape, (65536, 8))
        self.assertEqual(np.sum((points**2).sum(axis=1) <= 40), 56881)
        self.assertEqual(len(np.unique(e8p(), axis=0)), 65536)
        # This positive vector lies on the partially included outer shell.
        last = np.array(
            [[3, 1, 1, 1, 0, 0, 0, 0], [4, 2, 0, 0, 0, 0, 0, 0]], dtype=float
        )
        chosen = np.vstack([points[[1, -1]] / 2, last])
        saved = encode_e8(chosen)
        self.assertEqual(saved["positions"].tolist(), [2, 3])
        self.assertEqual(saved["coordinates"].nbytes + saved["positions"].nbytes, 40)
        np.testing.assert_array_equal(decode_e8(saved), chosen)
        np.testing.assert_array_equal(project_e8(chosen), chosen)
        with self.assertRaises(ValueError):
            encode_e8(np.array([[1, 0, 0, 0, 0, 0, 0, 0]]))
        rng = np.random.default_rng(1)
        x = rng.normal(0, 0.35, (16, 8))
        brute = np.min(
            np.sum((x[:, None, :] - points[None, :, :] * 0.5) ** 2, axis=-1), axis=1
        )
        np.testing.assert_allclose(np.sum((x - project_e8(x)) ** 2, axis=-1), brute)

    def test_two_sided_solve_including_identity_limit(self):
        rng = np.random.default_rng(10)
        left, right, rhs = rng.normal(size=(3, 5, 5))
        left, right = left.T @ left, right.T @ right
        out = solve_metric(np.linalg.eigh(left), right, rhs, 0.3)
        np.testing.assert_allclose(left @ out @ right + 0.3 * out, rhs, atol=1e-10)
        eye = np.eye(5)
        base = solve_metric(np.linalg.eigh(eye), right, rhs, 0.3)
        np.testing.assert_allclose(base @ right + 0.3 * base, rhs, atol=1e-10)

    def test_real_files_reload_and_missing_projection(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "results"
            methods = ["baseline", "gptq", "awq", "qtea"]
            run(folder, methods, (11,))
            compare(read_results(folder, methods, (11,)))
            with contextlib.redirect_stdout(io.StringIO()):
                verify(folder)
            ref = load_file(folder / "11-bf16.safetensors")["codes"]
            self.assertEqual(ref.dtype, np.uint16)
            (folder / "11-bf16.safetensors").unlink()
            with self.assertRaises(ValueError):
                verify(folder)
