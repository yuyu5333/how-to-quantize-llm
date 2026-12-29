import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from quantlab.linear import encode
from quantlab.packing import pack_int4

try:
    import ml_dtypes
    import numpy as np
    from safetensors.numpy import save_file
except ModuleNotFoundError:
    np = None
else:
    from quantlab.checkpoint import pack_matrix, restore


@unittest.skipIf(np is None, "install requirements-checkpoint.txt for the optional lab")
class CheckpointTests(unittest.TestCase):
    def test_matrix_agrees_with_scalar_reference(self):
        for width in (1, 7, 16, 129):
            for group in (1, 4, 128):
                w = np.random.default_rng(7).normal(size=(3, width)).astype(np.float16)
                w[0] = 0
                packed, scales = pack_matrix(w, group)
                rows = [encode(row.tolist(), 4, group) for row in w]
                self.assertEqual(
                    packed.tobytes(), pack_int4(q for r in rows for q in r.codes())
                )
                self.assertEqual(scales.tobytes(), b"".join(r.scales for r in rows))

    def test_reject_invalid_matrix(self):
        for value in (
            np.ones(3),
            np.ones((2, 2), dtype=np.int8),
            np.array([[np.nan]], dtype=np.float32),
            np.zeros((0, 3)),
        ):
            with self.assertRaises(ValueError):
                pack_matrix(value, 128)

    def test_shard_listing_conversion_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "fixture.safetensors", Path(tmp) / "w.npz"
            key = "model.layers.0.self_attn.q_proj.weight"
            w = np.array([[1, -2, 3], [0, 0, 0], [4, 5, 6]], dtype=ml_dtypes.bfloat16)
            save_file({key: w, "bias": np.zeros(3, np.float16)}, str(src))
            cmd = [sys.executable, "-m", "quantlab.checkpoint", str(src)]
            self.assertEqual(
                subprocess.check_output(cmd, text=True).strip(), f"{key} [3, 3]"
            )
            cmd += ["--key", key, "--group-size", "2", "--output", str(dst)]
            subprocess.run(cmd, check=True, capture_output=True)
            expected = [encode(r.tolist(), 4, 2).decode() for r in w.astype(float)]
            np.testing.assert_array_equal(restore(dst), expected)
            original = dst.read_bytes()
            self.assertNotEqual(
                subprocess.run(cmd, check=False, capture_output=True).returncode, 0
            )
            self.assertEqual(dst.read_bytes(), original)
