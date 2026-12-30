"""Order, timing, profile and arithmetic controls for the Qwen inference lab."""

import unittest
from collections import Counter


def example():
    from quantlab.qwen3 import timings as t

    entries = []
    for b, pos, v, c, i, p in t.schedule():
        ms = (b + 1) * (1 if v == "V8" else b + 2)
        entries.append(
            dict(
                block=b,
                slot=pos,
                version=v,
                context=c,
                trial=i,
                phase=p,
                tokens=c if p == "prefill" else 32,
                wall_ns=(ms + i) * 1_000_000,
                cuda_ns=ms * 1_000_000,
                model_B=t.resident(v),
                peak_B=t.resident(v) + 80_000_000,
            )
        )
    return entries


class TimingTests(unittest.TestCase):
    def test_order_balanced_at_each_slot_and_length(self):
        from quantlab.qwen3 import timings as t

        self.assertEqual(len(set(t.schedule())), 504)
        self.assertEqual(len(set(t.ORDERS)), 6)
        for pos in range(3):
            self.assertEqual(
                Counter(row[pos] for row in t.ORDERS), {"V0": 2, "V6": 2, "V8": 2}
            )
        self.assertEqual(t.contexts(0), (128, 512))
        self.assertEqual(t.contexts(1), (512, 128))
        self.assertEqual(t.resident("V0"), 1192099840 + 256)
        self.assertEqual(t.resident("V6"), t.resident("V0"))
        self.assertEqual(t.resident("V8"), 545259520 + 256)

    def test_reject_incomplete_duplicate_wrong_stage_or_switched_trial(self):
        from quantlab.qwen3 import timings as t

        data = example()
        t.verify_times(data)
        for changes in (
            {"block": -1},
            {"slot": 2},
            {"version": "V8"},
            {"trial": 99},
            {"wall_ns": 0},
            {"cuda_ns": 0},
            {"peak_B": 1},
            {"model_B": 4},
            {"phase": "decode"},
            {"tokens": 127},
            {"context": 512},
        ):
            with self.assertRaises(ValueError):
                t.verify_times([dict(data[0], **changes), *data[1:]])
        for bad in (data[:-1], [data[1], *data[1:]], data + [data[0]]):
            with self.assertRaises(ValueError):
                t.verify_times(bad)

    def test_paired_ratios_not_ratio_of_unpaired_medians(self):
        from quantlab.qwen3 import timings as t

        samples = example()
        for r in samples:
            ms = (
                [1, 2, 4, 8, 16, 32] if r["version"] == "V8" else [32, 16, 8, 4, 2, 1]
            )[r["block"]]
            r.update(wall_ns=ms * 1_000_000)
        s = t.paired(samples, "decode", 128, "V6")
        self.assertEqual(s["ratio"], 1.25)
        self.assertEqual((s["low"], s["high"], s["wins"]), (1 / 32, 32, 3))
        self.assertEqual(t.summary(samples, "V8", "decode", 128)["wall_ms"], 6.0)

    def test_invalid_protocol_is_not_a_hidden_override(self):
        from quantlab.qwen3 import timings as t, CASE

        rec = t.protocol(CASE / "quality")
        t.verify_protocol(rec, CASE / "quality")
        for key, value in (
            ("warmup", 0),
            ("decode", 31),
            ("cache", "static"),
            ("batch", 4),
            ("trace", "private-path"),
            ("quality_sha256", "0" * 64),
        ):
            with self.assertRaises(ValueError):
                t.verify_protocol(dict(rec, **{key: value}), CASE / "quality")

    def test_profiles_prove_execution(self):
        from quantlab.qwen3 import timings as t

        rows = []
        for v, c, p in t.profiles():
            rows.append(
                dict(
                    version=v,
                    context=c,
                    phase=p,
                    linear_calls=1 if v == "V8" else 197,
                    packed_calls=196 if v == "V8" else 0,
                    tinygemm=196 if v == "V8" else 0,
                    sdpa_calls=28,
                    cuda_events=1400,
                    projection_ns=123,
                    head_ns=10,
                    attention_ns=12,
                )
            )
        t.verify_profiles(rows)
        for change in (
            dict(packed_calls=0),
            dict(tinygemm=0),
            dict(sdpa_calls=0),
            dict(head_ns=0),
            dict(cuda_events=1),
        ):
            with self.assertRaises(ValueError):
                t.verify_profiles([*rows[:-1], dict(rows[-1], **change)])

    def test_micro_sweep_and_error_bound(self):
        from quantlab.qwen3 import timings as t

        data = []
        for name, m, v, i, slot in t.micros():
            data.append(
                dict(
                    layer=name,
                    m=m,
                    version=v,
                    trial=i,
                    slot=slot,
                    elapsed_ns=4000,
                    relative_l2=0.004,
                    max_abs=0.08,
                )
            )
        self.assertEqual(len(t.SHAPES_TO_TIME), 5)
        self.assertTrue({1, 15, 16, 17, 31, 32, 33, 128, 512}.issubset(t.M))
        t.verify_micro(data)
        for change in (
            {"m": 0},
            {"slot": 3},
            {"version": "V0"},
            {"elapsed_ns": 0},
            {"relative_l2": 0.016},
            {"max_abs": "nan"},
        ):
            with self.assertRaises(ValueError):
                t.verify_micro([dict(data[0], **change), *data[1:]])
        with self.assertRaises(ValueError):
            t.verify_micro(data[:-1])


class HarnessTests(unittest.TestCase):
    def test_commands_require_verified_data(self):
        import subprocess
        import sys
        import tempfile

        with tempfile.TemporaryDirectory() as empty:
            for args, expected in [
                (["performance", empty], "manifest.json"),
                (
                    [
                        "benchmark",
                        "--inputs",
                        empty,
                        "--quality",
                        empty,
                        "--models",
                        empty,
                        "--out",
                        empty,
                    ],
                    "missing or changed input",
                ),
            ]:
                proc = subprocess.run(
                    [sys.executable, "-m", "quantlab.qwen3", *args],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(expected, proc.stderr)

    def test_each_trial_gets_a_fresh_cache_and_one_forced_id_per_step(self):
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            self.skipTest("optional Torch harness")
        import torch
        from types import SimpleNamespace
        from quantlab.qwen3.perf import prefill, decode

        seen = []

        def fake(x, *, past_key_values=None, use_cache, logits_to_keep):
            self.assertTrue(use_cache)
            self.assertEqual(logits_to_keep, 1)
            seen.append((x.tolist()[0], past_key_values))
            return SimpleNamespace(past_key_values=(past_key_values or 0) + x.size(1))

        ids = torch.arange(36).view(1, -1)
        for _ in range(2):
            cache = prefill(fake, ids[:, :4])
            self.assertEqual(decode(fake, ids[:, 4:].split(1, 1), cache), 36)
        self.assertEqual(
            seen, [([0, 1, 2, 3], None), *(([i], i) for i in range(4, 36))] * 2
        )


class ArchiveReplay(unittest.TestCase):
    def test_archived_graph_and_profiling_evidence(self):
        import tempfile
        from pathlib import Path
        from shutil import copytree
        from quantlab.qwen3 import CASE, timings
        from quantlab.audit import read_json, write_json

        data, profile, micro = timings.audit(CASE / "performance", CASE / "quality")
        self.assertEqual((len(data), len(profile), len(micro)), (504, 12, 1120))
        with tempfile.TemporaryDirectory() as tmp:
            d = copytree(CASE / "performance", Path(tmp) / "benchmark")
            info = read_json(d / "manifest.json")
            info["protocol"]["quality_sha256"] = "1" * 64
            write_json(d / "manifest.json", info)
            with self.assertRaisesRegex(ValueError, "run settings"):
                timings.audit(d, CASE / "quality")

    def test_chart_uses_the_checked_times_and_has_all_seventy_cells(self):
        from xml.etree import ElementTree
        from quantlab.qwen3 import CASE, chart, timings

        timed, _, micro = timings.audit(CASE / "performance", CASE / "quality")
        root = ElementTree.fromstring(chart.svg(timed, micro))
        text = [x.text or "" for x in root.findall(".//{*}text")]
        self.assertEqual(sum(s.endswith("×") for s in text), 70)
        self.assertIn("14.17 ms", text)
        self.assertIn("23.06 ms", text)
        self.assertIn("619.1 MiB", text)
        self.assertIn("1,232.5 MiB", text)


class DispatchTests(unittest.TestCase):
    def test_every_fixed_step_has_equal_logits_and_a_partner(self):
        from quantlab.qwen3 import dispatch as d

        data = [
            dict(
                block=b,
                position=s,
                version=v,
                context=c,
                trial=i,
                mode=mode,
                wall_ns=2000,
                logits="exact",
            )
            for b, s, v, c, i, mode in d.schedule()
        ]
        self.assertEqual(len(data), 576)
        d.verify(data)
        for changes in (
            dict(logits="close"),
            dict(mode="graph"),
            dict(context=512),
            dict(wall_ns=0),
            dict(trial=8),
        ):
            with self.assertRaises(ValueError):
                d.verify([dict(data[0], **changes), *data[1:]])
        with self.assertRaises(ValueError):
            d.verify(data[:-1])

    def test_anonymous_kernel_classes_and_split_reduction(self):
        from quantlab.qwen3.dispatch import classify

        wide = "void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>"
        narrow = "void cutlass::Kernel2<cutlass_80_wmma_tensorop_s161616gemm_bf16_16x16_64x1_tn_align8>"
        self.assertEqual(classify([wide]), ("cutlass_128x2", 0))
        self.assertEqual(
            classify([narrow, "void cublasLt::splitKreduce_kernel<...>"]),
            ("cutlass_64x1", 1),
        )
        self.assertEqual(
            classify(["void at::native::tinygemm_m16n8k16_chunk_kernel<...>"]),
            ("tinygemm", 0),
        )
        self.assertEqual(classify(["unrecognized trace"]), ("other", 0))
        with self.assertRaises(ValueError):
            classify([])
