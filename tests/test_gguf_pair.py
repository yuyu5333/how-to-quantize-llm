"""Balanced GGUF runs and sanitized profiler summaries."""

import unittest
from collections import Counter


class EqualSizePair(unittest.TestCase):
    def test_warmup_and_order_are_balanced_and_separate(self):
        from quantlab import gguf_pair as g

        plan = list(g.schedule())
        self.assertEqual(len(plan), 48)
        for warm in ("default", "off"):
            for pos in (0, 1):
                self.assertEqual(
                    Counter(
                        v
                        for b, mode, slot, v, p in plan
                        if mode == warm and slot == pos and p == "pp128"
                    ),
                    {"Q4_0": 3, "Q4_K": 3},
                )
        self.assertEqual(sum(plan[i][1] == "default" for i in range(0, 48, 8)), 3)
        data = [
            dict(
                block=b,
                warmup=w,
                position=slot,
                preset=v,
                phase=p,
                **{f"ns_{i}": 90 + i for i in range(1, 8)},
            )
            for b, w, slot, v, p in plan
        ]
        g.verify(data)
        for wrong in (
            data[:-1],
            [data[1], *data[1:]],
            [dict(data[0], ns_6=0), *data[1:]],
            [dict(data[0], warmup="on"), *data[1:]],
        ):
            with self.assertRaises(ValueError):
                g.verify(wrong)

    def test_first_sample_uses_the_median_of_the_next_six(self):
        from quantlab import gguf_pair as g

        self.assertEqual(g.first([15, 5, 5, 9, 11, 12, 13]), (0.5, True))
        self.assertEqual(g.first([10, 10, 10, 10, 10, 10, 10]), (0.0, False))

    def test_profile_summary_cannot_swap_type_ids_or_hide_an_empty_trace(self):
        from quantlab import gguf_pair as g

        data = [
            dict(
                preset=v,
                phase=p,
                type_id=2 if v == "Q4_0" else 12,
                mmq=25 if p == "pp128" else 0,
                fixup=25 if p == "pp128" else 0,
                mmvq=3 if p == "pp128" else 1600,
                launches=142 if p == "pp128" else 5504,
            )
            for v in g.PAIR
            for p in g.PHASES
        ]
        g.verify_profiles(data)
        for change in (
            dict(type_id=12),
            dict(launches=0),
            dict(mmq=0),
            dict(fixup=-1),
            dict(mmvq=200),
        ):
            with self.assertRaises(ValueError):
                g.verify_profiles([dict(data[0], **change), *data[1:]])
        with self.assertRaises(ValueError):
            g.verify_profiles(data[:3])

    def test_effective_cuda_settings_and_verbosity(self):
        from quantlab import llama

        log = "offloaded 5/5 layers to GPU\n" + "".join(
            f"llama_context: {key} = {val}\n"
            for n in (128, 64)
            for key, val in [
                ("n_ctx", 256),
                ("n_batch", n),
                ("n_ubatch", n),
                ("flash_attn", "disabled"),
            ]
        )
        llama.check_effective(log)
        for bad in (
            log.replace("5/5", "4/5"),
            log.replace("64", "32"),
            log.replace("disabled", "enabled"),
        ):
            with self.assertRaises((RuntimeError, ValueError)):
                llama.check_effective(bad)
