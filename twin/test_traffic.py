"""Regression checks for the governor model, without external datasets or a board."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from twin import DISABLED, mode_thr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))


class TrafficTests(unittest.TestCase):
    def test_opt_in(self):
        self.assertEqual(mode_thr("auto"), [163932, 116272, DISABLED - 1, 0])
        self.assertEqual(mode_thr("four"), [163932, 116272, DISABLED - 1, 4])
        self.assertEqual(mode_thr("capped"), [163932, 0, DISABLED - 1, 0])
        self.assertEqual(mode_thr("single"), [DISABLED] * 3)
        self.assertEqual(mode_thr("steady"), [DISABLED, DISABLED, DISABLED - 1, 0])

    def test_four_requires_25mhz(self):
        import contextlib
        import io
        from unittest.mock import patch
        import zero7_cnn
        err = io.StringIO()
        with patch.object(sys, "argv", ["host", "--mode", "four", "--hz", "20000000"]), \
                contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            zero7_cnn.main()
        self.assertIn("25000000", err.getvalue())

    def test_both_cutoffs(self):
        from governor_study import FAST, TX, GAP_IDLE, POLICIES, simulate
        for gap, wanted in [(10401, [1, 2, 2]), (10402, [1, 2, 3]), (20804, [1, 2, 3]),
                            (20805, [3, 3, 3]), (60000, [3, 3, 3]), (200000, [4, 4, 4])]:
            for i, expected in enumerate(wanted):
                m = np.zeros((3, 2), dtype=int)
                m[i, 0] = FAST[i]
                trace = []
                simulate([0, TX + GAP_IDLE + gap], m, np.ones((4, 2), int), POLICIES["four"], trace)
                self.assertEqual([r[1] for r in trace], [expected, 4], (gap, i))

    def test_verilator_sweep_expectations(self):
        from governor_study import CAP_CUTOFF, EARLY_CUTOFF, GAP_IDLE
        from verify_governor import expected_first_exit
        for mode, gap, expected in [("four", CAP_CUTOFF - 1, 2), ("four", CAP_CUTOFF, 3),
                                    ("auto", CAP_CUTOFF - 1, 3), ("four", 200000, 4)]:
            self.assertEqual(expected_first_exit(mode, GAP_IDLE + gap, [1, 1]), expected)
        for gap, expected in [(EARLY_CUTOFF - 1, 1), (EARLY_CUTOFF, 3)]:
            self.assertEqual(expected_first_exit("four", GAP_IDLE + gap, [300000, 1]), expected)
        self.assertEqual(expected_first_exit("four", GAP_IDLE + CAP_CUTOFF, [1, 300000]), 2)

    def test_recorded_predictions(self):
        from check_traffic import recorded, replay
        codes, reference = recorded()
        for name, rate, expected in [("800/s", 800, {"auto": 2499, "single": 2530, "four": 2530}),
                                     ("950/s", 950, {"auto": 1973, "four": 2372, "capped": 2372})]:
            times = np.rint(np.arange(len(codes)) * 125e6 / rate).astype(int)
            result = {r["mode"]: r for r in replay(codes, name, times, reference)}
            for mode, correct in expected.items():
                self.assertEqual(result[mode]["correct"], correct)
            self.assertEqual(result["four"]["dropped"], 0)
            # One slow mirrored tail changes the mean without changing p95.
            self.assertEqual(result["four"]["p95_ms"], 2.133216 if rate == 800 else 1.834312)

    def test_overload_comparison(self):
        from governor_study import FAST, POLICIES, HZ, simulate
        m = np.zeros((3, 20), dtype=int)
        m[0, 1::2] = FAST[0]
        times = np.rint(np.arange(20) * HZ / 950).astype(int)
        ok = np.ones((4, 20), dtype=int)
        c, n, _, exits, _ = simulate(times, m, ok, POLICIES["four"])
        self.assertEqual((c, n, exits.tolist()), (20, 20, [9, 10, 0, 1]))
        self.assertLess(simulate(times, m, ok, POLICIES["gov rx/rx/never"])[1], n)

    def test_replay_matches_archived_four_level_rtl(self):
        from check_traffic import ROOT, recorded, replay
        from governor_study import HZ, TX, arrivals

        report = json.loads((ROOT / "build/verified_four.json").read_text())
        self.assertEqual(report["core_mhz"] * 1e6, HZ)
        self.assertEqual(report["transfer_cycles"], TX)
        self.assertEqual(report["sweep_offsets"], 405)
        runs = {(r["load"], r["mode"]): r for r in report["runs"]}
        self.assertEqual(len(runs), len(report["runs"]))
        codes, _ = recorded()
        for name, times in arrivals(len(codes)):
            rows = {r["mode"]: r for r in replay(codes, name, np.rint(times).astype(np.int64))}
            for mode in ("four", "auto", "single", "capped"):
                with self.subTest(load=name, mode=mode):
                    rtl, model = runs.pop((name, mode)), rows[mode]
                    self.assertEqual(rtl["model_disagreements"], 0)
                    self.assertEqual(rtl["images"], model["offered"])
                    self.assertEqual(rtl["correct"], model["correct"])
                    self.assertEqual(rtl["dropped"], model["dropped"])
                    self.assertEqual(rtl["exits"], [model[f"exit{i}"] for i in range(1, 5)])
                    # The RTL starts a queued write on the cycle after the preceding commit.
                    self.assertAlmostEqual(rtl["mean_latency_ms"], model["mean_ms"], delta=2 * 1000 / HZ)
        self.assertFalse(runs)


if __name__ == "__main__":
    unittest.main()
