import tempfile
import unittest
from pathlib import Path
import numpy as np


class Study(unittest.TestCase):
    def test_counts_and_latency(self):
        import traffic_study as study
        models = study.inputs(study.ARCHIVE)
        table = study.comparison(models)
        self.assertEqual(len(table), 198)
        for row in table:
            self.assertEqual(row["answered"] + row["dropped"], 555)
            self.assertGreaterEqual(row["p95_arrival_to_answer_ms"],row["mean_core_ms_per_answer"])
            self.assertEqual(row["correct"], sum(row[c+"_correct"] for c in ("cat","dog","deer","horse")))
            self.assertEqual(row["dropped"], sum(row[c+"_dropped"] for c in ("cat","dog","deer","horse")))
            self.assertEqual(sum(row[key] for key in ("layer_3","layer_4","layer_6","mirror")), row["answered"])
        lookup = {(r["traffic"], r["policy"]): r for r in table if r["model"] == "candidate"}
        self.assertEqual(lookup["250/s","Selective mirror"]["correct"], 379)
        self.assertEqual(lookup["250/s","Selective mirror"]["mirror"], 323)
        self.assertEqual(lookup["950/s","Four-level"]["dropped"], 0)
        self.assertEqual(lookup["950/s","Auto"]["dropped"], 143)
        self.assertEqual(lookup["900/s","Four-level"]["correct"], 346)

    def test_order_and_frozen_heads(self):
        import traffic_study as study
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            for name in ("released", "candidate"):
                with np.load(study.ARCHIVE / (name+".npz")) as data:
                    arrays = dict(data)
                if name == "candidate":
                    arrays["early1"][0,0] += 1
                np.savez(folder / (name+".npz"), **arrays)
            with self.assertRaisesRegex(ValueError,"early"):
                study.inputs(folder)

    def test_seed_reproducibility(self):
        import traffic_study as study
        candidate = study.inputs(study.ARCHIVE)["candidate"]
        a = study.reshuffles(candidate, 3)
        self.assertEqual(a, study.reshuffles(candidate, 3))
        self.assertEqual(len(a), 9)
        self.assertEqual([r["scenario"] for r in a[::3]], ["bursts","busy","random"])
        self.assertTrue(all("Fast_correct" in r and "Steady_correct" in r for r in a))
        self.assertTrue(all(r["Four-level_correct"] == r["Capped_correct"] for r in a[:3]))


if __name__ == "__main__":
    unittest.main()
