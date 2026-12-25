"""Local demo and robustness checks. Run python twin/test_contest.py."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import contest
import robustness


class PhotoTests(unittest.TestCase):
    def test_crop_or_pad(self):
        im = Image.new("RGB", (96, 32), "red")
        im.paste("blue", (32, 0, 64, 32))
        center = contest.prepare(im, "center")
        pad = contest.prepare(im, "pad")
        self.assertEqual(center.shape, (32, 32, 3))
        self.assertTrue(np.all(center == [0, 0, 255]))
        self.assertEqual(pad[16, 2].tolist(), [255, 0, 0])
        self.assertEqual(pad[16, 16].tolist(), [0, 0, 255])

    def test_folder_preserves_order_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "dog").mkdir()
            Image.new("RGB", (54, 32), "green").save(folder / "dog" / "one.png")
            Image.new("RGB", (32, 32), "white").save(folder / "two.jpg")
            samples = list(contest.photos(folder))
            self.assertEqual([s[1] for s in samples], ["dog", None])
            data = contest.analyze(samples, "pad")
            self.assertEqual(len(data["photos"]), 2)
            self.assertEqual(data["loads"]["800"]["four"]["exits"], [3, 4])
            self.assertEqual(data["loads"]["950"]["four"]["exits"][-1], 4)
            self.assertIsNotNone(data["photos"][0]["original"])
            self.assertEqual(data["loads"]["800"]["four"]["labelled"], 1)
            self.assertIsNone(data["photos"][1]["label"])

    def test_skip_damaged_file_without_losing_valid_input(self):
        from contextlib import redirect_stderr
        from io import StringIO
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "bad.png").write_bytes(b"broken")
            Image.new("RGB", (32, 32), "green").save(folder / "ok.png")
            with redirect_stderr(StringIO()) as err:
                samples = list(contest.photos(folder))
            self.assertIn("bad.png", err.getvalue())
            self.assertEqual([r[0] for r in samples], ["ok.png"])

    def test_reference_photos_and_rtl_comparison(self):
        rows = contest.replay_rows()
        data = contest.analyze(list(contest.photos())[:4], "center")
        for i, row in enumerate(rows[:4]):
            for mode in ("selective", "accuracy"):
                ex = data["loads"]["250"][mode]["exits"][i]
                ref = row["results"][mode]
                self.assertEqual(ex, ref["exit"])
                score = data["photos"][i]["scores"][ex - 1]
                self.assertEqual(contest.CLASSES[np.argmax(score)], ref["cls"])
        for rate in ["250", "800", "900", "950", "bursts"]:
            self.assertEqual(len(data["loads"][rate]["auto"]["exits"]), 4)
        self.assertEqual(data["loads"]["950"]["four"]["exits"], [1, 2, 2, 4])
        self.assertEqual(data["loads"]["950"]["four"]["dropped"], 0)
        self.assertEqual(data["loads"]["950"]["single"]["dropped"], 1)
        self.assertEqual(data["loads"]["250"]["accuracy"]["latency"][0], 405587)

    def test_offline_html_is_safe_for_file_names(self):
        data = contest.analyze([("</script><b>", None, Image.new("RGB", (64, 32)))], "center")
        self.assertIsNone(data["loads"]["250"]["four"]["correct"])
        html = contest.render(data)
        self.assertNotIn("</script><b>", html)
        self.assertIn("Four-level", html)
        self.assertNotIn("/*DATA*/", html)
        self.assertNotIn("https://", html)
        self.assertIn("\\u003c/script>", html)

    def test_class_specific_mirror(self):
        from check_traffic import recorded
        codes, _ = recorded()
        single, both, y = [codes >> k & 3 for k in (4, 6, 8)]
        results = robustness.retry_study(single, both, y)
        self.assertEqual([r["correct"] for r in results], [2530, 2537, 2557])
        self.assertEqual(results[1]["retries"], 1550)
        self.assertEqual(results[1]["cat_dog_errors"], 195)

    def test_rtl_result_checker(self):
        # First frame of the 800/s horse pair in sim/check_governor.py
        scores = np.zeros((1, 4, 4), int)
        scores[0, 2] = [-93355, 41058, -103772, 250358]
        row = np.array([[1, 3, 3, 0, 143685, 209300, 266652, 122965, *scores[0, 2]]])
        contest.check_stream(row, [0], [3], [266652], scores)
        for col in (0, 1, 2, 4, 5, 6):
            bad = row.copy()
            bad[0, col] += 5
            with self.assertRaisesRegex(ValueError, "Frame 1"):
                contest.check_stream(bad, [0], [3], [266652], scores)

    def test_reject_mismatched_logits(self):
        scores = np.zeros((1, 4, 4), int)
        scores[0, 2] = [-93355, 41058, -103772, 250358]
        row = np.array([[1, 3, 3, 0, 143685, 209300, 266652, 122965, 0, 0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "Frame 1"):
            contest.check_stream(row, [0], [3], [266652], scores)

    def test_perturbations_and_confusions(self):
        samples = list(contest.photos())[:4]
        rows = list(robustness.evaluate(samples))
        self.assertEqual({r["condition"] for r in rows},
                         {"original", "dark", "motion", "jpeg", "shift", "wide", "wide_shift"})
        self.assertEqual({r["fit"] for r in rows}, {"center", "pad"})
        for row in rows:
            self.assertEqual(row["n"], 4)
            self.assertLessEqual(row["cat_dog_errors"], 4 - row["correct"])
        with self.assertRaisesRegex(ValueError, "label"):
            list(robustness.evaluate([("test", None, Image.new("RGB", (32, 32)))]))


if __name__ == "__main__":
    unittest.main()
