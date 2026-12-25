"""Offline checks for Team Aeglos's photo experiment. No external images required."""
import unittest

import numpy as np

import golden
import rehearse as lab


class RehearsalTests(unittest.TestCase):
    def test_split(self):
        rows = lab.manifest()
        self.assertEqual(len(rows), 256)
        self.assertEqual(len({r['sha256'] for r in rows}), 256)
        self.assertEqual({r["year"] for r in rows if r["split"] == "development"}, {"2024"})
        self.assertEqual({r["year"] for r in rows if r["split"] == "rehearsal"}, {"2025"})
        bad = rows.copy()
        bad[-1] = dict(bad[-1], sha256=bad[0]['sha256'])
        with self.assertRaises(ValueError):
            lab.validate(bad)

    def test_scene_splits(self):
        rows = lab.manifest()
        self.assertEqual(len(lab.visible_rows(rows, "development")), 91)
        self.assertEqual(len(lab.visible_rows(rows, "rehearsal")), 107)
        self.assertTrue(all(r["year"] == "2024" for r in lab.visible_rows(rows, "development")))

    def test_final_features(self):
        p = golden.load(lab.MODEL)
        x = np.random.default_rng(3).integers(0, 256, (2, 32, 32, 3), dtype=np.uint8)
        f = lab.features(p, x)
        np.testing.assert_array_equal(lab.logits(f, p["heads"][-1]), golden.logits_batch(p, x)[-1])

    def test_folds_group_views(self):
        labels = np.repeat(np.arange(4), 8)
        groups = lab.folds(labels)
        for k in range(4):
            np.testing.assert_array_equal(np.bincount(labels[groups == k]), [2, 2, 2, 2])

    def test_learning_and_export(self):
        p = golden.load(lab.MODEL)
        h = p["heads"][-1]
        original = h["w"].copy()
        f = np.eye(64, dtype=np.int64)[:4] * 4096
        y = (lab.logits(f, h).argmax(1) + 1) % 4
        y = np.arange(4) if len(set(y)) < 4 else y
        learned = lab.fit(h, np.stack([f, f, f]), y, .01)
        self.assertFalse(np.array_equal(learned['w'], original))
        self.assertTrue(np.all(np.abs(learned['w']) <= 127))
        self.assertTrue(np.all(np.abs(learned['b']) < 2**31))
        np.testing.assert_array_equal(h['w'], original)
        np.testing.assert_array_equal(lab.logits(f, learned, views=2).argmax(1), y)

    def test_known_blur(self):
        x = np.zeros((2, 32, 32, 3), np.uint8)
        x[:, :, 12:19] = 200
        softened = lab.stress(x, "motion")
        restored = lab.deblur(softened)
        mse = lambda a: np.mean((x.astype(float) - a)**2)
        self.assertLess(mse(restored), mse(softened))
        self.assertEqual(restored.dtype, np.uint8)
        self.assertTrue(np.all(lab.deblur(np.full_like(x, 125)) == 125))

    def test_train_and_seal(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        h = golden.load(lab.MODEL)["heads"][-1]
        y = np.repeat(np.arange(4), 4)
        f = np.eye(64, dtype=np.int64)[y] * 4096
        views = np.stack([f, f, f])
        chosen, scores = lab.select(h, views, y)
        self.assertIn(chosen, lab.LAMBDAS)
        self.assertEqual(len(scores), len(lab.LAMBDAS))
        with TemporaryDirectory() as d:
            d = Path(d)
            lab.seal(d, h, chosen, scores)
            self.assertEqual(lab.candidate(d)["heads"][-1]["w"].shape, (4, 64))
            (d / "candidate.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed"):
                lab.candidate(d)

    def test_archived_weights_and_photo_comparison(self):
        h = lab.archived()
        self.assertEqual(h["w"].shape, (4, 64))
        self.assertTrue(np.all(np.abs(h["w"]) <= 127))
        x = np.zeros((1, 32, 32, 3), dtype=np.uint8)
        result = lab.predict(x, h)
        self.assertEqual(result.shape, (1, 2))
        self.assertTrue(np.all((result >= 0) & (result < 4)))

    def test_compare_labeled_and_unlabeled_folder(self):
        import csv
        import io
        from contextlib import redirect_stdout
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from PIL import Image

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            with self.assertRaisesRegex(ValueError, "No readable images"):
                lab.compare_folder(folder, False)
            (folder / "dog").mkdir()
            Image.new("RGB", (85, 45)).save(folder / "dog" / "dark,wide.jpg")
            Image.new("RGB", (42, 71)).save(folder / "other.png")
            for restore in [False, True]:
                out = io.StringIO()
                with redirect_stdout(out):
                    lab.compare_folder(folder, restore)
                rows = list(csv.DictReader(io.StringIO(out.getvalue())))
                self.assertEqual([r["label"] for r in rows], ["dog", ""])
                self.assertEqual(rows[0]["photo"], "dog/dark,wide.jpg")
                self.assertTrue(all(r["baseline_mirrored"] in lab.CLASSES for r in rows))

    def test_stored_jpegs(self):
        x, y = lab.jpeg_sheet()
        self.assertEqual(x.shape, (3116, 32, 32, 3))
        np.testing.assert_array_equal(np.bincount(y), [765, 791, 769, 791])

    def test_blind_replay(self):
        x = np.zeros((3, 32, 32, 3), dtype=np.uint8)
        a = lab.replay(x, [0, 1, 2])
        b = lab.replay(x, [2, 3, 0])
        for load, modes in a.items():
            for mode, counts in modes.items():
                self.assertEqual(counts["offered"], 3)
                self.assertLessEqual(counts["correct"] + counts["dropped"], 3)
                self.assertEqual(counts["dropped"], b[load][mode]["dropped"])

    def test_compare(self):
        h = golden.load(lab.MODEL)["heads"][-1]
        y = np.arange(4)
        a = np.eye(64, dtype=np.int64)[y] * 2048
        result = lab.compare((a, a), h, h, y)
        self.assertEqual(result['fixed'], 0)
        self.assertEqual(result['regressed'], 0)
        self.assertEqual(result['baseline'], result['candidate'])

    def test_metrics(self):
        y = np.array([0, 0, 1, 2, 3])
        p = np.array([1, 0, 0, 2, 0])
        r = lab.metrics(y, p)
        self.assertEqual((r['correct'], r['cat_dog_swaps']), (2, 2))
        self.assertEqual(r['confusion'][0], [1, 1, 0, 0])

    def test_calibration(self):
        # Low-confidence cat gets a mirror at a higher class-specific threshold.
        z = np.array([[98000, 0, 0, 0], [0, 0, 98000, 0], [0, 120000, 0, 0]])
        both = np.array([[0, 200000, 0, 0]] * 3)
        choice, retry = lab.retry(z, both, [120000, 120000, 76303, 76303])
        np.testing.assert_array_equal(choice, [1, 2, 1])
        np.testing.assert_array_equal(retry, [True, False, False])


if __name__ == "__main__":
    unittest.main()
