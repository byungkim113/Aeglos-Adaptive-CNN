import json
import unittest

import numpy as np

import field
import golden


class FieldTest(unittest.TestCase):
    def test_split(self):
        a, b = (field.rows(k) for k in ("fit", "test"))
        self.assertEqual([len(a), len(b)], [376, 555])
        for name in ("group", "observation", "photo", "sha256"):
            self.assertFalse({r[name] for r in a} & {r[name] for r in b})
        for part in a, b:
            self.assertEqual(len(part), len({r['sha256'] for r in part}))

    def test_reference(self):
        import torch
        p = json.loads(field.BASE.read_text())
        x = np.random.default_rng(328).integers(0, 256, (5,32,32,3), dtype=np.uint8)
        m = field.Tail(p)
        f = field.trunk(x, p)
        z = m(f)
        self.assertTrue(torch.all(z.isfinite()))
        np.testing.assert_array_equal(z.detach().numpy(), golden.logits_batch(golden.load_dict(p), x)[-1])
        self.assertEqual(m.export(p), p)

    def test_predictions(self):
        z = np.array([[10,1,2,3], [220000,1,2,3], [0,8,2,3]])
        z2 = np.array([[1,21,2,3],[1,900000,2,3],[7,1,2,3]])
        picks, run = field.choose(z,z2)
        self.assertEqual(picks.tolist(),[1,0,1])
        self.assertEqual(run.tolist(),[True,False,True])

    def test_metrics(self):
        y = np.array([0,2,1,3])
        r = field.stats(y, np.array([2,2,1,2]))
        self.assertEqual([r['correct'], r['false_deer'], r['missed_deer']], [2,2,0])


if __name__ == "__main__":
    unittest.main()
