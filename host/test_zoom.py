import unittest
import numpy as np
from PIL import Image
from zoom import views, resolve, classify, RETRY_MARGIN


def answer(cls, gap):
    return dict(cls=cls, margin=gap, exit=4, cycles=282620, magic=0xa5, overflow=0)


class ZoomTest(unittest.TestCase):
    def test_boundaries_and_ties(self):
        for gap in (RETRY_MARGIN, RETRY_MARGIN+1):
            self.assertFalse(resolve(answer(0, gap), answer(1, gap+1))['retried'])
        r = resolve(answer(0, 99), answer(2, 99))
        self.assertEqual((r['cls'], r['retried'], r['zoom_won'], r['cycles']), (0, True, False, 565240))
        self.assertEqual(resolve(answer(1, 20), answer(2, 21))['cls'], 2)

    def test_pixels(self):
        im = np.zeros((64, 96, 3), np.uint8)
        im[16:48,32:64,1] = 255
        center, zoom = views(Image.fromarray(im))
        self.assertTrue(np.all(zoom[...,1] == 255))
        self.assertEqual(center[...,1].sum(), 16*16*255)
        for side in (32, 63):
            self.assertIsNone(views(Image.new('RGB', (side, 100)))[1])
        self.assertIsNotNone(views(Image.new('RGB', (100, 64)))[1])

    def test_sends_only_needed_views(self):
        class Device:
            def __init__(self, gaps):
                self.calls = 0
                self.gaps = iter(gaps)
            def classify(self, im):
                self.calls += 1
                return answer(self.calls, next(self.gaps))
        big = Image.new("RGB", (164, 200))
        for im,gaps,calls in [(big,[200000],1),(big,[1,2],2),(Image.new('RGB',(32,32)),[1],1)]:
            dev = Device(gaps)
            r = classify(dev, im)
            self.assertEqual((dev.calls,r['cls'],r['cycles']), (calls,calls,calls*282620))

    def test_bad_hardware_result(self):
        for bad in [dict(exit=3), dict(overflow=1), dict(magic=0), dict(margin=-1)]:
            with self.assertRaises(RuntimeError):
                resolve(dict(answer(2, 50), **bad), answer(0, 9))


if __name__ == '__main__':
    unittest.main()
