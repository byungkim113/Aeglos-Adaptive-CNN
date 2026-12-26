import unittest
from PIL import Image
import zoom_demo as demo


class DemoTest(unittest.TestCase):
    def test_small_unlabeled_input(self):
        row = demo.analyze([("</script>.png",None,Image.new("RGB",(32,32)))])["photos"][0]
        self.assertIsNone(row["zoom"])
        self.assertIsNone(row["label"])
        for mode in ("released","candidate"):
            self.assertIsNone(row[mode][1])
        self.assertNotIn("</script>.png",demo.render({"photos":[row]}))

    def test_original_and_zoom(self):
        im = Image.new("RGB",(200,96))
        row = demo.analyze([("test","cat",im)])["photos"][0]
        self.assertNotEqual(row["zoom"],None)
        for model in ("released","candidate"):
            for view in row[model]:
                self.assertEqual(len(view),4)

    def test_loads_reuse_the_centers_and_exclude_zoom(self):
        im = Image.new("RGB", (100, 64))
        data = demo.analyze([("first", None, im), ("second", None, im)])
        self.assertIn("loads", data)
        for model in ("released", "candidate"):
            loads = data["loads"][model]
            self.assertEqual(loads["250"]["four"]["exits"], [4, 4])
            self.assertEqual(loads["800"]["four"]["exits"], [3, 4])
            self.assertIn(loads["950"]["four"]["exits"][0], [1, 2])
            self.assertIsNone(loads["950"]["four"]["correct"])
            for frame in data["photos"]:
                self.assertEqual(frame["scores"][model][-1], frame[model][0])

    def test_switching_between_busy_rates(self):
        sample = ("local", None, Image.new("RGB",(32,32)))
        data = demo.analyze([sample]*20)
        for model in ("released", "candidate"):
            exits = data["loads"][model]["busy"]["four"]["exits"]
            self.assertEqual(exits[:7], [3]*7)
            self.assertIn(exits[7], (1,2))
            self.assertEqual(exits[16:19], [3]*3)
            self.assertEqual(exits[-1], 4)

    def test_empty(self):
        with self.assertRaises(ValueError):
            demo.analyze([])


if __name__=="__main__":
    unittest.main()
