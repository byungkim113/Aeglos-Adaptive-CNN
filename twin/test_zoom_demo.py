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

    def test_empty(self):
        with self.assertRaises(ValueError):
            demo.analyze([])


if __name__=="__main__":
    unittest.main()
