import json
import tempfile
from pathlib import Path
import unittest
import stage


class Activity(unittest.TestCase):
    def test_expected_exits_and_guarded_records(self):
        import activity
        inputs = json.loads((stage.HERE / "power/vectors.json").read_text())
        self.assertEqual(inputs["params"], stage.sha(stage.HERE / "params.json"))
        for mode, exits in dict(single=[3,3,3,3], selective=[3,4,4,4],
                                accuracy=[4,4,4,4], four=[1,2,2,4]).items():
            expected = inputs["modes"][mode]["results"]
            self.assertEqual([row[2] for row in expected], exits)
            log = "\n".join("AEGLOS " + " ".join(map(str, row)) for row in expected)
            with self.assertRaises(ValueError):
                activity.validate(log, expected)
            log += "\nCOMPLETE 4\n"
            self.assertEqual(activity.validate(log, expected), expected)
            for bad in [log.replace("AEGLOS 1 ", "AEGLOS 3 "), log+"FAIL bad magic", log+"TIMEOUT"]:
                with self.assertRaises(ValueError):
                    activity.validate(bad, expected)

    def test_saif_presence_and_duration(self):
        import activity
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.saif"
            path.write_text("(TIMESCALE 1 ps)\n(DURATION 2000000000)\n(INSTANCE tb_activity (INSTANCE dut (NET (q (TC 52)))))")
            self.assertAlmostEqual(activity.saif_seconds(path), .002)
            path.write_text("(DURATION 0)")
            with self.assertRaises(ValueError):
                activity.saif_seconds(path)

    def test_reject_missing_activity(self):
        import activity
        base = (stage.ROOT / "vivado/out_po16_four/impl_power.rpt").read_text()
        with self.assertRaises(ValueError):
            activity.coverage(base)
        for missing in ("0", "NA", "0.0%"):
            with self.assertRaises(ValueError):
                activity.coverage(f"| Design Nets Matched | {missing} |")
        self.assertEqual(activity.coverage("| Design Nets Matched | 95.6% |"), "95.6%")

    def test_vivado_power(self):
        import activity
        rpt = (stage.ROOT / "vivado/out_po16_four/impl_power.rpt").read_text()
        self.assertEqual(activity.total_watts(rpt), .661)
        with self.assertRaises(ValueError):
            activity.total_watts("no power data")


if __name__ == "__main__":
    unittest.main()
