import shutil
import tempfile
import unittest
from pathlib import Path
import stage


class StagingTest(unittest.TestCase):
    def test_fresh_workspace_only(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/"zoom"
            stage.prepare(target)
            self.assertEqual(stage.sha(target/"build/params.json"), stage.sha(stage.HERE/"params.json"))
            self.assertFalse((target/"vivado/out").exists())
            self.assertFalse((target/"vivado/out_po16_four").exists())
            stage.verify_sources(target)
            with self.assertRaises(FileExistsError):
                stage.prepare(target)
            (target/"rtl/gen/hw.mem").write_text("bad")
            with self.assertRaises(ValueError):
                stage.verify_sources(target)

    def test_reject_missing_outputs_and_archived_release(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "build"
            stage.prepare(target)
            with self.assertRaisesRegex(ValueError, "Missing"):
                stage.verify(target)
            out = target / "vivado/out"
            out.mkdir()
            for name in stage.REPORTS:
                shutil.copyfile(stage.ROOT / "vivado/out_po16_four" / name, out / name)
            with self.assertRaisesRegex(ValueError, "released bitstream"):
                stage.verify(target)
            self.assertFalse((out / "OUTPUTS.sha256").exists())

    def test_routed_clock_and_valid_endpoints(self):
        archived = stage.ROOT / "vivado/out_po16_four/impl_timing.rpt"
        report = archived.read_text()
        self.assertEqual(stage.routed_timing(report), [.272, .032, 3.02])
        for wrong in (report.replace("Routed", "Placed"),
                      report.replace("125.000", "120.000"),
                      report.replace("7s25-csga225", "7s50-csga225"),
                      report.replace("0.272", "-0.003"),
                      report.replace("20752", "0")):
            with self.assertRaises(ValueError):
                stage.routed_timing(wrong)

    def test_reject_missing_or_failed_timing(self):
        with self.assertRaises(ValueError):
            stage.timing("no timing")
        with self.assertRaises(ValueError):
            stage.timing("WNS(ns) TNS(ns) WHS(ns) WPWS(ns)\n-----\n-0.04 -2 2 200 0 0 0 40 0 0 0 100")
        archived = stage.ROOT/"vivado/out_po16_four/impl_timing.rpt"
        if archived.exists():
            self.assertEqual(stage.timing(archived.read_text()),[.272,.032,3.02])


if __name__=="__main__":
    unittest.main()
