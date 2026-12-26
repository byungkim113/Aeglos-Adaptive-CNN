"""Offline verification of the staged ablations and utilization parsing."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import stage


class Comparison(unittest.TestCase):
    def test_gates_are_the_only_source_delta(self):
        import compare
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name, changes in (("four", 0), ("fixed", 2), ("auto", 1)):
                dest = root / name
                compare.stage_variant(dest, name)
                compare.verify_variant(dest, name)
                for rel, path in stage.source_files():
                    if rel != "rtl/cnn_core.v":
                        self.assertEqual(stage.sha(path), stage.sha(dest / rel))
                    else:
                        before = path.read_text().splitlines()
                        after = (dest / rel).read_text().splitlines()
                        self.assertEqual(len(before), len(after))
                        self.assertEqual(sum(a != b for a, b in zip(before, after)), changes)
                        self.assertEqual("    wire four_level = 1'b0;" in after, name != "four")
                        self.assertEqual("    wire gov = 1'b0;" in after, name == "fixed")
                with self.assertRaises(FileExistsError):
                    compare.stage_variant(dest, name)
                if name != "four":
                    with self.assertRaises(ValueError):
                        stage.verify_sources(dest)
                (dest / "rtl/cnn_core.v").write_text("altered")
                with self.assertRaises(ValueError):
                    compare.verify_variant(dest, name)

    def test_routed_summary_uses_matched_counts(self):
        import compare
        first = dict(luts=11111, registers=11087, dsps=73, bram_tiles=39)
        second = dict(luts=11160, registers=11097, dsps=73, bram_tiles=39)
        self.assertEqual(compare.difference(second, first),
                         dict(luts=49, registers=10, dsps=0, bram_tiles=0))

    def test_kit_includes_all_vivado_inputs(self):
        import pack
        with TemporaryDirectory() as folder:
            target = Path(folder) / "candidate.zip"
            pack.package(target)
            with ZipFile(target) as kit:
                self.assertIsNone(kit.testzip())
                for script in ("stage.py", "activity.py", "compare.py"):
                    self.assertIn("candidate/" + script, kit.namelist())
                for name in ("images.hex", "vectors.json", "tb_activity.v", "netlist.tcl",
                             "capture.tcl", "estimate.tcl"):
                    self.assertIn("candidate/power/" + name, kit.namelist())

    def test_yosys_counts(self):
        import compare
        types = dict(LUT2=23, LUT6=100, FDRE=12, FDSE=8, CARRY4=200,
                     DSP48E1=75, RAMB36E1=34, RAMB18E1=8)
        self.assertEqual(compare.mapped_counts(types),
                         dict(luts=123, registers=20, dsps=75, bram_tiles=38))
        with self.assertRaises(ValueError):
            compare.mapped_counts({})

    def test_vivado_parser(self):
        import compare
        archive = stage.ROOT / "vivado/out_po16_four"
        result = compare.vivado_counts((archive / "impl_utilization.rpt").read_text())
        self.assertEqual(result, dict(luts=11160, registers=11087, dsps=73, bram_tiles=39))
        with self.assertRaises(ValueError):
            compare.vivado_counts("")


if __name__ == "__main__":
    unittest.main()
