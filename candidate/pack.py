"""Package just the Vivado build, study summaries and optional Pi host."""
import argparse
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile
import stage


def package(path):
    with tempfile.TemporaryDirectory() as tmp:
        stage.prepare(Path(tmp) / "build-check")
    files = list(stage.SOURCES) + ["candidate/gen/" + f for f in stage.ROM]
    files += ["candidate/" + f for f in ("params.json", "fit.json", "SHA256SUMS", "stage.py",
                                        "results.json", "stress.json", "jpeg.json", "replay.json")]
    files += ["candidate/compare.py", "candidate/activity.py"]
    files += ["candidate/power/" + f for f in ("images.hex", "vectors.json", "tb_activity.v",
                                              "netlist.tcl", "capture.tcl", "estimate.tcl")]
    files += ["host/zero7_cnn.py", "host/modes.py", "host/zoom.py"]
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        archive.write(stage.HERE / "DEPLOY.md", "README.md")
        for name in files:
            archive.write(stage.ROOT / name, name)
    print("Created", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.output)
