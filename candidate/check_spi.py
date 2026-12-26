"""Exercise every governor depth on the candidate via existing SPI test vectors."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "sim"))
import check_governor as sim
import stage


def run_case(case):
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        for name in stage.ROM:
            shutil.copyfile(HERE / "gen" / name, folder / name)
        subprocess.run(["iverilog", "-g2012", "-DSIM", "-I", folder, "-s", "tb_top",
                        "-o", "check.vvp", ROOT / "sim/tb_top.v", ROOT / "rtl/cnn_core.v",
                        ROOT / "rtl/zero7_top.v", ROOT / "rtl/spi_slave.v"], cwd=folder, check=True)
        page = (ROOT / "docs/replay.html").read_text(encoding="utf8")
        rows = json.JSONDecoder().raw_decode(page.split("const data = ", 1)[1])[0]["rows"]
        sim.check_pair(folder, sim.golden.load(HERE / "params.json"), rows, *case)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        stage.prepare(Path(temp) / "source")
    # First results should be mirrored, full, confident early and capped, respectively.
    cases = [(4, 1, 250, 4), (4, 1, 800, 3), (4, 1, 900, 1), (4, 2, 950, 2)]
    with ThreadPoolExecutor(4) as pool:
        for _ in pool.map(run_case, cases):
            pass
