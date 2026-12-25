"""Two-frame SPI pin tests using only the photos already in docs/replay.html.

Run python sim/check_governor.py from any directory. Requires Icarus, NumPy and Pillow.
The last photo of each pair has no following transfer and must always get both passes.
"""
import base64
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "host")]
import golden
from modes import DISABLED, thresholds

# Mode register, one-based replay photo, input rate, expected first exit.
# Horse 1 clears head 1. Dog 2 clears neither early head. Cat 3 clears only head 2.
CASES = (
    (4, 1, 800, 3), (4, 1, 250, 4), (4, 1, 900, 1),
    (4, 3, 900, 2), (4, 2, 900, 3), (4, 2, 950, 2), (4, 1, 950, 1),
    (0, 1, 800, 1), (0, 2, 950, 3),
)
CYCLES = (67838, 106322, 143685, 282620)


def check_pair(directory, p, rows, mode, photo, rate, first):
    rgb = np.array(Image.open(io.BytesIO(base64.b64decode(rows[photo - 1]["png"]))).convert("RGB"))
    assert rgb.shape == (32, 32, 3)
    (directory / "img.hex").write_text("".join(f"{b:02x}{g:02x}{r:02x}\n"
                                                for r, g, b in rgb.reshape(-1, 3)) * 2)
    period = round(1e9 / rate)
    thr = thresholds("four" if mode == 4 else "auto", p["thr"] + [p["retry_thr"]])
    assert thr[3] == mode
    args = [f"+THR{i}={v}" for i, v in enumerate(thr[:3])]
    proc = subprocess.run(["vvp", "-n", "check.vvp", "+N=2", f"+PERIOD={period}", f"+GOV={mode}",
                           *args, "+CLKH=4", "+TLO=20", "+THI=20", "+SLO=100", "+SHI=100"],
                          cwd=directory, check=True, capture_output=True, text=True, timeout=300)
    log = proc.stdout
    if f"Spacing {period} ns" not in log or any(s in log for s in ("FAIL", "ERROR", "TIMEOUT")):
        raise AssertionError(log + proc.stderr)
    ref = golden.infer(p, rgb, thr=[DISABLED, DISABLED, DISABLED - 1])["heads"]
    expected, heads = [], []
    for seq, ex in enumerate((first, 4), 1):
        heads.extend([[h, *map(int, z)] for h, z in ref[:ex]])
        logits = ref[ex - 1][1]
        expected.append([seq, int(logits.argmax()), ex, CYCLES[ex - 1], golden.margin(logits)])
    raw = re.findall(r"RES (\d+) cls (\d+) exit (\d+) cycles (\d+) margin (-?\d+) status (\w+)", log)
    observed = [list(map(int, r[:-1])) for r in raw]
    actual = [list(map(int, line.split()[1:])) for line in log.splitlines() if line.startswith("HEAD ")]
    if observed != expected or heads != actual or any(int(r[-1], 16) & 16 for r in raw):
        raise AssertionError(f"mode={mode} photo={photo} rate={rate} expected {expected}\n{log}")
    print(f"PASS  GOV={mode}  photo {photo}  {rate}/s  exits {first},4  class, cycles, margin, logits", flush=True)


def main():
    p = golden.load(ROOT / "build/params.json")
    page = (ROOT / "docs/replay.html").read_text(encoding="utf8")
    rows = json.JSONDecoder().raw_decode(page.split("const data = ", 1)[1])[0]["rows"]
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for mem in (ROOT / "rtl/gen").glob("*.mem"):
            (directory / mem.name).write_bytes(mem.read_bytes())
        subprocess.run(["iverilog", "-g2012", "-DSIM", "-I", ROOT / "rtl/gen", "-s", "tb_top",
                        "-o", "check.vvp", ROOT / "sim/tb_top.v", ROOT / "rtl/cnn_core.v",
                        ROOT / "rtl/zero7_top.v", ROOT / "rtl/spi_slave.v"], cwd=directory, check=True)
        for case in CASES:
            check_pair(directory, p, rows, *case)


if __name__ == "__main__":
    main()
