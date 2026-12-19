"""Build the offline traffic-slider page: three copies of the chip on the same traffic, one of them self-switching.

Every photo's answer at every exit comes from the integer model that verify_governor.py proves equal to the RTL.
The page only replays those answers with the timing model in slider_sim.js, which verify_slider.py checks against the RTL.

usage: python twin/slider.py [--out build/slider.html]
"""
import argparse
import base64
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from twin import ROOT, mode_thr

sys.path.insert(0, str(Path(ROOT) / "train"))
import golden  # noqa: E402
from governor_study import load  # noqa: E402

BUILD = Path(ROOT) / "build"
HERE = Path(__file__).parent
COLS = 56


def photos():
    """The images of verify_governor.py in the same order, and one code per photo (format in slider_sim.js)."""
    x, y = load("stl")
    perm = np.random.default_rng(0).permutation(len(x))
    x, y = x[perm], y[perm]
    p = golden.load(BUILD / "params.json")
    z = golden.logits_batch(p, x)
    heads = list(z) + [z[-1] + golden.logits_flip_final(p, x)]
    code = np.asarray(y).astype(int) << 8
    for e, v in enumerate(heads):
        code |= v.argmax(1).astype(int) << 2 * e
    thr = mode_thr("auto")
    for e in range(2):
        s = np.sort(z[e], 1)
        code |= (s[:, 3] - s[:, 2] >= thr[e]).astype(int) << 10 + e
    return x, code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BUILD / "slider.html")
    args = ap.parse_args()
    if args.out.suffix.lower() != ".html":
        ap.error("choose an .html output")
    x, code = photos()
    report = json.loads((BUILD / "verified_governor.json").read_text())
    runs = {}
    for r in report["runs"]:
        if r["images"] != len(x):
            sys.exit("verified_governor.json covers a different photo set. Run twin/verify_governor.py first.")
        runs.setdefault(r["load"], {})[r["mode"]] = [round(r["correct_pct"], 2), round(100 * r["dropped"] / len(x), 2)]
    # The saved RTL result on a quiet link must follow from the codes in this page.
    for mode, e in (("auto", 3), ("accuracy", 3)):
        pct = 100 * float((((code >> 2 * e) & 3) == code >> 8 & 3).mean())
        if abs(pct - runs["250/s"][mode][0]) > 0.01:
            sys.exit("verified_governor.json does not match build/params.json. Run twin/verify_governor.py first.")
    rows = -(-len(x) // COLS)
    sheet = np.zeros((rows * 32, COLS * 32, 3), np.uint8)
    for i, im in enumerate(x):
        r, c = divmod(i, COLS)
        sheet[r * 32:r * 32 + 32, c * 32:c * 32 + 32] = im
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    data = dict(photos=code.tolist(), cols=COLS, runs=runs)
    page = (HERE / "slider.html").read_text(encoding="utf-8")
    page = page.replace("/*SIM*/", (HERE / "slider_sim.js").read_text(encoding="utf-8"))
    page = page.replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
    page = page.replace("/*SHEET*/", "data:image/jpeg;base64," + base64.b64encode(jpg).decode())
    args.out.write_text(page, encoding="utf-8")
    print(f"{len(x)} photos, {args.out.stat().st_size / 1e6:.1f} MB saved to {args.out}")


if __name__ == "__main__":
    main()
