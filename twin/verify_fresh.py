"""Run the fresh Open Images photos through the real RTL and compare with the integer model and fresh_photos.json.

Run train/fetch_openimages.py and train/eval_fresh.py first.
usage: python twin/verify_fresh.py [--workers 12]
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from twin import DISABLED, ROOT, Twin, mode_thr

sys.path.insert(0, str(Path(ROOT) / "train"))
import golden  # noqa: E402

MODES = {"careful": mode_thr("accuracy"), "fast": mode_thr("adaptive")[:2] + [DISABLED]}


def init():
    global twin, params
    twin, params = Twin(), golden.load(Path(ROOT) / "build" / "params.json")


def check(x):
    z = golden.logits_batch(params, x)
    both = z[-1] + golden.logits_flip_final(params, x)
    out = []
    for i, im in enumerate(x):
        row = []
        for mode, thr in MODES.items():
            r = twin.classify(im, thr)
            ref = [v[i].tolist() for v in z[:min(r["exit"], 3)]]
            if r["exit"] == 4:
                ref[-1] = both[i].tolist()
            margins = [sorted(v)[-1] - sorted(v)[-2] for v in ref]
            want = 4 if mode == "careful" else next((h + 1 for h in range(2) if h < len(ref) and margins[h] >= thr[h]), 3)
            assert r["exit"] == want and r["z"] == ref and r["cls"] == int(np.argmax(ref[-1])), (mode, i, r, ref)
            row.append(r["cls"])
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    f = np.load(Path(ROOT) / "data" / "openimages" / "fresh.npz")
    path = Path(ROOT) / "build" / "fresh_photos.json"
    report = json.loads(path.read_text())
    with multiprocessing.Pool(args.workers, init) as pool:
        for view in ("whole", "subject"):
            cls = np.concatenate(pool.map(check, np.array_split(f[view], 4 * args.workers), 1))
            for k, mode in enumerate(MODES):
                right = int((cls[:, k] == f["y"]).sum())
                assert right == report["views"][view][mode]["correct"], (view, mode, right)
                print(f"{view:8s} {mode:8s} {right} of {len(cls)} correct", flush=True)
    report["rtl"] = "every class, exit and logit equal to the integer model, both views and both modes"
    path.write_text(json.dumps(report, indent=1))
    print("PASS: RTL equals the integer model on the fresh photos")


if __name__ == "__main__":
    main()
