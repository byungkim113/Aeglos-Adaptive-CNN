"""Multi-view second look: does adding final-head logits over zoomed crops of the original photo raise accuracy?

Views are fixed in advance (not tuned on the test set): the whole photo, then the centre and four corner crops at 5/6
of the side (80 of 96 pixels), each resized to 32x32 with area averaging, each with its mirror image.
Runs on the 96x96 STL-10 test photos with the bit-exact integer model at full depth; logits are saved for later analysis.

usage: python train/eval_views.py [--params build/params.json]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import golden  # noqa: E402
from eval_robust import ROOT, STL_MAP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=os.path.join(ROOT, "build", "params.json"))
    ap.add_argument("--sim", type=float, default=0.90)
    args = ap.parse_args()
    ds = torchvision.datasets.STL10(root=os.path.join(ROOT, "data"), split="test", download=False)
    sel = np.isin(ds.labels, list(STL_MAP))
    big = ds.data[sel].transpose(0, 2, 3, 1)
    y = np.vectorize(STL_MAP.get)(ds.labels[sel])
    sims = [np.load(os.path.join(ROOT, "build", "audit", f"stl_test_{q}.npz"))["sim"]
            for q in ("cifar_train", "cinic", "stl_train")]
    keep = np.max(sims, 0) <= args.sim
    p = golden.load(args.params)
    views = {"whole": (0, 0, 96), "centre": (8, 8, 80), "tl": (0, 0, 80), "tr": (0, 16, 80),
             "bl": (16, 0, 80), "br": (16, 16, 80)}
    z, zm = {}, {}
    for name, (r, c, s) in views.items():
        x = np.stack([cv2.resize(np.ascontiguousarray(im[r:r + s, c:c + s]), (32, 32), interpolation=cv2.INTER_AREA)
                      for im in big]).astype(np.uint8)
        z[name] = np.asarray(golden.logits_batch(p, x)[-1])
        zm[name] = np.asarray(golden.logits_flip_final(p, x))
        print("done", name, flush=True)
    np.savez(args.params.replace(".json", "_views.npz"), y=y, keep=keep,
             **{f"z_{k}": v for k, v in z.items()}, **{f"m_{k}": v for k, v in zm.items()})
    corners = ["tl", "tr", "bl", "br"]
    combos = {"whole (1 pass)": z["whole"], "whole+mirror (2)": z["whole"] + zm["whole"],
              "whole+centre (2)": z["whole"] + z["centre"],
              "whole+centre, mirrored too (4)": z["whole"] + zm["whole"] + z["centre"] + zm["centre"],
              "all six views (6)": sum(z.values()), "all six, mirrored too (12)": sum(z.values()) + sum(zm.values())}
    base = combos["whole (1 pass)"].argmax(1) == y
    for k, v in combos.items():
        ok = v.argmax(1) == y
        fixed, broke = int((ok & ~base & keep).sum()), int((~ok & base & keep).sum())
        print(f"{k:32s} all {ok.mean():.4f}  clean {ok[keep].mean():.4f}  (clean: fixed {fixed}, broke {broke})", flush=True)


if __name__ == "__main__":
    main()
