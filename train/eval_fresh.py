"""Score the shipped network once on the fresh Open Images set (fetch_openimages.py). Reporting only, never tuning.

usage: python train/eval_fresh.py     -> build/fresh_photos.json, build/fresh_photos.png
"""
import hashlib
import json
import os

import cv2
import numpy as np
import torch

import golden
from audit_overlap import feat, hwc
from eval_robust import ROOT, load_stl4
from governor_study import FAST
from train import load_cifar4, load_cinic4

CLASSES = ["cat", "dog", "deer", "horse"]


def interval(k, n, z=1.96):
    """95 % Wilson interval."""
    p = k / n
    m, r = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * float(v / (1 + z * z / n)), 1) for v in (m - r, m + r)]


def main():
    torch.set_num_threads(2)
    f = np.load(os.path.join(ROOT, "data", "openimages", "fresh.npz"))
    y = f["y"]
    path = os.path.join(ROOT, "build", "params.json")
    p = golden.load(path)
    data = os.path.join(ROOT, "data")
    pool = [hwc(load_cifar4(data, True)[0]), hwc(load_cinic4(data)[0]), load_stl4("train")[0]]
    out = dict(dataset="Open Images V7 validation+test, 250 photos per class, rules in train/fetch_openimages.py",
               params_sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(), views={})
    near = np.full(len(y), -1.0)
    for x in (f["whole"], f["subject"]):
        for v in (feat(x), feat(x[:, :, ::-1])):
            for xp in pool:
                for m in (0, 2, 4):
                    near = np.maximum(near, (v @ feat(xp[:, m:32 - m, m:32 - m]).T).max(1)[0].numpy())
    out["photos"], out["similar_to_training_over_0.90"] = len(y), int((near > .9).sum())
    print("photos", len(y), "similar to a training image (>0.90):", out["similar_to_training_over_0.90"], flush=True)
    for view in ("whole", "subject"):
        x = f[view]
        z = golden.logits_batch(p, x)
        s = [np.sort(v, 1) for v in z]
        m = [v[:, 3] - v[:, 2] for v in s]
        careful = (z[-1] + golden.logits_flip_final(p, x)).argmax(1)
        fast = np.where(m[0] >= FAST[0], z[0].argmax(1), np.where(m[1] >= FAST[1], z[1].argmax(1), z[2].argmax(1)))
        conf = np.zeros((4, 4), int)
        np.add.at(conf, (y, careful), 1)
        r = {}
        for name, pred in (("careful", careful), ("fast", fast)):
            k = int((pred == y).sum())
            r[name] = dict(correct=k, pct=round(100 * k / len(y), 1), interval_95=interval(k, len(y)))
        c, q = careful == y, fast == y
        r["careful_only_right"], r["fast_only_right"] = int((c & ~q).sum()), int((q & ~c).sum())
        r["per_class_careful"] = {n: round(100 * conf[i, i] / conf[i].sum(), 1) for i, n in enumerate(CLASSES)}
        r["confusion_careful_rows_true"] = conf.tolist()
        out["views"][view] = r
        print(view, json.dumps(r), flush=True)
    rows = [np.hstack(f[v][np.flatnonzero(y == c)[:20]]) for c in range(4) for v in ("whole", "subject")]
    im = cv2.resize(np.vstack(rows), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(ROOT, "build", "fresh_photos.png"), im[:, :, ::-1])
    with open(os.path.join(ROOT, "build", "fresh_photos.json"), "w") as g:
        json.dump(out, g, indent=1)


if __name__ == "__main__":
    main()
