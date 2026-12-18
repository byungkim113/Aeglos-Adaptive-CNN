"""Near-duplicate audit: are benchmark test images (STL-10 test, CIFAR-10 test) present in the training pool?

CINIC-10's ImageNet part and STL-10 are both drawn from ImageNet, so "never trained on" has to be checked, not assumed.
Images are compared as zero-mean unit-norm 16x16 colour thumbnails (cosine similarity = correlation), for the original
and mirrored test image and for several centre crops of the training image (the datasets crop differently).

usage: python train/audit_overlap.py      -> build/audit/{overlap.json, *.npz (similarity, match index), *.png}
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_robust import load_stl4, load_cifar4 as ev_cifar4, ROOT  # noqa: E402
from train import load_cifar4, load_cinic4  # noqa: E402

OUT = os.path.join(ROOT, "build", "audit")
BANDS = (.99, .98, .97, .95, .93, .9)


def feat(x, side=16):
    f = np.stack([cv2.resize(np.ascontiguousarray(i), (side, side), interpolation=cv2.INTER_AREA) for i in x])
    f = f.astype(np.float32).reshape(len(x), -1)
    f -= f.mean(1, keepdims=True)
    return torch.from_numpy(f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-6))


def hwc(t):
    return t.permute(0, 2, 3, 1).numpy()


def main():
    torch.set_num_threads(12)
    os.makedirs(OUT, exist_ok=True)
    data = os.path.join(ROOT, "data")
    pool = {"cifar_train": hwc(load_cifar4(data, True)[0]), "cinic": hwc(load_cinic4(data)[0]),
            "stl_train": load_stl4("train")[0]}
    tests = {"stl_test": load_stl4("test")[0], "cifar_test": ev_cifar4()[0]}
    print("loaded", {k: len(v) for k, v in {**pool, **tests}.items()}, flush=True)
    out = {}
    for tn, xt in tests.items():
        views = [feat(xt), feat(xt[:, :, ::-1])]
        for pn, xp in pool.items():
            best = torch.full((len(xt),), -1.0)
            arg = torch.zeros(len(xt), dtype=torch.long)
            for m in (0, 2, 4):
                fp = feat(xp[:, m:32 - m, m:32 - m])
                for v in views:
                    for k in range(0, len(xt), 500):
                        s, a = (v[k:k + 500] @ fp.T).max(1)
                        u = s > best[k:k + 500]
                        best[k:k + 500][u] = s[u]
                        arg[k:k + 500][u] = a[u]
            b, idx = best.numpy(), arg.numpy()
            out[f"{tn}|{pn}"] = dict(n_test=len(xt), n_train=len(xp), **{f">{t}": int((b > t).sum()) for t in BANDS})
            print(tn, pn, out[f"{tn}|{pn}"], flush=True)
            np.savez(os.path.join(OUT, f"{tn}_{pn}.npz"), sim=b, idx=idx)
            # contact sheet: one row per similarity band, test image above its best match
            order, rows = np.argsort(-b), []
            for lo, hi in ((.98, 2), (.95, .98), (.93, .95), (.9, .93)):
                sel = [i for i in order if lo < b[i] <= hi]
                sel = sel[:: max(1, len(sel) // 12)][:12]
                r = [np.vstack([xt[i], xp[idx[i]]]) for i in sel]
                rows.append(np.hstack(r + [np.zeros((64, 32, 3), np.uint8)] * (12 - len(r))))
            im = cv2.resize(np.vstack(rows), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(OUT, f"{tn}_{pn}.png"), im[:, :, ::-1])
    json.dump(out, open(os.path.join(OUT, "overlap.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
