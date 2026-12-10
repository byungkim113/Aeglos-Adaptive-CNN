"""Evaluate an exported int8 model (bit-exact golden arithmetic) on CIFAR-4 and on STL-10 photos of the same classes.

usage: python train/eval_robust.py [--params build/params.json]
STL-10 (96x96 ImageNet photos) is a stand-in for the organisers' unseen validation images.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import golden  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STL_MAP = {3: 0, 5: 1, 4: 2, 6: 3}      # STL-10: cat=3, deer=4, dog=5, horse=6  -> cat, dog, deer, horse


def load_stl4(split="test"):
    import torchvision
    ds = torchvision.datasets.STL10(root=os.path.join(ROOT, "data"), split=split, download=False)
    keep = np.isin(ds.labels, list(STL_MAP))
    x = ds.data[keep].transpose(0, 2, 3, 1)                          # [N,96,96,3] RGB
    x = np.stack([cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA) for im in x])
    y = np.vectorize(STL_MAP.get)(ds.labels[keep])
    return x.astype(np.uint8), y


def load_cifar4():
    sys.path.insert(0, os.path.dirname(__file__))
    from train import load_cifar4
    x, y = load_cifar4(os.path.join(ROOT, "data"), False)
    return x.permute(0, 2, 3, 1).numpy(), y.numpy()


def report(name, zs, y, thr):
    pred, ex = golden.cascade(zs, thr)
    conf = np.zeros((4, 4), int)
    for t, p_ in zip(y, pred):
        conf[t, p_] += 1
    r = dict(set=name, n=int(len(y)), acc_per_exit=[float((z.argmax(1) == y).mean()) for z in zs],
             acc_adaptive=float((pred == y).mean()), exit_frac=[float((ex == h).mean()) for h in range(len(zs))],
             confusion=conf.tolist())
    print(f"{name:8s} n={len(y)}  per-exit {[round(a, 4) for a in r['acc_per_exit']]}  adaptive {r['acc_adaptive']:.4f}"
          f"  exit fractions {[round(f, 2) for f in r['exit_frac']]}\n  confusion rows=true [cat dog deer horse]:\n{conf}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=os.path.join(ROOT, "build", "params.json"))
    ap.add_argument("--thr", type=int, nargs="*", default=None)
    args = ap.parse_args()
    p = golden.load(args.params)
    thr = args.thr if args.thr is not None else p.get("thr", [2**31 - 1] * 3)
    out = []
    for name, loader in (("cifar4", load_cifar4), ("stl4", load_stl4)):
        x, y = loader()
        out.append(report(name, golden.logits_batch(p, x), y, thr))
    json.dump(out, open(args.params.replace(".json", "_robust.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
