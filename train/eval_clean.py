"""Deployed-cascade accuracy (exits + mirrored retry, integer golden model) with and without the benchmark images that
have a near-duplicate in the training pool (train/audit_overlap.py, similarity > --sim).

usage: python train/eval_clean.py build/params.json [more.json ...]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import golden  # noqa: E402
from calib_retry import retry_cycles  # noqa: E402
from eval_robust import load_stl4, load_cifar4, ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params", nargs="+")
    ap.add_argument("--sim", type=float, default=0.90)
    args = ap.parse_args()
    sets = {"cifar_test": load_cifar4(), "stl_test": load_stl4("test")}
    keep = {}
    for s, (x, _) in sets.items():
        sims = [np.load(os.path.join(ROOT, "build", "audit", f"{s}_{q}.npz"))["sim"]
                for q in ("cifar_train", "cinic", "stl_train")]
        keep[s] = np.max(sims, 0) <= args.sim
    for path in args.params:
        raw = json.load(open(path))
        p = golden.load_dict(raw)
        ec = list(p["exit_cycles"])
        cyc = np.array(ec + [ec[-1] + retry_cycles(p)], float)
        for s, (x, y) in sets.items():
            zs, zf = golden.logits_batch(p, x), golden.logits_flip_final(p, x)
            pred, ex = golden.cascade_retry(zs, zf, raw["thr"], raw.get("retry_thr"))
            full = zs[-1].argmax(1) == y
            both = (zs[-1] + zf).argmax(1) == y
            ok, k = pred == y, keep[s]
            print(f"{path} {s}: all n={len(y)} cascade {ok.mean():.4f} full {full.mean():.4f} full+mirror {both.mean():.4f}"
                  f" | clean n={k.sum()} cascade {ok[k].mean():.4f} full {full[k].mean():.4f} full+mirror {both[k].mean():.4f}"
                  f" | mean cycles {cyc[ex].mean():.0f}", flush=True)


if __name__ == "__main__":
    main()
