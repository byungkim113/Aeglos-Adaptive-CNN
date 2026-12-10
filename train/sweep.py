"""Accuracy vs mean compute trade-off over exit thresholds (golden model == RTL), for the report chart.

Writes <params>_sweep.json: Pareto points per dataset {thr, acc, cycles, frac} plus the fixed-depth baselines.
usage: python train/sweep.py --params build/params.json
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import golden  # noqa: E402
from eval_robust import load_cifar4, load_stl4  # noqa: E402


def pareto(pts):
    pts = sorted(pts, key=lambda d: (d["cycles"], -d["acc"]))
    out, best = [], -1.0
    for d in pts:
        if d["acc"] > best:
            out.append(d); best = d["acc"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="build/params.json")
    ap.add_argument("--steps", type=int, default=26)
    args = ap.parse_args()
    p = golden.load(args.params)
    cyc = np.asarray(p["exit_cycles"])
    res = {"exit_cycles": cyc.tolist(), "thr_deployed": p["thr"]}
    for nm, (x, y) in [("cifar", load_cifar4()), ("stl", load_stl4("test"))]:
        zs = golden.logits_batch(p, x)
        ms = [np.sort(z, 1)[:, -1] - np.sort(z, 1)[:, -2] for z in zs[:-1]]
        cand = [sorted({int(m.max()) + 1} | {int(np.quantile(m, q)) for q in np.linspace(0, 1, args.steps)}) for m in ms]
        pts = []
        for thr in itertools.product(*cand):
            pred, ex = golden.cascade(zs, list(thr))
            pts.append(dict(thr=list(thr), acc=float((pred == y).mean()), cycles=float(cyc[ex].mean()),
                            frac=[float((ex == e).mean()) for e in range(len(zs))]))
        fixed = [dict(exit=e, acc=float((z.argmax(1) == y).mean()), cycles=float(cyc[e])) for e, z in enumerate(zs)]
        pred, ex = golden.cascade(zs, p["thr"])
        dep = dict(thr=p["thr"], acc=float((pred == y).mean()), cycles=float(cyc[ex].mean()))
        res[nm] = dict(pareto=pareto(pts), fixed=fixed, deployed=dep, n=len(y))
        print(f"{nm}: deployed acc {dep['acc']:.4f} @ {dep['cycles']:.0f} cycles; full {fixed[-1]['acc']:.4f} @ "
              f"{fixed[-1]['cycles']:.0f}; {len(res[nm]['pareto'])} Pareto points")
        for d in res[nm]["pareto"][::max(1, len(res[nm]["pareto"]) // 12)]:
            print(f"   acc {d['acc']:.4f}  cycles {d['cycles']:.0f}  frac {[round(f, 2) for f in d['frac']]}")
    json.dump(res, open(args.params.replace(".json", "_sweep.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
