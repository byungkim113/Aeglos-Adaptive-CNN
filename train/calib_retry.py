"""Pick the mirrored-retry threshold on the held-out calibration split and store it as params["retry_thr"].

An image whose final-head margin is below retry_thr is run again, mirrored left-right, and the two final logit vectors
are added (golden.infer / cnn_core.v). The threshold maximises calibration accuracy subject to a mean-compute budget,
by default the SPI transfer time of one image at 25 MHz with the 125 MHz core (122,920 cycles; the same cycle
budget as 20 MHz SPI with a 100 MHz core), so the system stays link-bound.

usage: python train/calib_retry.py --params build/params.json [--budget-ms 1.17]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import golden  # noqa: E402
from attach_heads import head_cycles, layer_geom  # noqa: E402
from eval_robust import load_cifar4 as ev_cifar4, load_stl4  # noqa: E402
from train import load_cifar4, load_cinic4, load_stl4_train  # noqa: E402


def retry_cycles(p):
    """extra cycles of a retry: every layer again plus the final head (early heads are skipped)"""
    g = layer_geom(p)
    return g[-1][0] + head_cycles(g[-1][1], g[-1][2], p["heads"][-1].get("bins", 1))


def evaluate(zs, zf, y, thr, rt, cyc):
    pred, ex = golden.cascade_retry(zs, zf, thr, rt)
    return float((pred == y).mean()), float(cyc[ex].mean()), float((ex == len(zs)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="build/params.json")
    ap.add_argument("--budget-ms", type=float, default=3073 * 8 / 25e6 * 1e3, help="mean compute budget at --mhz")
    ap.add_argument("--mhz", type=float, default=125.0)
    ap.add_argument("--extra", default="cinic,stl")
    ap.add_argument("--val", type=int, default=2000)
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    raw = json.load(open(args.params))
    p = golden.load_dict(raw)
    parts = [load_cifar4(args.data, True)] + [load_cinic4(args.data) if e == "cinic" else load_stl4_train(args.data)
                                              for e in filter(None, args.extra.split(","))]
    x = torch.cat([a[0] for a in parts]); y = torch.cat([a[1] for a in parts]).numpy()
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(1)).numpy()[:args.val]
    xv = x[perm].permute(0, 2, 3, 1).numpy(); yv = y[perm]

    ec = list(p["exit_cycles"])
    cyc = np.array(ec + [ec[-1] + retry_cycles(p)], dtype=float)
    budget = args.budget_ms * args.mhz * 1e3
    zs, zf = golden.logits_batch(p, xv), golden.logits_flip_final(p, xv)
    m = np.sort(zs[-1], 1); m = m[:, -1] - m[:, -2]
    cands = sorted({int(np.quantile(m, q)) + 1 for q in np.linspace(0.0, 1.0, 101)})
    base = evaluate(zs, zf, yv, p["thr"], None, cyc)
    best = None
    for rt in cands:
        acc, c, fr = evaluate(zs, zf, yv, p["thr"], rt, cyc)
        if c <= budget and (best is None or acc > best[1] + 1e-9 or (abs(acc - best[1]) < 1e-9 and c < best[2])):
            best = (rt, acc, c, fr)
    rt = best[0]
    print(f"calibration ({args.val} images): no retry acc {base[0]:.4f} @ {base[1]:.0f} cycles; "
          f"retry_thr {rt}: acc {best[1]:.4f} @ {best[2]:.0f} cycles, {best[3]:.3f} retried (budget {budget:.0f})")
    raw["retry_thr"] = rt
    json.dump(raw, open(args.params, "w"))
    for nm, (xe, ye) in [("cifar", ev_cifar4()), ("stl", load_stl4("test"))]:
        zs, zf = golden.logits_batch(p, xe), golden.logits_flip_final(p, xe)
        a0 = evaluate(zs, zf, ye, p["thr"], None, cyc); a1 = evaluate(zs, zf, ye, p["thr"], rt, cyc)
        print(f"[golden int] {nm}: no retry {a0[0]:.4f} @ {a0[1]:.0f}  |  retry {a1[0]:.4f} @ {a1[1]:.0f} cycles, "
              f"{a1[2]:.3f} retried")


if __name__ == "__main__":
    main()
