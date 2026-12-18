"""Full-test-set equivalence: RTL (digital twin) vs golden integer model, plus accuracy/latency stats.

usage: python twin/verify_all.py [--n 4000] [--mhz 125] [--params build/params.json]
Thresholds come from rtl/gen/cnn_cfg.vh (i.e. what gen_rtl.py baked into the hardware).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "train"), os.path.join(ROOT, "twin")]
import golden  # noqa: E402
from twin import CORE_MHZ, Twin, default_thr  # noqa: E402
from train import load_cifar4  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--mhz", type=float, default=CORE_MHZ)
    ap.add_argument("--params", default=os.path.join(ROOT, "build", "params.json"))
    args = ap.parse_args()
    p = golden.load(args.params)
    nh = len(golden.exits(p))
    thr = default_thr()[:nh]                           # early-exit thresholds + retry threshold (final slot)
    rt = golden.retry_thr(thr, nh)
    x, y = load_cifar4(os.path.join(ROOT, "data"), False)
    x = x[: args.n].permute(0, 2, 3, 1).numpy()
    y = y[: args.n].numpy()
    zs_g = golden.logits_batch(p, x)                    # every head, golden
    zf_g = golden.logits_flip_final(p, x) if rt is not None else None
    tw = Twin()

    t0 = time.time()
    mism = 0
    zs_r = [[] for _ in range(nh)]
    for k in range(len(x)):
        r = tw.classify(x[k], None)                    # RTL, every head (no early exit, no retry)
        for h in range(nh):
            zs_r[h].append(r["z"][h])
            if r["z"][h] != [int(v) for v in zs_g[h][k]]:
                mism += 1
                print(f"MISMATCH img {k} head {h}: rtl {r['z'][h]} golden {list(zs_g[h][k])}")
        if k % 500 == 499:
            print(f"  {k + 1}/{len(x)} checked, mismatches {mism}  ({time.time() - t0:.0f}s)", flush=True)
    full_cycles = r["cycles"]

    t1 = time.time()
    ad = [tw.classify(x[k], thr) for k in range(len(x))]
    twin_rate = len(x) / (time.time() - t1)
    pred_exp, ex_exp = golden.cascade_retry(zs_g, zf_g, thr, rt)
    ex = np.array([r["exit"] for r in ad]) - 1
    cls = np.array([r["cls"] for r in ad])
    cyc = np.array([r["cycles"] for r in ad])
    dec_mism = int((ex != ex_exp).sum() + (cls != pred_exp).sum())
    stats = dict(n=len(x), logit_mismatches=mism, decision_mismatches=dec_mism, thr=thr,
                 acc_per_exit=[float((z.argmax(1) == y).mean()) for z in zs_g],
                 acc_adaptive=float((cls == y).mean()),
                 exit_frac=[float((ex == h).mean()) for h in range(nh + 1)],
                 cycles_per_exit=[int(cyc[ex == h].min()) if (ex == h).any() else None for h in range(nh + 1)],
                 cycles_full=int(full_cycles), cycles_mean=float(cyc.mean()), mhz=args.mhz,
                 latency_ms_mean=float(cyc.mean() / args.mhz / 1e3), fps_compute=float(args.mhz * 1e6 / cyc.mean()),
                 twin_sim_fps=twin_rate)
    print(json.dumps(stats, indent=1))
    json.dump(stats, open(args.params.replace(".json", "_verify.json"), "w"), indent=1)
    if mism or dec_mism:
        sys.exit("FAIL: RTL diverged from golden")
    print("PASS: RTL == golden on all images")


if __name__ == "__main__":
    main()
