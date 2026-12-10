"""Frozen-trunk probe: how good can an early exit get at each layer, with GAP vs spatial-bin pooling?

Uses the bit-exact integer trunk (golden.py) so features are exactly what the hardware sees.
usage: python train/head_probe.py --params build/params.json --ntrain 30000
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import golden  # noqa: E402
from eval_robust import load_stl4, load_cifar4  # noqa: E402

PO = 16


def layer_cum_cycles(p):
    hw, cum, tot = 32, [], 0
    for L in p["layers"]:
        co, ci = np.asarray(L["w"]).shape[:2]
        tot += hw * hw * (co // PO) * max(1, -(-ci // 8)) * 9
        cum.append(tot)
        if L.get("pool", False):
            hw //= 2
    return cum


def features(p, imgs, layers, bins, bs=256):
    """binned sums of uint8 activations after each requested layer -> {(layer, b): [N, b*b*C] float32}"""
    out = {(l, b): [] for l in layers for b in bins}
    for k in range(0, len(imgs), bs):
        x = np.asarray(imgs[k:k + bs], dtype=np.int64).transpose(0, 3, 1, 2)
        for i, L in enumerate(p["layers"]):
            x = golden.conv_layer_batch(x, L)
            if i in layers:
                n, c, h, w = x.shape
                for b in bins:
                    g = x.reshape(n, c, b, h // b, b, w // b).sum(axis=(3, 5))       # [n, c, b, b]
                    out[(i, b)].append(g.reshape(n, -1).astype(np.float32) / (h * w / (b * b)) / 255.0)
            if i >= max(layers):
                break
    return {k: np.concatenate(v) for k, v in out.items()}


def fit(xtr, ytr, epochs=60, wd=1e-4):
    xtr = torch.from_numpy(xtr); ytr = torch.from_numpy(ytr).long()
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    lin = torch.nn.Linear(xtr.shape[1], 4)
    opt = torch.optim.Adam(lin.parameters(), lr=3e-3, weight_decay=wd)
    for ep in range(epochs):
        perm = torch.randperm(len(xtr))
        for k in range(0, len(xtr), 512):
            idx = perm[k:k + 512]
            loss = F.cross_entropy(lin((xtr[idx] - mu) / sd), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return lambda x: lin((torch.from_numpy(x) - mu) / sd).detach().numpy()


def cascade_eval(z_early, z_final, y, thr):
    s = np.sort(z_early, 1)
    take = (s[:, -1] - s[:, -2]) >= thr
    pred = np.where(take, z_early.argmax(1), z_final.argmax(1))
    return (pred == y).mean(), take.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="build/params.json")
    ap.add_argument("--ntrain", type=int, default=30000)
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    p = golden.load(args.params)
    from train import load_cifar4 as tr_cifar4, load_cinic4, load_stl4_train
    xs = [tr_cifar4(args.data, True), load_cinic4(args.data), load_stl4_train(args.data)]
    x = torch.cat([a[0] for a in xs]).permute(0, 2, 3, 1).numpy(); y = torch.cat([a[1] for a in xs]).numpy()
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(x))[: args.ntrain + 3000]
    xtr, ytr, xva, yva = x[idx[3000:]], y[idx[3000:]], x[idx[:3000]], y[idx[:3000]]
    xc, yc = load_cifar4(); xs_, ys_ = load_stl4("test")
    layers, bins = [1, 2, 3], [1, 2, 4]
    cum = layer_cum_cycles(p)
    full = cum[-1]
    print("cumulative cycles per layer:", cum)
    F_tr = features(p, xtr, layers, bins); F_va = features(p, xva, layers, bins)
    F_c = features(p, xc, layers, bins); F_s = features(p, xs_, layers, bins)
    zf = {n: golden.logits_batch(p, d)[-1] for n, d in [("va", xva), ("c", xc), ("s", xs_)]}
    res = []
    for (l, b) in F_tr:
        f = fit(F_tr[(l, b)], ytr)
        zva, zc, zs = f(F_va[(l, b)]), f(F_c[(l, b)]), f(F_s[(l, b)])
        full_va = (zf["va"].argmax(1) == yva).mean()
        best = None
        for q in np.linspace(0, 1, 101):
            s = np.sort(zva, 1); m = s[:, -1] - s[:, -2]
            thr = np.quantile(m, q)
            acc, frac = cascade_eval(zva, zf["va"], yva, thr)
            if acc >= full_va - 0.005:
                cyc = frac * cum[l] + (1 - frac) * full
                if best is None or cyc < best[0]:
                    best = (cyc, thr)
        cyc_va, thr = best
        acc_c, fr_c = cascade_eval(zc, zf["c"], yc, thr)
        acc_s, fr_s = cascade_eval(zs, zf["s"], ys_, thr)
        r = dict(layer=l, bins=b, feat=F_tr[(l, b)].shape[1], exit_acc_cifar=float((zc.argmax(1) == yc).mean()),
                 exit_acc_stl=float((zs.argmax(1) == ys_).mean()), cascade_cifar=float(acc_c), early_cifar=float(fr_c),
                 cascade_stl=float(acc_s), early_stl=float(fr_s),
                 saving_cifar=float(1 - (fr_c * cum[l] + (1 - fr_c) * full) / full))
        res.append(r)
        print(json.dumps(r), flush=True)
    print("full-net cifar %.4f stl %.4f" % ((zf["c"].argmax(1) == yc).mean(), (zf["s"].argmax(1) == ys_).mean()))
    json.dump(res, open(args.params.replace(".json", "_probe.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
