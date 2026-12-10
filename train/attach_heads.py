"""Attach (or replace) early-exit heads on a frozen, already-exported integer trunk.

The trunk stays bit-identical; only the cheap int8 FC heads and the exit thresholds change. Heads are fit on the
exact integer features the hardware produces (golden.py), with optional distillation from the teacher logits, on the
same training split train.py uses (calibration split = first --val of randperm(seed 1), never trained on).

usage: python train/attach_heads.py --params build/v3b/params.json --exits 2:4,3:1,5:1 \
           --kd build/teacher2/logits.npz --out build/v3c/params.json
  layer:bins pairs; a head that already exists with the same layer and bins is kept unless --refit.
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import golden  # noqa: E402
from eval_robust import load_stl4  # noqa: E402
from train import load_cifar4, load_cinic4, load_stl4_train  # noqa: E402

PO = 16


def layer_geom(p):
    """per layer: (cumulative MAC cycles, output side, output channels)"""
    hw, tot, out = 32, 0, []
    for L in p["layers"]:
        co, ci = np.asarray(L["w"]).shape[:2]
        tot += hw * hw * (co // PO) * max(1, -(-ci // 8)) * 9
        if L.get("pool", False):
            hw //= 2
        out.append((tot, hw, co))
    return out


def head_cycles(side, c, nb):
    """head unit: one 8-channel word per cycle to sum, then 4 classes x C weights per bin"""
    return side * side * (c // 8) + nb * nb * 4 * c


def exit_cycles(p):
    g = layer_geom(p)
    ex, cyc, acc = golden.exits(p), [], 0
    for li, hd in zip(ex, p["heads"]):
        acc += head_cycles(g[li][1], g[li][2], hd.get("bins", 1))
        cyc.append(g[li][0] + acc)
    return cyc


def feats(p, imgs, want, bs=256):
    """{(layer,bins): int64 [N, F]} bin-sum features after the requested layers"""
    out = {k: [] for k in want}
    top = max(l for l, _ in want)
    for k in range(0, len(imgs), bs):
        x = np.asarray(imgs[k:k + bs], dtype=np.int64).transpose(0, 3, 1, 2)
        for i, L in enumerate(p["layers"]):
            x = golden.conv_layer_batch(x, L)
            for (l, b) in want:
                if l == i:
                    out[(l, b)].append(golden.pool_feat(x, b))
            if i >= top:
                break
    return {k: np.concatenate(v) for k, v in out.items()}


def fit_int_head(ftr, ytr, ttr, epochs, kd_alpha=0.5, T=4.0, wd=1e-4):
    """fit a linear head on standardized features, then fold the standardization into int8 weights + int bias"""
    x = torch.from_numpy(ftr.astype(np.float32)); y = torch.from_numpy(ytr).long()
    mu, sd = x.mean(0), x.std(0) + 1e-3
    lin = torch.nn.Linear(x.shape[1], 4)
    opt = torch.optim.Adam(lin.parameters(), lr=3e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tt = None if ttr is None else torch.from_numpy(ttr).float()
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for k in range(0, len(x), 512):
            i = perm[k:k + 512]
            z = lin((x[i] - mu) / sd)
            loss = F.cross_entropy(z, y[i])
            if tt is not None:
                kl = F.kl_div(F.log_softmax(z / T, 1), F.softmax(tt[i] / T, 1), reduction="batchmean") * T * T
                loss = (1 - kd_alpha) * loss + kd_alpha * kl
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    W = (lin.weight.detach() / sd).double()                       # logit = W g + b'
    b = lin.bias.detach().double() - W @ mu.double()
    s = 127.0 / float(W.abs().max())
    wq = torch.round(W * s).clamp(-127, 127).to(torch.int64)
    bq = torch.round(b * s).to(torch.int64)
    return dict(w=wq.tolist(), b=bq.tolist(), lsb=1.0 / s)


def search(zs, y, cyc, tol=0.005, steps=21):
    margins = [np.sort(z, 1)[:, -1] - np.sort(z, 1)[:, -2] for z in zs[:-1]]
    qs = np.linspace(0, 1, steps)
    cand = [sorted({int(m.max()) + 1 if q == 0 else int(np.quantile(m, 1 - q)) for q in qs}) for m in margins]
    acc_full = float((zs[-1].argmax(1) == y).mean())
    best = None

    def rec(h, thr):
        nonlocal best
        if h == len(cand):
            pred, ex = golden.cascade(zs, thr)
            acc = float((pred == y).mean())
            c = float(np.mean(np.asarray(cyc)[ex]))
            if acc >= acc_full - tol and (best is None or c < best["cycles"]):
                best = dict(thr=list(thr), acc=acc, cycles=c, frac=[float((ex == e).mean()) for e in range(len(zs))])
            return
        for t in cand[h]:
            rec(h + 1, thr + [t])
    rec(0, [])
    return best, acc_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="build/params.json")
    ap.add_argument("--exits", default="2:4,3:1,5:1")
    ap.add_argument("--refit", default="", help="comma list of layer indices whose existing head is refit anyway")
    ap.add_argument("--kd", default="")
    ap.add_argument("--extra", default="cinic,stl")
    ap.add_argument("--val", type=int, default=2000)
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    p0 = json.load(open(args.params))
    pg0 = golden.load_dict(p0)
    spec = [tuple(int(v) for v in s.split(":")) for s in args.exits.split(",")]
    assert spec[-1][0] == len(p0["layers"]) - 1, "last exit must be the final layer"
    refit = {int(v) for v in args.refit.split(",") if v}

    parts, names = [load_cifar4(args.data, True)], ["cifar"]
    for e in filter(None, args.extra.split(",")):
        parts.append(load_cinic4(args.data) if e == "cinic" else load_stl4_train(args.data)); names.append(e)
    x = torch.cat([a[0] for a in parts]); y = torch.cat([a[1] for a in parts])
    t = None
    if args.kd:
        tz = np.load(args.kd)
        t = np.concatenate([tz[n] for n in names])
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(1)).numpy()
    x = x.permute(0, 2, 3, 1).numpy(); y = y.numpy()
    iv, it = perm[:args.val], perm[args.val:]

    old = {(l, hd.get("bins", 1)): hd for l, hd in zip(golden.exits(p0), p0["heads"])}
    todo = [(l, b) for (l, b) in spec if (l, b) not in old or l in refit]
    heads = {}
    if todo:
        print("extracting integer features for", todo, flush=True)
        Ftr = feats(pg0, x[it], todo)
        for k in todo:
            print(f"fitting head layer {k[0]} bins {k[1]} ({Ftr[k].shape[1]} features)", flush=True)
            hd = fit_int_head(Ftr[k], y[it], None if t is None else t[it], args.epochs)
            geom = layer_geom(p0)[k[0]]
            hd.update(layer=k[0], hw=(geom[1] // k[1]) ** 2, bins=k[1])
            heads[k] = hd
        del Ftr
    p = copy.deepcopy(p0)
    p["exits"] = [l for l, _ in spec]
    p["heads"] = [heads.get(k) or copy.deepcopy(old[k]) for k in spec]
    for hd, (l, b) in zip(p["heads"], spec):
        hd.setdefault("bins", b)
    p["exit_cycles"] = exit_cycles(p)
    pg = golden.load_dict(p)

    zv = golden.logits_batch(pg, x[iv])
    best, accf = search(zv, y[iv], p["exit_cycles"], args.tol)
    p["thr"] = best["thr"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(p, open(args.out, "w"))
    print(f"exported {args.out}; exits {p['exits']} bins {[b for _, b in spec]} exit_cycles {p['exit_cycles']}")
    print(f"thresholds {best['thr']} (val acc {best['acc']:.4f} vs full {accf:.4f}, mean cycles {best['cycles']:.0f}, "
          f"frac {[round(v, 3) for v in best['frac']]})")
    from eval_robust import load_cifar4 as ev_cifar4
    for nm, (xe, ye) in [("cifar", ev_cifar4()), ("stl", load_stl4("test"))]:
        zs = golden.logits_batch(pg, xe)
        pred, ex = golden.cascade(zs, best["thr"])
        print(f"[golden int] {nm}: per-exit {[round(float((z.argmax(1) == ye).mean()), 4) for z in zs]}  adaptive "
              f"{(pred == ye).mean():.4f}  frac {[round(float((ex == e).mean()), 3) for e in range(len(zs))]}  "
              f"mean cycles {np.mean(np.asarray(p['exit_cycles'])[ex]):.0f} (full {p['exit_cycles'][-1]})", flush=True)


if __name__ == "__main__":
    main()
