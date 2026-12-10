"""Train float -> fold BN -> QAT -> export integer params -> evaluate bit-exact golden model + pick exit thresholds.

usage: python train/train.py --epochs 60 --qat-epochs 15 --extra cinic,stl --out build/params.json
  --extra: cinic = ImageNet-derived CINIC-10 images (train+valid splits only; CIFAR-derived files skipped),
           stl   = STL-10 train split downsampled to 32x32. STL-10 *test* is never trained on (robustness benchmark).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(__file__))
from qcnn import Net, export_int, CLASS_NAMES, EXITS, EXIT_LOSS_W, layer_cycles  # noqa: E402
import golden  # noqa: E402

CIFAR_MAP = {3: 0, 5: 1, 4: 2, 7: 3}          # CIFAR-10 label -> contest label (cat, dog, deer, horse)


def load_cifar4(root, train):
    ds = torchvision.datasets.CIFAR10(root=root, train=train, download=True)
    x = np.asarray(ds.data)                       # [N,32,32,3] uint8
    y = np.asarray(ds.targets)
    keep = np.isin(y, list(CIFAR_MAP))
    x, y = x[keep], np.vectorize(CIFAR_MAP.get)(y[keep])
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(y).long()


def load_cinic4(root):
    cache = os.path.join(root, "cinic", "cinic4_imagenet.npz")
    if not os.path.exists(cache):
        import cv2
        xs, ys = [], []
        for split in ("train", "valid"):
            for c, name in enumerate(CLASS_NAMES):
                for f in glob.glob(os.path.join(root, "cinic", split, name, "*.png")):
                    if os.path.basename(f).startswith("cifar10"):
                        continue
                    im = cv2.imread(f, cv2.IMREAD_COLOR)
                    if im is None or im.shape[:2] != (32, 32):
                        continue
                    xs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ys.append(c)
        np.savez_compressed(cache, x=np.stack(xs), y=np.array(ys))
    d = np.load(cache)
    return torch.from_numpy(d["x"]).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(d["y"]).long()


def load_stl4_train(root):
    from eval_robust import load_stl4
    x, y = load_stl4("train")
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(y).long()


def augment(xb):
    """xb uint8 [B,3,32,32] -> float [0,1], with crop/flip/colour/blur/noise for camera robustness."""
    B = xb.shape[0]
    x = xb.float() / 255.0
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (B,))
    j = torch.randint(0, 9, (B,))
    idx_y = (i.view(B, 1) + torch.arange(32)).view(B, 1, 32, 1).expand(B, 3, 32, 40)
    x = torch.gather(x, 2, idx_y)
    idx_x = (j.view(B, 1) + torch.arange(32)).view(B, 1, 1, 32).expand(B, 3, 32, 32)
    x = torch.gather(x, 3, idx_x)
    flip = torch.rand(B) < 0.5
    x[flip] = x[flip].flip(3)
    b = 1 + (torch.rand(B, 1, 1, 1) - 0.5) * 0.5
    c = 1 + (torch.rand(B, 1, 1, 1) - 0.5) * 0.5
    s = 1 + (torch.rand(B, 1, 1, 1) - 0.5) * 0.6
    gray = x.mean(1, keepdim=True)
    x = gray + (x - gray) * s
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * c + m
    x = x * b
    blur = torch.rand(B) < 0.2
    if blur.any():
        k = torch.tensor([1.0, 2.0, 1.0])
        k = (k[:, None] * k[None, :]) / 16
        x[blur] = F.conv2d(F.pad(x[blur], (1, 1, 1, 1), mode="replicate"), k.expand(3, 1, 3, 3), groups=3)
    x = x + torch.randn_like(x) * 0.01 * torch.rand(B, 1, 1, 1)
    return x.clamp(0, 1)


def evaluate(model, x, y, bs=1000):
    model.eval()
    corr = [0] * len(EXITS)
    with torch.no_grad():
        for k in range(0, len(x), bs):
            outs = model(x[k:k + bs].float() / 255.0)
            for h, o in enumerate(outs):
                corr[h] += (o.argmax(1) == y[k:k + bs]).sum().item()
    return [c / len(x) for c in corr]


def run_epochs(model, xtr, ytr, evalsets, epochs, lr, bs, tag, tlog=None, kd_alpha=0.5, kd_T=4.0):
    params = [p for n, p in model.named_parameters() if "alpha" not in n]
    alphas = [p for n, p in model.named_parameters() if "alpha" in n]
    opt = torch.optim.SGD([{"params": params, "weight_decay": 5e-4},
                           {"params": alphas, "weight_decay": 1e-4}], lr=lr, momentum=0.9, nesterov=True)
    steps = epochs * (len(xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        t0, tl = time.time(), 0.0
        for k in range(0, len(xtr) - bs + 1, bs):
            idx = perm[k:k + bs]
            xb, yb = augment(xtr[idx]), ytr[idx]
            outs = model(xb)
            if tlog is None:
                loss = sum(w * F.cross_entropy(o, yb, label_smoothing=0.1) for w, o in zip(EXIT_LOSS_W, outs))
            else:   # knowledge distillation from precomputed teacher logits
                pt = F.softmax(tlog[idx] / kd_T, 1)
                loss = sum(w * ((1 - kd_alpha) * F.cross_entropy(o, yb, label_smoothing=0.1)
                                + kd_alpha * kd_T ** 2 * F.kl_div(F.log_softmax(o / kd_T, 1), pt, reduction="batchmean"))
                           for w, o in zip(EXIT_LOSS_W, outs))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
        msg = "  ".join(f"{name} " + "/".join(f"{a:.3f}" for a in evaluate(model, xe, ye))
                        for name, (xe, ye) in evalsets.items())
        print(f"[{tag}] ep {ep + 1}/{epochs} loss {tl / (len(xtr) // bs):.3f}  acc per exit: {msg}  "
              f"({time.time() - t0:.0f}s)", flush=True)


@torch.no_grad()
def calibrate_alpha(model, xtr, pct=0.9995, n=4000):
    model.eval()
    feats = {}
    hooks = [act.register_forward_pre_hook(lambda m, inp, i=i: feats.__setitem__(i, inp[0].detach()))
             for i, act in enumerate(model.acts)]
    model.quant = False
    for a in model.acts:
        a.alpha.fill_(1e6)
    model(xtr[:n].float() / 255.0)
    for h in hooks:
        h.remove()
    for i, a in enumerate(model.acts):
        v = F.relu(feats[i]).flatten()
        v = v[v > 0]
        a.alpha.fill_(float(torch.quantile(v[torch.randperm(len(v))[:1_000_000]], pct)))
        print(f"  alpha[{i}] = {a.alpha.item():.3f}")


def search_thresholds(zs, y, tol=0.005):
    """Grid-search one margin threshold per early exit; minimise mean cycles s.t. acc >= full acc - tol.
    Returns (best, grid) where grid lists every point (for the trade-off chart)."""
    _, cum = layer_cycles()
    margins = [np.sort(z, 1)[:, -1] - np.sort(z, 1)[:, -2] for z in zs[:-1]]
    qs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]       # fraction of samples allowed to exit
    cand = [[int(m.max()) + 1 if q == 0 else int(np.quantile(m, 1 - q)) for q in qs] for m in margins]
    acc_full = float((zs[-1].argmax(1) == y).mean())
    grid = []

    def rec(h, thr):
        if h == len(cand):
            pred, ex = golden.cascade(zs, thr)
            grid.append(dict(thr=list(thr), acc=float((pred == y).mean()),
                             cycles=float(np.mean([cum[e] for e in ex])),
                             frac=[float((ex == e).mean()) for e in range(len(zs))]))
            return
        for t in cand[h]:
            rec(h + 1, thr + [t])
    rec(0, [])
    ok = [g for g in grid if g["acc"] >= acc_full - tol]
    best = min(ok, key=lambda g: g["cycles"])
    return best, grid, acc_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--qat-epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--data", default="data")
    ap.add_argument("--extra", default="", help="comma list: cinic,stl")
    ap.add_argument("--val", type=int, default=2000, help="held-out calibration images for exit thresholds")
    ap.add_argument("--kd", default="", help="teacher logits npz from train/teacher.py (enables distillation)")
    ap.add_argument("--out", default="build/params.json")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    xtr, ytr = load_cifar4(args.data, True)
    parts = [(xtr, ytr)]
    names = ["cifar"]
    for e in filter(None, args.extra.split(",")):
        xe, ye = load_cinic4(args.data) if e == "cinic" else load_stl4_train(args.data)
        print(f"extra {e}: {len(xe)} images")
        parts.append((xe, ye)); names.append(e)
    xtr = torch.cat([p[0] for p in parts]); ytr = torch.cat([p[1] for p in parts])
    tlog = None
    if args.kd:
        t = np.load(args.kd)
        tlog = torch.cat([torch.from_numpy(t[nm]).float() for nm in names])
        assert len(tlog) == len(xtr), "teacher logits must cover the same sources (same --extra)"
    perm = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(1))
    xval, yval = xtr[perm[:args.val]], ytr[perm[:args.val]]
    xtr, ytr = xtr[perm[args.val:]], ytr[perm[args.val:]]
    if tlog is not None:
        tlog = tlog[perm[args.val:]]
        print(f"distilling from {args.kd}")
    xte, yte = load_cifar4(args.data, False)
    evalsets = {"cifar": (xte, yte)}
    try:
        from eval_robust import load_stl4
        xs, ys = load_stl4("test")
        evalsets["stl"] = (torch.from_numpy(xs).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(ys).long())
    except Exception as ex:  # STL-10 not downloaded
        print("STL-10 test not available:", ex)
    print(f"train {len(xtr)}  val {len(xval)}  cifar test {len(xte)}  exits after layers {EXITS}")

    model = Net()
    run_epochs(model, xtr, ytr, evalsets, args.epochs, args.lr, args.bs, "float", tlog)
    torch.save(model.state_dict(), args.out.replace(".json", "_float.pt"))
    model.fold_bn()
    calibrate_alpha(model, xtr)
    model.quant = True
    run_epochs(model, xtr, ytr, evalsets, args.qat_epochs, args.lr * 0.05, args.bs, "qat", tlog)
    torch.save(model.state_dict(), args.out.replace(".json", "_qat.pt"))

    p = export_int(model)
    zs_val = golden.logits_batch(golden.load_dict(p), xval.permute(0, 2, 3, 1).numpy())
    best, grid, acc_full_val = search_thresholds(zs_val, yval.numpy())
    p["thr"] = best["thr"]
    with open(args.out, "w") as f:
        json.dump(p, f)
    print(f"exported {args.out}; thresholds {best['thr']} (val: acc {best['acc']:.4f} vs full {acc_full_val:.4f}, "
          f"mean cycles {best['cycles']:.0f}, exit fractions {[round(v, 2) for v in best['frac']]})")

    pg = golden.load(args.out)
    _, cum = layer_cycles()
    stats = dict(thr=best["thr"], exit_cycles=cum, val=best, grid=grid)
    for name, (xe, ye) in evalsets.items():
        zs = golden.logits_batch(pg, xe.permute(0, 2, 3, 1).numpy())
        pred, ex = golden.cascade(zs, best["thr"])
        yy = ye.numpy()
        r = dict(acc_per_exit=[float((z.argmax(1) == yy).mean()) for z in zs], acc_adaptive=float((pred == yy).mean()),
                 exit_frac=[float((ex == e).mean()) for e in range(len(zs))],
                 mean_cycles=float(np.mean([cum[e] for e in ex])))
        stats[name] = r
        print(f"[golden int] {name}: per-exit acc {[round(a, 4) for a in r['acc_per_exit']]}  adaptive "
              f"{r['acc_adaptive']:.4f}  exit fractions {[round(v, 2) for v in r['exit_frac']]}  "
              f"mean cycles {r['mean_cycles']:.0f} (full {cum[-1]})")
    with open(args.out.replace(".json", "_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
