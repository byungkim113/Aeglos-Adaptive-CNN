"""Teacher for knowledge distillation: ImageNet-pretrained ResNet-18 fine-tuned on cat/dog/deer/horse.

usage: python train/teacher.py --epochs 3 --extra cinic,stl --out build/teacher
Writes build/teacher/teacher.pt and build/teacher/logits.npz with soft targets for every training source
(keys: cifar, cinic, stl -- each in the loader's native order), plus test accuracies (CIFAR-4, STL-10-4).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(__file__))
from train import load_cifar4, load_cinic4, load_stl4_train, augment  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def make_model(arch):
    tv = torchvision.models
    if arch == "resnet18":
        m = tv.resnet18(weights=tv.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Linear(512, 4)
    elif arch == "resnet50":
        m = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2); m.fc = nn.Linear(2048, 4)
    elif arch == "convnext_tiny":
        m = tv.convnext_tiny(weights=tv.ConvNeXt_Tiny_Weights.IMAGENET1K_V1); m.classifier[2] = nn.Linear(768, 4)
    elif arch == "efficientnet_b0":
        m = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.IMAGENET1K_V1); m.classifier[1] = nn.Linear(1280, 4)
    else:
        raise ValueError(arch)
    return m


def prep(x01, size):
    """float [0,1] [B,3,32,32] -> ImageNet-normalised, upsampled."""
    x = F.interpolate(x01, size=(size, size), mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


@torch.no_grad()
def logits_of(model, x_u8, size, bs=256):
    model.eval()
    out = []
    for k in range(0, len(x_u8), bs):
        out.append(model(prep(x_u8[k:k + bs].float() / 255.0, size)))
    return torch.cat(out)


def acc(model, x, y, size):
    return (logits_of(model, x, size).argmax(1) == y).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--arch", default="resnet18", help="resnet18 | resnet50 | convnext_tiny | efficientnet_b0")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--data", default="data")
    ap.add_argument("--extra", default="cinic,stl")
    ap.add_argument("--out", default="build/teacher")
    ap.add_argument("--val", type=int, default=2000, help="must match train.py --val")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)

    sources = {"cifar": load_cifar4(args.data, True)}
    for e in filter(None, args.extra.split(",")):
        sources[e] = load_cinic4(args.data) if e == "cinic" else load_stl4_train(args.data)
    xall = torch.cat([v[0] for v in sources.values()]); yall = torch.cat([v[1] for v in sources.values()])
    # hold out exactly the student's calibration split (train.py: randperm seed 1, first --val images) so the
    # exit thresholds are calibrated on images no part of the pipeline has trained on
    perm = torch.randperm(len(xall), generator=torch.Generator().manual_seed(1))
    xtr, ytr = xall[perm[args.val:]], yall[perm[args.val:]]
    xte, yte = load_cifar4(args.data, False)
    from eval_robust import load_stl4
    xs, ys = load_stl4("test")
    xs = torch.from_numpy(xs).permute(0, 3, 1, 2).contiguous(); ys = torch.from_numpy(ys).long()
    print(f"teacher train {len(xtr)} images from {list(sources)}")

    model = make_model(args.arch)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    steps = args.epochs * (len(xtr) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        t0 = time.time()
        for n, k in enumerate(range(0, len(xtr) - args.bs + 1, args.bs)):
            idx = perm[k:k + args.bs]
            loss = F.cross_entropy(model(prep(augment(xtr[idx]), args.size)), ytr[idx], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if n % 200 == 0:
                print(f"  ep {ep + 1} step {n}/{len(xtr) // args.bs} loss {loss.item():.3f} ({time.time() - t0:.0f}s)",
                      flush=True)
        print(f"[teacher] ep {ep + 1}: cifar {acc(model, xte, yte, args.size):.4f}  "
              f"stl {acc(model, xs, ys, args.size):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), os.path.join(args.out, "teacher.pt"))
    np.savez_compressed(os.path.join(args.out, "logits.npz"),
                        **{k: logits_of(model, v[0], args.size).numpy() for k, v in sources.items()})
    res = dict(cifar=acc(model, xte, yte, args.size), stl=acc(model, xs, ys, args.size))
    res["arch"] = args.arch; res["size"] = args.size
    json.dump(res, open(os.path.join(args.out, "teacher_stats.json"), "w"))
    print("teacher final:", res)


if __name__ == "__main__":
    main()
