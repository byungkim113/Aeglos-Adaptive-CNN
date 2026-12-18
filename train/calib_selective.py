"""Set the retry threshold for a single full pass plus a 25% mirror budget.

Use the same withheld 2,000 training-pool images as attach_heads.py. No test
images, class labels or calibration labels are needed to set this threshold.
"""
import json
from pathlib import Path

import numpy as np
import torch

import golden
from train import load_cifar4, load_cinic4, load_stl4_train

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = str(ROOT / "data")
    parts = [load_cifar4(data, True)[0], load_cinic4(data)[0], load_stl4_train(data)[0]]
    images = torch.cat(parts)
    idx = torch.randperm(len(images), generator=torch.Generator().manual_seed(1))[:2000]
    x = images[idx].permute(0, 2, 3, 1).numpy()
    model = golden.load(ROOT / "build/params.json")
    z = np.sort(golden.logits_batch(model, x)[-1], axis=1)
    margins = z[:, -1] - z[:, -2]
    # Retry when margin < threshold. Ties on the boundary stay single-pass.
    threshold = int(np.sort(margins)[len(idx) // 4])
    print(json.dumps(dict(n=len(idx), retries=int((margins < threshold).sum()),
                          retry_thr=threshold, seed=1)))


if __name__ == "__main__":
    main()
