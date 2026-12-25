"""Compare two 32x32 preprocessing choices on a labelled development folder.

Run python twin/robustness.py [--images DIR] > build/robustness.csv.
By default these are diagnostics on the 64 embedded photos in docs/replay.html.
"""
import argparse
import csv
import io
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageEnhance

from contest import CLASSES, ROOT, photos, prepare
from check_traffic import recorded
from governor_study import CYC, HZ
import golden

CONDITIONS = ("original", "dark", "motion", "jpeg", "shift", "wide", "wide_shift")


def perturb(im, condition):
    if condition == "original":
        return im
    if condition == "dark":
        return ImageEnhance.Brightness(im).enhance(0.55)
    if condition == "jpeg":
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=20)
        buf.seek(0)
        with Image.open(buf) as jpeg:
            return jpeg.convert("RGB")
    w, h = im.size
    if condition == "motion":
        # Horizontal box exposure spanning about 1/8 of the shorter dimension.
        radius = max(1, round(min(w, h) / 16))
        a = np.pad(np.asarray(im), ((0, 0), (radius + 1, radius), (0, 0)), mode="edge")
        total = np.cumsum(a, axis=1, dtype=np.int64)
        length = radius * 2 + 1
        return Image.fromarray(((total[:, length:] - total[:, :-length]) // length).astype(np.uint8))
    if condition == "shift":
        width, offset = w, round(w / 8)
    elif condition in ("wide", "wide_shift"):
        width = round(1.5 * w)
        offset = (width - w) // 2 if condition == "wide" else width - w
    else:
        raise ValueError(condition)
    canvas = Image.new("RGB", (width, h), (128, 128, 128))
    canvas.paste(im, (offset, 0))
    return canvas


def evaluate(samples):
    if not samples or any(label not in CLASSES for _, label, _ in samples):
        raise ValueError("Use labelled cat, dog, deer and horse subfolders for robustness testing")
    p = golden.load(ROOT / "build/params.json")
    y = np.array([CLASSES.index(label) for _, label, _ in samples])
    for condition in CONDITIONS:
        for fit in ("center", "pad"):
            x = np.stack([prepare(perturb(im, condition), fit) for _, _, im in samples])
            z = golden.logits_batch(p, x, bs=32)[-1]
            both = z + golden.logits_flip_final(p, x, bs=32)
            predicted = both.argmax(-1)
            ok = predicted == y
            if condition == "original" and fit == "center":
                baseline = ok
            cat_dog = (y < 2) & (predicted < 2) & ~ok
            yield dict(condition=condition, fit=fit, n=len(y), correct=int(ok.sum()),
                       cat_dog_errors=int(cat_dog.sum()), fixed=int((ok & ~baseline).sum()),
                       regressed=int((~ok & baseline).sum()))


def retry_study(single, both, y):
    """Compute-only counterfactual on original exit predictions, excluding link latency."""
    rows = []
    for mode, mask in (("never", np.zeros(len(y), bool)), ("cat_or_dog", single < 2),
                       ("always", np.ones(len(y), bool))):
        pred = np.where(mask, both, single)
        cat_dog = (y < 2) & (pred < 2) & (pred != y)
        rows.append(dict(mode=mode, n=len(y), correct=int((pred == y).sum()),
                         retries=int(mask.sum()), cat_dog_errors=int(cat_dog.sum()),
                         mean_compute_ms=round(float(np.where(mask, CYC[3], CYC[2]).mean() * 1000 / HZ), 6)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    inputs = ap.add_mutually_exclusive_group()
    inputs.add_argument("--images", type=Path)
    inputs.add_argument("--retry-study", action="store_true", help="use 3,116 original slider decisions instead")
    args = ap.parse_args()
    if args.retry_study:
        codes, _ = recorded()
        rows = retry_study(codes >> 4 & 3, codes >> 6 & 3, codes >> 8 & 3)
    else:
        rows = evaluate(list(photos(args.images)))
    writer = None
    for row in rows:
        if writer is None:
            writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
