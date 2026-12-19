"""Fetch a fresh photo test set from Open Images V7 (validation + test), never used anywhere else in this project.

The rules below were fixed on 2026-12-18, before any result was seen. The set is for reporting only: do not choose
weights, thresholds or preprocessing with it.
  * A photo qualifies if its boxes name exactly one of cat, dog, deer, horse.
  * Its subject is the largest box that is not a group, a drawing or an inside view, with both sides >= 25 % of the photo.
  * 250 photos per class, drawn with seed 2027.
  * "whole": centre square of the photo, the host's normal preprocessing.
  * "subject": square of 1.1 x the longer box side around the subject, shifted and shrunk to stay inside the photo.

usage: python train/fetch_openimages.py     (writes data/openimages/fresh.npz and fresh_ids.csv)
"""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import sys
import urllib.request

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "host"))
from zero7_cnn import preprocess  # noqa: E402

D = ROOT / "data" / "openimages"
LABELS = {"/m/01yrx": 0, "/m/0bt9lr": 1, "/m/09kx5": 2, "/m/03k3r": 3}   # cat dog deer horse
PER_CLASS = 250


def candidates():
    seen, best = {}, {}
    for split in ("validation", "test"):
        with open(D / f"{split}-bbox.csv") as f:
            for r in csv.DictReader(f):
                c = LABELS.get(r["LabelName"])
                if c is None:
                    continue
                key = (split, r["ImageID"])
                seen.setdefault(key, set()).add(c)
                box = [float(r[k]) for k in ("XMin", "XMax", "YMin", "YMax")]
                w, h = box[1] - box[0], box[3] - box[2]
                if "1" in (r["IsGroupOf"], r["IsDepiction"], r["IsInside"]) or min(w, h) < 0.25:
                    continue
                if key not in best or w * h > best[key][0]:
                    best[key] = (w * h, c, box)
    return {k: v for k, v in sorted(best.items()) if len(seen[k]) == 1}


def fetch(key):
    split, i = key
    path = D / "img" / f"{i}.jpg"
    if not path.exists():
        url = f"https://open-images-dataset.s3.amazonaws.com/{split}/{i}.jpg"
        for attempt in range(3):
            try:
                path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
                break
            except OSError:
                if attempt == 2:
                    return None
    return cv2.imread(str(path))


def subject(im, box):
    h, w = im.shape[:2]
    x0, x1, y0, y1 = box[0] * w, box[1] * w, box[2] * h, box[3] * h
    s = int(min(1.1 * max(x1 - x0, y1 - y0), h, w))
    left = int(np.clip((x0 + x1 - s) / 2, 0, w - s))
    top = int(np.clip((y0 + y1 - s) / 2, 0, h - s))
    return im[top:top + s, left:left + s]


def main():
    (D / "img").mkdir(parents=True, exist_ok=True)
    cand = candidates()
    rng = np.random.default_rng(2027)
    whole, subj, y, ids = [], [], [], []
    for c in range(4):
        keys = [k for k, v in cand.items() if v[1] == c]
        pick = [keys[i] for i in rng.permutation(len(keys))[:PER_CLASS]]
        with ThreadPoolExecutor(12) as pool:
            ims = list(pool.map(fetch, pick))
        for k, im in zip(pick, ims):
            if im is None:
                print("missing", k)
                continue
            whole.append(preprocess(im)); subj.append(preprocess(subject(im, cand[k][2])))
            y.append(c); ids.append((*k, c))
        print(f"class {c}: {len(keys)} candidates, {len(pick)} picked", flush=True)
    np.savez(D / "fresh.npz", whole=np.stack(whole), subject=np.stack(subj), y=np.array(y))
    with open(D / "fresh_ids.csv", "w", newline="") as f:
        csv.writer(f).writerows([("split", "image_id", "class"), *ids])
    print(len(y), "photos saved")


if __name__ == "__main__":
    main()
