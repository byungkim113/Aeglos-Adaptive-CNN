"""Check the exported per-view decisions against the Pi implementation and frozen results.

After train/field.py score use --export to create build/revision/predictions.csv.
Without arguments, audit the archived CSV offline. No training data are required.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "train"))
import field
import zoom

MODELS = ("released", "candidate")
CLASSES = field.lab.CLASSES


def export(records):
    rows = [{k: r[k] for k in ("observation", "group", "label")} for r in records]
    for name in MODELS:
        with np.load(field.OUT / (name + ".npz")) as data:
            np.testing.assert_array_equal(data["y"], [CLASSES.index(r["label"]) for r in rows])
            for view, key in (("center", "z"), ("zoom", "zoom")):
                scores = data[key]
                for row, pred, gap in zip(rows, scores.argmax(1), field.margin(scores)):
                    row[f"{name}_{view}"] = CLASSES[pred]
                    row[f"{name}_{view}_margin"] = int(gap)
    path = field.OUT / "predictions.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def answer(row, key):
    return dict(cls=CLASSES.index(row[key]), margin=int(row[key + "_margin"]),
                exit=4, cycles=282620, magic=0xA5, overflow=0)


def verify(records, path):
    report = json.loads((HERE / "results.json").read_text())
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for key in ("observation", "label", "group"):
        if [r[key] for r in rows] != [r[key] for r in records]:
            raise ValueError(f"Mismatched {key}")
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    predictions = []
    for name in MODELS:
        a = [answer(r, name + "_center") for r in rows]
        b = [answer(r, name + "_zoom") for r in rows]
        choices = [zoom.resolve(left, right) for left, right in zip(a, b)]
        center = np.array([r["cls"] for r in a])
        retry = np.array([r["cls"] for r in choices])
        always = np.array([max((l, r), key=lambda v: v["margin"])["cls"] for l, r in zip(a, b)])
        for policy, pred in (("standard", center), ("selective_zoom", retry), ("always_compare", always)):
            if field.stats(y, pred) != report[name][policy]:
                raise ValueError(f"{name} {policy} result differs")
        if sum(r["retried"] for r in choices) != report[name]["retries"]:
            raise ValueError("Mismatched retry count")
        ms = np.mean([r["cycles"] for r in choices]) / 125000
        np.testing.assert_allclose(ms, report[name]["mean_zoom_core_ms"])
        print(name, "matched", len(choices), "photos at", round(ms, 3), "ms")
        predictions.extend([center, retry])
    a, b, c, d = predictions
    for key, base, trial in (("weights", a, c), ("combined", a, d), ("weights_with_zoom", b, d)):
        if field.paired(y, base, trial) != report[key]:
            raise ValueError(key)
    # Paired bootstrap samples contributors with replacement, retaining all their photos.
    _, groups = np.unique([r["group"] for r in rows], return_inverse=True)
    n = np.bincount(groups)
    delta = np.bincount(groups, weights=(d == y).astype(int) - (a == y).astype(int))
    ix = np.random.default_rng(321).integers(len(n), size=(10000, len(n)))
    low, high = np.quantile(100 * delta[ix].sum(1) / n[ix].sum(1), [.025, .975])
    print(f"Combined change {100 * delta.sum() / len(y):+.2f} points, "
          f"95% contributor bootstrap interval {low:+.2f} to {high:+.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    field.checked()
    test = field.rows("test")
    verify(test, export(test) if args.export else HERE / "predictions.csv")
