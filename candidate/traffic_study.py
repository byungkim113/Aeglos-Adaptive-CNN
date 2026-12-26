"""Replay both snapshots on the same ordered photos. No image or software downloads.

The default invocation checks the committed results. --scores build/revision reads
the arrays produced by a fresh train/field.py score run. Never overwrites the archive.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "analysis"
sys.path.insert(0, str(HERE.parent / "train"))
import field
import governor_study as g

PRESETS = {"Single": "full, no mirror", "Always mirror": "accuracy",
           "Selective mirror": "selective", "Adaptive": "adaptive",
           "Fast": "fast, no mirror", "Steady": "steady",
           "Auto": "gov rx/rx/never", "Capped": "capped", "Four-level": "four"}
BASELINES = ("Single", "Fast", "Steady", "Auto", "Capped")
SCENARIOS = ("bursts", "busy", "random")


def inputs(source):
    field.checked()
    records = field.rows("test")
    truth = np.asarray([field.lab.CLASSES.index(r["label"]) for r in records])
    models = {}
    with (HERE / "predictions.csv").open() as f:
        archived = list(csv.DictReader(f))
    if [r["observation"] for r in archived] != [r["observation"] for r in records]:
        raise ValueError("Test order differs")
    for name in ("released", "candidate"):
        with np.load(source / (name + ".npz"), allow_pickle=False) as data:
            z = [data[k] for k in ("early1", "early2", "single", "z")]
            np.testing.assert_array_equal(data["y"], truth)
            if any(arr.shape != (len(truth), 4) or arr.dtype.kind != "i" for arr in z):
                raise ValueError("Invalid integer scores")
            for key, view in (("z", "center"), ("zoom", "zoom")):
                k = name + "_" + view
                np.testing.assert_array_equal(data[key].argmax(1),
                    [field.lab.CLASSES.index(r[k]) for r in archived])
                np.testing.assert_array_equal(field.margin(data[key]), [int(r[k+"_margin"]) for r in archived])
        if name == "released":
            early = z[:2]
        elif any(not np.array_equal(a,b) for a,b in zip(early, z[:2])):
            raise ValueError("Frozen early scores differ")
        models[name] = (np.stack([field.margin(v) for v in z[:3]]),
                        np.stack([v.argmax(1) == truth for v in z]))
    return models


def comparison(models):
    reference = json.loads((HERE / "results.json").read_text())
    truth = np.array([r["label"] for r in field.rows("test")])
    table = []
    for model, (margins, ok) in models.items():
        n = ok.shape[1]
        for name, arr in g.arrivals(n):
            for label, preset in PRESETS.items():
                trace = []
                c, a, latency, exits, _ = g.simulate(arr, margins, ok, g.POLICIES[preset], trace)
                indices, heads, times = map(np.asarray, zip(*trace))
                hits = ok[heads-1, indices]
                elapsed = (times-arr[indices])/g.HZ*1000
                by_class = {}
                for cls in field.lab.CLASSES:
                    selected = truth[indices] == cls
                    by_class[cls+"_correct"] = int(hits[selected].sum())
                    by_class[cls+"_dropped"] = int((truth == cls).sum()-selected.sum())
                if label == "Four-level":
                    ref = reference[model]["four"][name]
                    if (c, n-a, exits.tolist()) != (ref["correct"], ref["dropped"], ref["exits"]):
                        raise ValueError(f"{model} {name} differs from frozen four-level results")
                table.append(dict(model=model, traffic=name, policy=label, offered=n,
                    answered=a, dropped=n-a, correct=int(c), correct_pct_offered=round(c*100/n, 2),
                    mean_core_ms_per_answer=round(float(np.dot(g.CYC, exits))/a/g.HZ*1000, 5),
                    mean_arrival_to_answer_ms=round(latency/a/g.HZ*1000, 5),
                    p95_arrival_to_answer_ms=round(float(np.percentile(elapsed,95)), 5),
                    layer_3=exits[0], layer_4=exits[1], layer_6=exits[2], mirror=exits[3], **by_class))
    return table


def reshuffles(model, trials=100):
    margins, ok = model
    n = ok.shape[1]
    schedules = {"bursts": dict(g.arrivals(n))["bursts 250<->950"],
                 "busy": np.cumsum(g.HZ/np.where((np.arange(n)//50)%2 == 0, 800, 950))}
    output = []
    for scenario in SCENARIOS:
        for seed in range(1, trials+1):
            order = np.random.default_rng([2027, seed, 1]).permutation(n)
            arr = schedules[scenario] if scenario in schedules else np.cumsum(
                np.random.default_rng([2027, seed, 2]).exponential(g.HZ/500, n))
            arr = np.rint(arr).astype(np.int64)
            row = dict(scenario=scenario, seed=seed, images=n)
            for label in (*BASELINES, "Four-level"):
                c, a, _, _, _ = g.simulate(arr, margins[:,order], ok[:,order], g.POLICIES[PRESETS[label]])
                row[label+"_correct"], row[label+"_dropped"] = int(c), int(n-a)
            output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    models = inputs(args.scores)
    trials = reshuffles(models["candidate"])
    dest = field.OUT / "analysis"
    dest.mkdir(parents=True, exist_ok=True)
    for key, rows in (("policies", comparison(models)), ("replays", trials)):
        path = dest / (key+".csv")
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(path, len(rows), "rows")
        if path.read_text() != (ARCHIVE / path.name).read_text():
            raise ValueError(f"Replay differs from {key} archive")
    for scenario in SCENARIOS:
        for label in BASELINES:
            delta = np.array([v["Four-level_correct"]-v[label+"_correct"]
                              for v in trials if v["scenario"] == scenario])
            print(scenario, label, "wins, ties, losses", int((delta>0).sum()), int((delta==0).sum()),
                  int((delta<0).sum()), "mean gain", round(float(delta.mean()), 2))


if __name__ == "__main__":
    main()
