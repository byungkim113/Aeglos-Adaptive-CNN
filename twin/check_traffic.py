"""Replay the saved traffic demo with the same photographs and order for each policy.

Run python twin/check_traffic.py > comparison.csv. Optional --shuffles 100 adds
paired permutations of the burst and random workloads. No datasets required.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
from governor_study import FAST, HZ, POLICIES, arrivals, simulate

PROFILES = {
    "auto": "gov rx/rx/never", "fast": "fast, no mirror", "single": "full, no mirror",
    "steady": "steady", "accuracy": "accuracy", "capped": "capped", "four": "four",
}


def recorded():
    page = (ROOT / "docs/slider.html").read_text(encoding="utf8")
    codes = np.array(json.JSONDecoder().raw_decode(page.split("const D = ", 1)[1])[0]["photos"])
    report = json.loads((ROOT / "build/verified_governor.json").read_text())
    return codes, {(r["load"], r["mode"]): r for r in report["runs"]}


def replay(codes, name, times, reference=None):
    # Only the two original threshold decisions are encoded. Policies here
    # never need a raw margin or a new confidence threshold.
    margins = np.stack([(codes >> (10 + i) & 1) * FAST[i] for i in range(2)] + [np.zeros_like(codes)])
    truth = codes >> 8 & 3
    ok = [(codes >> (2 * i) & 3) == truth for i in range(4)]
    n = len(codes)
    for mode, policy in PROFILES.items():
        trace = []
        hit, count, ticks, paths, _ = simulate(times, margins, ok, POLICIES[policy], trace)
        if reference is not None and mode in ("auto", "fast", "accuracy"):
            r = reference[name, mode]
            if (n, hit, n - count, paths.tolist()) != (r["images"], r["correct"], r["dropped"], r["exits"]):
                raise ValueError(f"Replayed counts disagree with saved RTL for {name}, {mode}")
        latency = np.array([t - times[i] for i, _, t in trace]) * (1000 / HZ)
        yield dict(traffic=name, mode=mode, offered=n, correct=hit, dropped=n - count,
                   correct_offered_pct=round(hit * 100 / n, 3), correct_answered_pct=round(hit * 100 / count, 3),
                   mean_ms=round(ticks * 1000 / HZ / count, 6), p95_ms=round(float(np.percentile(latency, 95)), 6),
                   **{f"exit{i+1}": x for i, x in enumerate(paths)})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shuffles", type=int, default=0)
    args = ap.parse_args()
    if args.shuffles < 0:
        ap.error("choose a nonnegative number of shuffles")
    original, reference = recorded()
    writer = None
    for run in range(args.shuffles + 1):
        codes = original if not run else np.random.default_rng([2027, run, 1]).permutation(original)
        for name, times in arrivals(len(codes)):
            if run and name.endswith("/s"):
                continue
            if run and name.startswith("random"):
                rng = np.random.default_rng([2027, run, 2])
                times = np.cumsum(rng.exponential(HZ / 500, len(codes)))
            for row in replay(codes, name, np.rint(times).astype(np.int64), reference if not run else None):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, ["run", *row], lineterminator="\n")
                    writer.writeheader()
                writer.writerow(dict(run=run, **row))
    print("Saved Auto, fast and accuracy counts match. All CSV rows are event replays.", file=sys.stderr)


if __name__ == "__main__":
    main()
