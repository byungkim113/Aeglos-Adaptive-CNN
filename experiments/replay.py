"""Reproduce the Team Aeglos released-model timing replay at repository revision 4b6717a.

Run from the repository root using python3 experiments/replay.py > results.csv
Uses the repository's existing NumPy model. No new image set or physical measurements.
Before running the exploratory schedule, validate the original summaries for all 44
Verilator traffic runs. The new schedule has 50-photo blocks of 800 and 950 offers/s.
Each seed permutes the same 3,116 STL inputs once, identically for all policies.
"""
import csv
import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "twin"))
import check_traffic as traffic


def check_reference(photos, reference):
    saved = json.loads(Path("build/verified_four.json").read_text())
    records = {(r["load"], r["mode"]): r for r in saved["runs"]}
    checked = set()
    for name, times in traffic.arrivals(len(photos)):
        cycles = np.rint(times).astype(np.int64)
        for row in traffic.replay(photos, name, cycles, reference):
            key = (name, row["mode"])
            if key not in records:
                continue
            r = records[key]
            if (row["correct"] != r["correct"] or row["dropped"] != r["dropped"]
                    or [row[f"exit{i+1}"] for i in range(4)] != r["exits"]):
                raise ValueError(f"Saved RTL mismatch at {key}")
            checked.add(key)
    if len(checked) != 44 or len(photos) != 3116:
        raise ValueError("Expected the 44 runs of 3,116 offered photos")


def head_check(photos, rates):
    """Separate the value of depth from the value of admitting another transfer.

    Under these two spacings the timed policy reaches layer six before an
    800/s gap. It follows the cap before a 950/s gap. The last photo always
    uses the mirror. Compute both scores directly from the saved head labels,
    independently of the event simulation.
    """
    label = (photos >> 8) & 3
    first, second, deep, mirror = [(photos >> (2*i)) & 3 for i in range(4)]
    cap = np.where((photos >> 10) & 1, first, second)
    delta = (deep == label).astype(int) - (cap == label).astype(int)
    extended = rates[1:] == 800
    # Each image has k/N probability of getting one of these k longer gaps.
    return delta, (cap == label), (mirror == label), extended


def main():
    photos, ref = traffic.recorded()
    check_reference(photos, ref)
    rates = np.where((np.arange(len(photos)) // 50) % 2 == 0, 800, 950)
    cycles = np.rint(np.cumsum(traffic.HZ / rates)).astype(np.int64)
    delta, cap_ok, mirror_ok, extended = head_check(photos, rates)
    print(f"Longer gaps {extended.sum()}, corrected {(delta > 0).sum()}, "
          f"regressed {(delta < 0).sum()}, expected gain {extended.sum()*delta.mean():.4f}",
          file=sys.stderr)
    writer = None
    for seed in range(1, 101):
        order = np.random.default_rng([2027, seed, 1]).permutation(len(photos))
        ordered = photos[order]
        row = dict(seed=seed, block_size=50, low_offers_s=800, high_offers_s=950, offered=len(photos))
        for r in traffic.replay(ordered, "800<->950", cycles):
            if r["mode"] in ("four", "capped", "auto", "single"):
                for key in ("correct", "dropped", "mean_ms", "p95_ms"):
                    row[r["mode"] + "_" + key] = r[key]
        row["gain_over_cap"] = row["four_correct"] - row["capped_correct"]
        cap_count = int(cap_ok[order[:-1]].sum()) + int(mirror_ok[order[-1]])
        gain = int(delta[order[:-1][extended]].sum())
        if (row["four_dropped"] or row["capped_dropped"]
                or row["capped_correct"] != cap_count or row["gain_over_cap"] != gain):
            raise ValueError(f"Disagreement with direct head comparison for seed {seed}")
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
