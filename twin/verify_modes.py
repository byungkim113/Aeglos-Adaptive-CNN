"""Compare all runtime modes against the integer reference on CIFAR-4 and STL-4.

Run train/audit_overlap.py first. All images are verified before filtering scores.
Each worker has its own Verilator instance because the DLL is stateful.
"""
import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from twin import CORE_MHZ, MODES, ROOT, Twin, mode_thr

sys.path.insert(0, str(Path(ROOT) / "train"))
import golden  # noqa: E402

BUILD = Path(ROOT) / "build"
SIM_LIMIT = 0.90


def init_worker():
    global twin, params, presets
    twin = Twin()
    params = golden.load(BUILD / "params.json")
    presets = {mode: mode_thr(mode) for mode in MODES}


def verify_batch(batch):
    start, images = batch
    zs = golden.logits_batch(params, images)
    flipped = golden.logits_flip_final(params, images)
    both = zs[-1] + flipped
    nh = len(zs)
    references = {mode: golden.cascade_retry(zs, flipped, thr, golden.retry_thr(thr, nh))
                  for mode, thr in presets.items() if mode != "accuracy"}
    rows = []
    for i, image in enumerate(images):
        row = []
        for mode, thr in presets.items():
            # Accuracy mode must take the retry path independently of the reference thresholds.
            if mode == "accuracy":
                h, cls = nh, int(both[i].argmax())
            else:
                pred, exits = references[mode]
                h, cls = int(exits[i]), int(pred[i])
            scores = [z[i].tolist() for z in zs[:h + 1]]
            if h == nh:
                scores[-1] = both[i].tolist()
            ordered = sorted(scores[-1])
            expected = (cls, h + 1, ordered[-1] - ordered[-2], scores)
            r = twin.classify(image, thr)
            actual = (r["cls"], r["exit"], r["margin"], r["z"])
            if actual != expected:
                raise ValueError(f"image {start+i} {mode}: RTL {actual}, expected {expected}")
            row.append((r["cls"], r["exit"], r["cycles"]))
        rows.append(row)
    return rows


def summarize(results, labels):
    ok = results[:, :, 0] == labels[:, None]
    adaptive = ok[:, MODES.index("adaptive")]
    accuracy = ok[:, MODES.index("accuracy")]
    stats = dict(images=len(labels), fixed=int((~adaptive & accuracy).sum()),
                 regressed=int((adaptive & ~accuracy).sum()))
    for j, mode in enumerate(MODES):
        classes, exits, cycles = results[:, j].T
        mean = float(cycles.mean())
        confusion = np.zeros((4, 4), dtype=int)
        np.add.at(confusion, (labels, classes), 1)
        stats[mode] = dict(correct=int(ok[:, j].sum()), accuracy=float(ok[:, j].mean()),
                           confusion=confusion.tolist(),
                           fixed_vs_adaptive=int((~adaptive & ok[:, j]).sum()),
                           regressed_vs_adaptive=int((adaptive & ~ok[:, j]).sum()),
                           fixed_vs_accuracy=int((~accuracy & ok[:, j]).sum()),
                           regressed_vs_accuracy=int((accuracy & ~ok[:, j]).sum()),
                           exit_counts=np.bincount(exits, minlength=5)[1:].tolist(),
                           mean_cycles=mean, compute_ms=mean / (CORE_MHZ * 1000),
                           p95_compute_ms=float(np.percentile(cycles, 95) / (CORE_MHZ * 1000)),
                           compute_fps=CORE_MHZ * 1e6 / mean)
    return stats


def verify(pool, name, images, labels):
    keep = np.ones(len(images), dtype=bool)
    for source in ("cifar_train", "cinic", "stl_train"):
        with np.load(BUILD / "audit" / f"{name}_{source}.npz") as audit:
            sim = audit["sim"]
            if sim.shape != keep.shape or not np.isfinite(sim).all():
                raise ValueError(f"Invalid overlap audit for {name} / {source}")
            keep &= sim <= SIM_LIMIT
    batches = ((k, images[k:k + 16]) for k in range(0, len(images), 16))
    rows = []
    for batch in pool.imap(verify_batch, batches):
        rows.extend(batch)
        if len(rows) % 400 == 0 or len(rows) == len(images):
            print(f"{name} {len(rows)}/{len(images)} passed all modes", flush=True)
    results = np.asarray(rows)
    return dict(all=summarize(results, labels), filtered=summarize(results[keep], labels[keep]))


def main():
    from eval_robust import load_cifar4, load_stl4

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    report = dict(core_mhz=CORE_MHZ, max_similarity=SIM_LIMIT, classes=["cat", "dog", "deer", "horse"],
                  params_sha256=hashlib.sha256((BUILD / "params.json").read_bytes()).hexdigest(),
                  thresholds={mode: mode_thr(mode) for mode in MODES})
    with multiprocessing.get_context("spawn").Pool(args.workers, init_worker) as pool:
        for name, loader in (("cifar_test", load_cifar4), ("stl_test", load_stl4)):
            report[name] = verify(pool, name, *loader())
            print(report[name]["filtered"], flush=True)
    out = BUILD / "verified_modes.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: classes, exits, margins and logits matched. Results in {out}")


if __name__ == "__main__":
    main()
