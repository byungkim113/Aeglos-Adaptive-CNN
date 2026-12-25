"""Check the load governor in the real RTL against the integer reference and the event model.

Frames arrive at exact clock cycles with the timing of 25 MHz SPI writes. For every answer the class, margin and logits
must equal the integer model at the reported exit, the drop/exit decisions must equal train/governor_study.py, and an
early exit must clear its threshold unless the timed cap forces exit 2. Sweeps both controller cutoffs.

usage: python twin/verify_governor.py [--workers 6] [--n 3116] [--four]
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from twin import CORE_MHZ, DISABLED, ROOT, Twin, mode_thr

sys.path.insert(0, str(Path(ROOT) / "train"))
import golden  # noqa: E402
from governor_study import CAP_CUTOFF, CYC, EARLY_CUTOFF, GAP_IDLE, POLICIES, TX, arrivals, load, simulate
from check_traffic import PROFILES

BUILD = Path(ROOT) / "build"


def setup(x, y, z, both):
    global X, Y, Z, BOTH, twin
    X, Y, Z, BOTH, twin = x, y, z, both, Twin()


def margin(v):
    s = np.sort(v, -1)
    return s[..., -1] - s[..., -2]


def check_rows(out, idx, thr):
    """Every answer must be bit-exact for the exit it reports."""
    for row, i in zip(out, idx):
        if not row[0]:
            continue
        e = int(row[2])
        ref = BOTH[i] if e == 4 else Z[e - 1][i]
        assert row[1] == ref.argmax() and row[5] == margin(ref), (i, row.tolist(), ref.tolist())
        assert row[4] == CYC[e - 1], (i, row.tolist())
        if e >= 3:
            assert (row[8:12] == ref).all(), (i, row.tolist(), ref.tolist())
        # Only Four may force exit 2. The per-frame model and sweep below check eligibility.
        if e < 3 and not (e == 2 and len(thr) == 4 and thr[3] == 4):
            assert margin(ref) >= thr[e - 1]


def stream_job(job):
    load_name, start, mode = job
    n = len(start)
    thr = mode_thr("adaptive")[:2] + [DISABLED] if mode == "fast" else mode_thr(mode)
    out = twin.stream(X[:n], start, thr, TX)
    check_rows(out, range(n), thr)
    policy = POLICIES[PROFILES.get(mode, mode)]
    M = np.stack([margin(z[:n]) for z in Z])
    OK = [z[:n].argmax(1) == Y[:n] for z in Z] + [BOTH[:n].argmax(1) == Y[:n]]
    trace = []
    simulate(start, M, OK, policy, trace)
    model = np.zeros(n, int)
    for i, e, _ in trace:
        model[i] = e
    exits = np.where(out[:, 0] == 1, out[:, 2], 0)
    if np.any(model != exits):
        bad = np.flatnonzero(model != exits)
        raise ValueError(f"{load_name} {mode} model and RTL disagree on {len(bad)} frames. First indices {bad[:8]}")
    ok = (out[:, 0] == 1) & (out[:, 1] == Y[:n])
    done = out[:, 0] == 1
    return dict(load=load_name, mode=mode, images=n, correct=int(ok.sum()), correct_pct=100 * float(ok.mean()),
                dropped=int((~done).sum()), exits=np.bincount(exits, minlength=5)[1:].tolist(),
                mean_latency_ms=float((out[done, 6] - start[done]).mean() / CORE_MHZ / 1000),
                model_disagreements=int((model != exits).sum()))


def expected_first_exit(mode, offset, margins):
    """First exit for two frames. Offset starts at commit, counters start GAP_IDLE cycles later."""
    gap = offset - GAP_IDLE
    thr = mode_thr(mode)
    if gap >= CYC[2]:
        return 4
    if mode == "four" and gap >= EARLY_CUTOFF:
        return 3
    if gap < CYC[0] and margins[0] >= thr[0]:
        return 1
    if gap < CYC[1] and (margins[1] >= thr[1] or (mode == "four" and gap < CAP_CUTOFF)):
        return 2
    return 3


def sweep_job(job):
    """Frame B starts arriving at cycle c of frame A. Both answers must be exact and A's exit must follow from c."""
    a, offsets, mode = job
    thr = mode_thr(mode)
    tx, seen = (TX if mode == "four" else 4096), set()
    margins = [margin(z[a]) for z in Z[:2]]
    b = (a + 1) % len(X)
    for c in offsets:
        out = twin.stream(X[[a, b]], np.array([0, tx + c]), thr, tx)
        assert out[:, 0].all()
        check_rows(out, [a, b], thr)
        # Check both timed cutoffs down to one cycle. Keep the original guard
        # around the final cycles of each head where pressure is registered.
        e = expected_first_exit(mode, c, margins)
        if all(abs(c - t) > 8 for t in CYC[:3]):
            assert out[0, 2] == e, (a, c, out[0].tolist(), e)
        assert out[1, 2] == 4            # nothing follows B, so it gets full depth and a second look
        seen.add(int(out[0, 2]))
    return len(offsets), seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n", type=int, default=0, help="images per load (0 = all)")
    ap.add_argument("--four", action="store_true", help="verify candidate and baselines in a separate report")
    args = ap.parse_args()
    x, y = load("stl")
    perm = np.random.default_rng(0).permutation(len(x))
    x, y = x[perm], y[perm]
    if args.n:
        x, y = x[:args.n], y[:args.n]
    p = golden.load(BUILD / "params.json")
    z = golden.logits_batch(p, x)
    both = z[-1] + golden.logits_flip_final(p, x)
    modes = ("four", "auto", "capped", "single") if args.four else ("auto", "fast", "adaptive", "accuracy")
    streams = [(name, np.round(arr).astype(np.int64), mode) for name, arr in arrivals(len(x)) for mode in modes]
    sweep_mode = "four" if args.four else "auto"
    checks = (CAP_CUTOFF + GAP_IDLE, EARLY_CUTOFF + GAP_IDLE, CYC[2]) if args.four else CYC[:3]
    near = [t + d for t in checks for d in range(-12, 13)]
    rng = np.random.default_rng(2)
    # images that would leave at exit 1, at exit 2 only, and at neither
    m0, m1 = margin(z[0]), margin(z[1])
    thr = mode_thr("auto")
    pick = [int(np.flatnonzero(s)[0]) for s in (m0 >= thr[0], (m0 < thr[0]) & (m1 >= thr[1]),
                                                 (m0 < thr[0]) & (m1 < thr[1]))]
    sweeps = [(a, part, sweep_mode) for a in pick
              for part in np.array_split(near + rng.integers(0, 270_000, 60).tolist(), 4)]
    with multiprocessing.Pool(args.workers, setup, (x, y, z, both)) as pool:
        sw = pool.map_async(sweep_job, sweeps, 1)
        rows = []
        for r in pool.imap(stream_job, streams, 1):
            rows.append(r)
            print(f"{r['load']:18s} {r['mode']:9s} correct {r['correct_pct']:6.2f}%  dropped {r['dropped']:5d}  "
                  f"latency {r['mean_latency_ms']:.2f} ms  exits {r['exits']}  model mismatches "
                  f"{r['model_disagreements']}", flush=True)
        sw = sw.get()
    seen = set().union(*(s for _, s in sw))
    assert seen == {1, 2, 3, 4}, seen
    print(f"PASS: every answer bit-exact; {sum(n for n, _ in sw)} arrival offsets swept, exits seen {sorted(seen)}")
    if not args.n:
        report = "verified_four.json" if args.four else "verified_governor.json"
        (BUILD / report).write_text(json.dumps(dict(
            dataset="STL-4 test, overlap-filtered, shuffled seed 0", core_mhz=CORE_MHZ, transfer_cycles=TX,
            scope="Verilated core RTL with open-loop arrivals. No physical board.", sweep_offsets=sum(n for n, _ in sw),
            runs=rows), indent=1) + "\n")


if __name__ == "__main__":
    main()
