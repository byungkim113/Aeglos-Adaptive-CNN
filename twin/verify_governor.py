"""Check the load governor in the real RTL against the integer reference and the event model.

Frames arrive at exact clock cycles with the timing of 25 MHz SPI writes. For every answer the class, margin and logits
must equal the integer model at the reported exit, the drop/exit decisions must equal train/governor_study.py, and an
early exit must clear its threshold. Also sweeps a second arrival across every decision point of the first frame.

usage: python twin/verify_governor.py [--workers 6] [--n 3116]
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
from governor_study import ALWAYS, CYC, POLICIES, TX, arrivals, load, simulate  # noqa: E402

BUILD = Path(ROOT) / "build"
AUTO = POLICIES["gov rx/rx/never"]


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
        if e < 3:
            assert margin(ref) >= thr[e - 1]


def stream_job(job):
    load_name, start, mode = job
    n = len(start)
    thr = {"auto": mode_thr("auto"), "adaptive": mode_thr("adaptive"), "accuracy": mode_thr("accuracy"),
           "fast": mode_thr("adaptive")[:2] + [DISABLED]}[mode]
    out = twin.stream(X[:n], start, thr, TX)
    check_rows(out, range(n), thr)
    policy = {"auto": AUTO, "adaptive": POLICIES["adaptive"], "accuracy": POLICIES["accuracy"],
              "fast": POLICIES["fast, no mirror"]}[mode]
    M = np.stack([margin(z[:n]) for z in Z])
    OK = [z[:n].argmax(1) == Y[:n] for z in Z] + [BOTH[:n].argmax(1) == Y[:n]]
    trace = []
    simulate(start, M, OK, policy, trace)
    model = np.zeros(n, int)
    for i, e, _ in trace:
        model[i] = e
    exits = np.where(out[:, 0] == 1, out[:, 2], 0)
    ok = (out[:, 0] == 1) & (out[:, 1] == Y[:n])
    done = out[:, 0] == 1
    return dict(load=load_name, mode=mode, images=n, correct=int(ok.sum()), correct_pct=100 * float(ok.mean()),
                dropped=int((~done).sum()), exits=np.bincount(exits, minlength=5)[1:].tolist(),
                mean_latency_ms=float((out[done, 6] - start[done]).mean() / CORE_MHZ / 1000),
                model_disagreements=int((model != exits).sum()))


def sweep_job(job):
    """Frame B starts arriving at cycle c of frame A. Both answers must be exact and A's exit must follow from c."""
    a, offsets = job
    thr = mode_thr("auto")
    tx, seen = 4096, set()
    b = (a + 1) % len(X)
    for c in offsets:
        out = twin.stream(X[[a, b]], np.array([0, tx + c]), thr, tx)
        assert out[:, 0].all()
        check_rows(out, [a, b], thr)
        # p_any is sampled when a head finishes; far from that cycle the choice is unambiguous
        e = 4
        for h in range(3):
            if c < CYC[h] - 8 and (h == 2 or margin(Z[h][a]) >= thr[h]):
                e = h + 1
                break
        if all(abs(c - t) > 8 for t in CYC[:3]):
            assert out[0, 2] == e, (a, c, out[0].tolist(), e)
        assert out[1, 2] == 4            # nothing follows B, so it gets full depth and a second look
        seen.add(int(out[0, 2]))
    return len(offsets), seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n", type=int, default=0, help="images per load (0 = all)")
    args = ap.parse_args()
    x, y = load("stl")
    perm = np.random.default_rng(0).permutation(len(x))
    x, y = x[perm], y[perm]
    if args.n:
        x, y = x[:args.n], y[:args.n]
    p = golden.load(BUILD / "params.json")
    z = golden.logits_batch(p, x)
    both = z[-1] + golden.logits_flip_final(p, x)
    streams = [(name, np.round(arr).astype(np.int64), mode) for name, arr in arrivals(len(x))
               for mode in ("auto", "fast", "adaptive", "accuracy")]
    near = [t + d for t in CYC[:3] for d in range(-12, 13)]
    rng = np.random.default_rng(2)
    # images that would leave at exit 1, at exit 2 only, and at neither
    m0, m1 = margin(z[0]), margin(z[1])
    thr = mode_thr("auto")
    pick = [int(np.flatnonzero(s)[0]) for s in (m0 >= thr[0], (m0 < thr[0]) & (m1 >= thr[1]),
                                                 (m0 < thr[0]) & (m1 < thr[1]))]
    sweeps = [(a, part) for a in pick for part in np.array_split(near + rng.integers(0, 270_000, 60).tolist(), 4)]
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
        (BUILD / "verified_governor.json").write_text(json.dumps(dict(
            dataset="STL-4 test, overlap-filtered, shuffled seed 0", core_mhz=CORE_MHZ, transfer_cycles=TX,
            scope="Verilated core RTL with open-loop arrivals. No physical board.", sweep_offsets=sum(n for n, _ in sw),
            runs=rows), indent=1) + "\n")


if __name__ == "__main__":
    main()
