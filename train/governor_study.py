"""Choose the load-governor rule on calibration images, then report it on the test sets.

An event model of the two input banks, the 25 MHz SPI link and the engine. All policies see identical arrivals. A frame
is lost if its input bank is still occupied when its transfer starts (the RTL drops it there).
The original Auto rule used 2,000 withheld training-pool images (--split calib). Later policies on the four-level
branch were explored after viewing test results. Evaluate on independent data before drawing population conclusions.

usage: python train/governor_study.py --split calib|stl|cifar
"""
import argparse
import os

import numpy as np

import golden

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TX = 3073 * 40 + 45                        # image write at 25 MHz, in 125 MHz core cycles
CYC = (67_838, 106_322, 143_685, 282_620)  # frame start -> answer: exit 1, exit 2, final head, mirrored
HZ = 125e6
FAST = (163932, 116272, 32209)
EARLY_CUTOFF = CYC[2] - 3072 * 40
CAP_CUTOFF = EARLY_CUTOFF // 2
SELECTIVE = 76303
ALWAYS = (1 << 31) - 2
GAP_BUSY, GAP_IDLE = 1, 2                  # cycles from the previous answer, or from commit when idle, to frame start

# name: (early-exit gate, second-look start gate, cancel gate, second-look threshold)
# gates: always / never / rx = a frame is arriving or waiting / full = a complete frame is waiting
POLICIES = {
    "adaptive":  ("always", "never", "never", FAST[2]),
    "fast, no mirror": ("always", "never", "never", -1),
    "full, no mirror": ("never", "never", "never", -1),
    "selective": ("never", "never", "never", SELECTIVE),
    "accuracy":  ("never", "never", "never", ALWAYS),
    "steady": ("never", "rx", "never", ALWAYS),
    "four": ("timed", "rx", "never", ALWAYS),
    "capped": ("cap", "rx", "never", ALWAYS),
    "gov rx/rx/rx":       ("rx", "rx", "rx", ALWAYS),
    "gov rx/rx/never":     ("rx", "rx", "never", ALWAYS),
    "gov rx/full/full":   ("rx", "full", "full", ALWAYS),
    "gov rx/rx/full":     ("rx", "rx", "full", ALWAYS),
    "gov full/full/full": ("full", "full", "full", ALWAYS),
    "gov full/rx/rx":     ("full", "rx", "rx", ALWAYS),
    "gov full/full/full sel": ("full", "full", "full", SELECTIVE),
}


def simulate(arr, M, OK, policy, trace=None):
    """arr: transfer start cycles. Returns correct, answered, total latency, exit counts, cancelled looks."""
    gate_e, gate_r, gate_c, rthr = policy
    n = len(arr)
    k = 0                       # next arrival
    rx = None                   # (frame, commit time)
    waiting, cur, t0, stage, t = [], None, 0, 0, 0
    correct = answered = lat = cancelled = 0
    used = np.zeros(4, int)
    INF = float("inf")

    def pressed(g):
        return g == "always" or (g != "never" and (bool(waiting) or (g == "rx" and rx is not None)))

    def pressure_before(cutoff):
        # Both early heads run before TX. Any waiting frame at those heads
        # must have started before the current compute pass. The RTL samples
        # registered link activity, so the cutoff cycle itself is excluded.
        return bool(waiting) or (rx is not None and rx[1] - TX < t0 + cutoff)

    while k < n or rx or waiting or cur is not None:
        t_a = max(t, arr[k]) if k < n else INF      # a transfer delayed by the link starts now, not in the past
        if rx and k < n:
            t_a = max(t_a, rx[1])          # one SPI link: the next transfer cannot overlap this one
        t_c = rx[1] if rx else INF
        t_e = t0 + CYC[stage] if cur is not None else INF
        t = min(t_a, t_c, t_e)
        gap = GAP_IDLE
        if t == t_e:                       # engine first: an answer frees the bank on the same cycle
            m, done = M[:, cur], None
            if stage < 2:
                if gate_e == "timed":
                    allowed = pressure_before(EARLY_CUTOFF)
                    forced = stage == 1 and pressure_before(CAP_CUTOFF)
                elif gate_e == "cap":
                    allowed, forced = pressed("rx"), stage == 1
                else:
                    allowed, forced = pressed(gate_e), False
                if allowed and (forced or m[stage] >= FAST[stage]):
                    done = stage
            elif stage == 2:
                if m[2] >= rthr or pressed(gate_r):
                    done = 2
            else:
                done = 3
            if done is None:
                stage += 1
        elif t == t_c:
            waiting.append(rx[0]); rx = None
            done = None
        else:
            done = None
            if len(waiting) + (cur is not None) < 2:
                rx = (k, t + TX)
            k += 1
        if done is None and cur is not None and stage == 3 and pressed(gate_c):
            done = 2; cancelled += 1       # second look abandoned: publish the first answer
        if done is not None:
            if trace is not None:
                trace.append((cur, done + 1, t))
            correct += OK[done][cur]; answered += 1; used[done] += 1; lat += t - arr[cur]
            cur, gap = None, GAP_BUSY
        if cur is None and waiting:
            cur, t0, stage = waiting.pop(0), t + gap, 0
    return correct, answered, lat, used, cancelled


def arrivals(n):
    for f in (250, 430, 500, 600, 700, 800, 900, 950, 1000):
        yield f"{f}/s", np.arange(n) * HZ / f
    rng = np.random.default_rng(1)
    gaps = np.where((np.arange(n) // 50) % 2 == 0, HZ / 250, HZ / 950)
    yield "bursts 250<->950", np.cumsum(gaps)
    yield "random 500/s mean", np.cumsum(rng.exponential(HZ / 500, n))


def load(split):
    from eval_robust import load_cifar4, load_stl4
    if split == "calib":
        import torch
        from train import load_cinic4, load_stl4_train
        from train import load_cifar4 as tr
        d = os.path.join(ROOT, "data")
        parts = [tr(d, True), load_cinic4(d), load_stl4_train(d)]
        x = torch.cat([p[0] for p in parts]); y = torch.cat([p[1] for p in parts])
        i = torch.randperm(len(x), generator=torch.Generator().manual_seed(1))[:2000]
        return x[i].permute(0, 2, 3, 1).numpy(), y[i].numpy()
    x, y = load_stl4("test") if split == "stl" else load_cifar4()
    q = ("cifar_train", "cinic", "stl_train")
    tag = "stl_test" if split == "stl" else "cifar_test"
    sims = [np.load(os.path.join(ROOT, "build", "audit", f"{tag}_{s}.npz"))["sim"] for s in q]
    keep = np.max(sims, 0) <= 0.90
    return np.asarray(x)[keep], np.asarray(y)[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("calib", "stl", "cifar"), default="calib")
    args = ap.parse_args()
    p = golden.load(os.path.join(ROOT, "build", "params.json"))
    x, y = load(args.split)
    perm = np.random.default_rng(0).permutation(len(x))
    x, y = x[perm], y[perm]
    z = golden.logits_batch(p, x)
    zr = z[-1] + golden.logits_flip_final(p, x)
    s = [np.sort(v, 1) for v in z]
    M = np.stack([v[:, 3] - v[:, 2] for v in s])
    OK = [v.argmax(1) == y for v in z] + [zr.argmax(1) == y]
    n = len(y)
    print(f"{args.split}: {n} images; correct/offered % (dropped %, latency ms, mirrored %)")
    total = {}
    for name, arr in arrivals(n):
        print(name)
        for pol, cfg in POLICIES.items():
            c, a, lat, used, canc = simulate(arr, M, OK, cfg)
            total.setdefault(pol, []).append(c / n)
            print(f"   {pol:24s} {100*c/n:6.2f}  ({100*(n-a)/n:5.2f}, {lat/a/HZ*1e3:4.2f}, {100*used[3]/a:5.1f})  "
                  f"exits {used.tolist()} cancelled {canc}")
    print("mean over loads:", {k: round(100 * float(np.mean(v)), 2) for k, v in total.items()})


if __name__ == "__main__":
    main()
