"""Run tb_core in Icarus and compare against golden.py bit-exactly.

usage: python sim/run_core.py --n 8 [--thr 12345] [--params build/params.json]
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "train"), os.path.join(ROOT, "host")]
import golden  # noqa: E402
from modes import CORE_MHZ, DISABLED, MODES, thresholds  # noqa: E402

OSS = os.path.expanduser("~/tools/oss-cad-suite")
os.environ["PATH"] = os.pathsep.join([os.path.join(OSS, "bin"), os.path.join(OSS, "lib"), os.environ["PATH"]])


def tool(name):
    for d in (os.path.join(OSS, "bin"), os.path.join(OSS, "lib")):
        p = os.path.join(d, name + ".exe")
        if os.path.exists(p):
            return p
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    preset = ap.add_mutually_exclusive_group()
    preset.add_argument("--thr", type=int, nargs="*", default=None, help="early-exit and retry thresholds")
    preset.add_argument("--mode", choices=MODES, help="runtime preset (default: single full pass)")
    ap.add_argument("--params", default=os.path.join(ROOT, "build", "params.json"))
    ap.add_argument("--top", action="store_true", help="system test through SPI (tb_top + zero7_top)")
    ap.add_argument("--rstmid", type=int, default=None, help="core test: reset this many cycles into a frame first")
    ap.add_argument("--stress", action="store_true", help="top test: malformed traffic, streaming, mid-inference writes")
    ap.add_argument("--sclk", default=None, help="top test: SCLK low,high times in ns, e.g. 20,20 (25 MHz)")
    ap.add_argument("--tmiso", type=int, default=0, help="top test: MISO delay back to master (ns)")
    ap.add_argument("--sclk-status", default=None, help="top test: SCLK low,high (ns) for status reads only")
    ap.add_argument("--clkmhz", type=float, default=CORE_MHZ, help="top test: core clock (MHz)")
    ap.add_argument("--tskew", type=int, default=0, help="top test: MOSI change delay after SCLK falls (ns)")
    args = ap.parse_args()
    if not 1 <= args.n <= (64 if args.top else 1000):
        ap.error("image count must fit the testbench (1..64 for SPI, 1..1000 for core)")
    if args.stress and not args.top:
        ap.error("--stress requires --top")
    if args.thr and len(args.thr) > 3:
        ap.error("at most three thresholds supported")

    out = os.path.join(ROOT, "sim", "out")
    os.makedirs(out, exist_ok=True)
    # Keep test-generated tables separate from the signed-off Vivado inputs.
    subprocess.check_call([sys.executable, os.path.join(ROOT, "train", "gen_rtl.py"), "--params", args.params,
                           "--outdir", out])
    p = golden.load(args.params)
    if args.mode:
        if len(golden.exits(p)) != 3:
            ap.error("the SPI presets require a three-head design")
        thr = thresholds(args.mode, list(p["thr"][:2]) + [p.get("retry_thr", DISABLED)])
    else:
        thr = (args.thr or []) + [DISABLED] * 3

    import torchvision
    ds = torchvision.datasets.CIFAR10(root=os.path.join(ROOT, "data"), train=False, download=False)
    cmap = {3: 0, 5: 1, 4: 2, 7: 3}
    idx = [i for i, t in enumerate(ds.targets) if t in cmap][: args.n]
    imgs = np.asarray(ds.data)[idx]
    labels = [cmap[ds.targets[i]] for i in idx]
    with open(os.path.join(out, "img.hex"), "w") as f:
        for im in imgs:
            for y in range(32):
                for x in range(32):
                    r, g, b = (int(v) for v in im[y, x])
                    f.write(f"{(b << 16) | (g << 8) | r:06x}\n")

    tb = "tb_top" if args.top else "tb_core"
    vvp_out = os.path.join(out, tb + ".vvp")
    srcs = [os.path.join(ROOT, "sim", tb + ".v"), os.path.join(ROOT, "rtl", "cnn_core.v")]
    if args.top:
        srcs += [os.path.join(ROOT, "rtl", "zero7_top.v"), os.path.join(ROOT, "rtl", "spi_slave.v")]
    subprocess.check_call([tool("iverilog"), "-g2012", "-DSIM", "-I", out, "-o", vvp_out] + srcs)
    extra = [f"+RSTMID={args.rstmid}"] if args.rstmid is not None else []
    if args.stress:
        extra.append("+STRESS=1")
    extra += [f"+TMISO={args.tmiso}", f"+TSKEW={args.tskew}", f"+CLKH={500.0 / args.clkmhz}"] if args.top else []
    if args.sclk_status:
        lo, hi = args.sclk_status.split(",")
        extra += [f"+SLO={lo}", f"+SHI={hi}"]
    if args.sclk:
        lo, hi = args.sclk.split(",")
        extra += [f"+TLO={lo}", f"+THI={hi}"]
    r = subprocess.run([tool("vvp"), "-n", vvp_out, f"+N={args.n}"] + [f"+THR{i}={t}" for i, t in enumerate(thr[:3])] + extra,
                       cwd=out,
                       capture_output=True, text=True)
    log = r.stdout
    if "RSTMID at" in log:                        # drop anything the aborted frame printed before the reset
        log = log[log.index("RSTMID at"):]
    open(os.path.join(out, tb + ".log"), "w").write(log + r.stderr)
    heads = [list(map(int, l.split()[1:])) for l in log.splitlines() if l.startswith("HEAD")]
    res = [l for l in log.splitlines() if l.startswith("RES")]
    if r.returncode or "TIMEOUT" in log or "FAIL" in log or len(res) != args.n:
        print(log[-3000:], r.stderr[-2000:])
        sys.exit("FAIL: simulation incomplete")
    if args.stress and ("STRESS done" not in log or "ERROR" in log):
        print(log[-3000:])
        sys.exit("FAIL: stress sequence did not complete cleanly")

    hi = 0
    fails = 0
    for k in range(args.n):
        gr = golden.infer(p, imgs[k], thr=thr)
        exp_heads = gr["heads"]
        for hsel, z in exp_heads:
            got = heads[hi]; hi += 1
            if got[0] != hsel or got[1:] != [int(v) for v in z]:
                fails += 1
                print(f"img {k} head{hsel} MISMATCH rtl {got[1:]} golden {[int(v) for v in z]}")
        m = re.search(r"cls (\d+) exit (\d+) cycles (\d+) margin (-?\d+)", res[k])
        cls, ex, cyc, margin = map(int, m.groups())
        # On retry, "z" keeps the original pass. The final HEAD carries the summed logits.
        expected_margin = golden.margin(exp_heads[-1][1])
        ok = cls == gr["cls"] and ex == gr["exit"] and margin == expected_margin
        if args.mode == "accuracy":
            ok = ok and ex == 4
        fails += not ok
        print(f"img {k}: label {labels[k]} rtl cls {cls} exit {ex} cycles {cyc} margin {margin}"
              f"  golden cls {gr['cls']} exit {gr['exit']} margin {expected_margin}"
              f"  {'OK' if ok else 'MISMATCH'}")
    print("PASS (bit-exact)" if fails == 0 else f"FAIL ({fails} mismatches)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
