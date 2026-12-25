"""Exercise the real Pi driver against the full ZERO7 RTL through the SPI pins."""
import argparse
import ctypes
import json
from pathlib import Path
import sys

import numpy as np

from twin import CORE_MHZ, MODES, ROOT, mode_thr
from zero7_cnn import Zero7CNN, STATUS_HZ, FPGA_HZ

sys.path.insert(0, str(Path(ROOT) / "train"))
import golden  # noqa: E402
from governor_study import CYC  # noqa: E402

BUILD = Path(ROOT) / "build"
DLL = BUILD / "spi_twin/zero7_spi.dll"
WRITE_HZ = 25_000_000


class SpiTwin:
    """One simulated board per process with a spidev-compatible transfer method."""

    def __init__(self, phase):
        self.lib = ctypes.CDLL(str(DLL))
        self.lib.spi_init.restype = None
        self.lib.spi_cycles.restype = ctypes.c_uint64
        self.lib.spi_xfer.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_ubyte),
                                     ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.spi_init()
        self.phase = phase
        self.max_speed_hz = WRITE_HZ

    def xfer3(self, data, speed_hz=0):
        speed = speed_hz or self.max_speed_hz
        clocks, rem = divmod(int(FPGA_HZ), speed)
        if rem:
            raise ValueError("SPI speed must divide the core clock")
        rx = (ctypes.c_ubyte * len(data))()
        if self.lib.spi_xfer(bytes(data), rx, len(data), clocks, self.phase):
            raise ValueError("invalid SPI transaction")
        return bytes(rx)

    def cycles(self):
        return self.lib.spi_cycles()


def check(rows, expected):
    if len(rows) != len(expected):
        raise ValueError("wrong number of SPI results")
    for i, (row, ref) in enumerate(zip(rows, expected)):
        actual = (row["cls"], row["exit"], row["margin"])
        if actual != ref or row["overflow"] or row["magic"] != 0xA5:
            raise ValueError(f"frame {i}: status {row}, expected {ref}")


def measure(acc, images, refs):
    bus = acc.spi
    single, elapsed = [], []
    for img in images:
        start = bus.cycles()
        single.append(acc.classify(img, timeout=5))
        elapsed.append(bus.cycles() - start)
    check(single, refs)
    start = bus.cycles()
    stream = acc.classify_batch(images, timeout=5)
    total = bus.cycles() - start
    check(stream, refs)
    if [r["cycles"] for r in single] != [r["cycles"] for r in stream]:
        raise ValueError("compute cycle mismatch")
    return dict(images=len(images), single_mean_ms=float(np.mean(elapsed) / (CORE_MHZ * 1000)),
                single_p95_ms=float(np.percentile(elapsed, 95) / (CORE_MHZ * 1000)),
                single_fps=len(images)*FPGA_HZ / sum(elapsed), stream_fps=len(images)*FPGA_HZ / total,
                stream_cycles=total, speedup=sum(elapsed) / total,
                exits=np.bincount([r["exit"] for r in stream], minlength=5)[1:].tolist())


def check_governor(images, p, mode="auto", phase=0):
    """Exercise idle, back-to-back, aborted and mode-switch transactions through the pins."""
    z = golden.logits_batch(p, images)
    both = z[-1] + golden.logits_flip_final(p, images)

    def exact(rows):
        if len(rows) != len(images):
            raise ValueError(f"{mode}: missing SPI results")
        for i, r in enumerate(rows):
            if r["exit"] not in range(1, 5) or r["magic"] != 0xA5 or r["cycles"] != CYC[r["exit"] - 1]:
                raise ValueError(f"{mode} frame {i}: invalid status {r}")
            ref = both[i] if r["exit"] == 4 else z[r["exit"] - 1][i]
            if (r["cls"], r["margin"], r["overflow"]) != (int(ref.argmax()), golden.margin(ref), 0):
                raise ValueError(f"{mode} frame {i}: {r}")
        return [r["exit"] for r in rows]

    acc = Zero7CNN(spi=SpiTwin(phase))
    acc.set_mode(mode)
    idle = exact([acc.classify(img, timeout=5) for img in images])
    if set(idle) != {4}:                        # status polling alone must not count as load
        raise ValueError(f"idle link exits {idle}")
    start = acc.spi.cycles()
    busy = exact(acc.classify_batch(images, timeout=5))
    fps = len(images) * FPGA_HZ / (acc.spi.cycles() - start)
    if mode == "four":
        # The driver's single status poll between 25 MHz writes finishes before
        # the cap cutoff. Both allowed early exits finish within the next write.
        first = mode_thr(mode)[0]
        expected = [1 if golden.margin(v) >= first else 2 for v in z[0][:-1]] + [4]
        if busy != expected:
            raise ValueError(f"four phase {phase}: streamed exits {busy}, expected {expected}")
    elif busy[-1] != 4 or (len(busy) > 1 and min(busy[:-1]) > 2):
        raise ValueError(f"streamed exits {busy}")
    acc.spi.xfer3(bytes([1]) + images[0].tobytes()[:99])          # aborted transfer: no frame, and no lasting load
    if acc.classify(images[0], timeout=5)["exit"] != 4:
        raise ValueError("aborted transfer left the governor under load")
    acc.set_mode("adaptive")
    for img in images[:8]:
        r, ref = acc.classify(img, timeout=5), golden.infer(p, img, thr=mode_thr("adaptive"))
        if (r["cls"], r["exit"]) != (ref["cls"], ref["exit"]):
            raise ValueError(f"governor still active after leaving {mode}")
    return dict(images=len(images), idle_exits=np.bincount(idle, minlength=5)[1:].tolist(),
                stream_exits=np.bincount(busy, minlength=5)[1:].tolist(), stream_fps=fps)


def main():
    from eval_robust import load_stl4

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64, help="number of consecutive STL-4 test images")
    ap.add_argument("--four", action="store_true", help="also check four-level streaming at both SPI phases")
    args = ap.parse_args()
    images, _ = load_stl4("test")
    if not 1 <= args.n <= len(images):
        ap.error("invalid number of images")
    images = images[:args.n]
    p = golden.load(BUILD / "params.json")
    report = dict(dataset="STL-4 test, first N in dataset order", core_mhz=CORE_MHZ,
                  write_hz=WRITE_HZ, status_hz=STATUS_HZ, overhead_clocks_per_transaction=45,
                  scope="RTL pin simulation, excludes host software and physical delays", modes={})
    for mode in MODES:
        thr = mode_thr(mode)
        refs = []
        for img in images:
            r = golden.infer(p, img, thr=thr)
            refs.append((r["cls"], r["exit"], golden.margin(r["heads"][-1][1])))
        for phase in (0, 1):
            # Phase 0 covers every image. Repeat the prefix on the other alignment.
            n = min(args.n, 4) if phase else args.n
            acc = Zero7CNN(spi=SpiTwin(phase))
            for k, value in enumerate(thr):
                acc.set_thr(value, k)
            if acc.status()["thr"] != thr[0]:
                raise ValueError("threshold readback mismatch")
            stats = measure(acc, images[:n], refs[:n])
            print(mode, phase, stats, flush=True)
            if not phase:
                report["modes"][mode] = stats
            else:
                report["alternate_phase_images_per_mode"] = n
    report["governor"] = check_governor(images, p)
    print("auto", report["governor"], flush=True)
    if args.four:
        report["four"] = []
        for phase in (0, 1):
            stats = check_governor(images, p, "four", phase)
            report["four"].append(dict(phase=phase, **stats))
            print("four", phase, stats, flush=True)
    if args.n == 64:
        filename = "verified_spi_four.json" if args.four else "verified_spi.json"
        (BUILD / filename).write_text(json.dumps(report, indent=2) + "\n")
    print("PASS: sequential and streamed SPI results matched the integer reference")


if __name__ == "__main__":
    main()
