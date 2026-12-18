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


def main():
    from eval_robust import load_stl4

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64, help="number of consecutive STL-4 test images")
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
    if args.n == 64:
        (BUILD / "verified_spi.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS: sequential and streamed SPI results matched the integer reference")


if __name__ == "__main__":
    main()
