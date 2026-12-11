#!/usr/bin/env python3
"""Raspberry Pi 5 host for the ZERO7 CNN accelerator.

  python3 zero7_cnn.py --images /path/to/folder      # classify image files (SD card); prints accuracy if
                                                     # files sit in cat/ dog/ deer/ horse/ subfolders
  python3 zero7_cnn.py --camera                      # live camera with on-screen overlay
  python3 zero7_cnn.py --bench 1000                  # throughput benchmark (pipelined, double-buffered)
  options: --thr T1 [T2 [T3]]  (early-exit margin thresholds, then the final head's retry threshold; omitted = keep
           FPGA defaults; 2147483647 = that decision off). Exit 4 in results = retried on the mirrored image.
           --hz 25000000 (SPI clock for images; 25 MHz = 200 MHz / 8 on the Pi 5, 5 samples per bit at the 125 MHz core clock)

Needs: python3-spidev, python3-opencv, python3-picamera2 (camera mode), python3-lgpio (done pin).
Enable SPI with raspi-config (Interface Options -> SPI).
"""
import argparse
import glob
import os
import struct
import time

import numpy as np
import spidev

CLASSES = ["cat", "dog", "deer", "horse"]
CMD_IMG, CMD_THR, CMD_STATUS = 0x01, 0x03, 0x00
STATUS_HZ = 5_000_000
FPGA_HZ = 100e6


class Zero7CNN:
    def __init__(self, hz=25_000_000, bus=0, dev=0):
        self.spi = spidev.SpiDev()
        self.spi.open(bus, dev)
        self.spi.mode = 0
        self.spi.max_speed_hz = hz
        st = self.status()
        if st["magic"] != 0xA5:
            raise RuntimeError(f"FPGA not responding (magic {st['magic']:#x}); check bitstream / wiring")

    def status(self):
        # status comes back on MISO, whose timing margin is small at 20 MHz: read it at 5 MHz (16 bytes = 26 us)
        r = bytes(self.spi.xfer3([CMD_STATUS] + [0] * 15, STATUS_HZ))
        magic, flags, seq, ce, cycles, margin, thr = struct.unpack("<BBBBIii", r)
        return dict(magic=magic, bank_full=flags >> 6, busy=(flags >> 5) & 1, overflow=(flags >> 4) & 1, seq=seq,
                    cls=ce & 3, exit=(ce >> 2) & 7, cycles=cycles, margin=margin, thr=thr)

    def set_thr(self, thr, exit_idx=0):
        """exit_idx 0/1/2 -> SPI commands 0x03/0x04/0x05"""
        self.spi.xfer3([CMD_THR + exit_idx] + list(struct.pack("<i", thr)))

    def send(self, img32):
        """img32: uint8 [32,32,3] RGB."""
        assert img32.shape == (32, 32, 3) and img32.dtype == np.uint8
        self.spi.xfer3(bytes([CMD_IMG]) + img32.tobytes())

    def classify(self, img32, timeout=0.1):
        seq0 = self.status()["seq"]
        t0 = time.perf_counter()
        self.send(img32)
        while True:
            st = self.status()
            if st["seq"] != seq0:
                st["latency_ms"] = (time.perf_counter() - t0) * 1e3
                st["fpga_ms"] = st["cycles"] / FPGA_HZ * 1e3
                return st
            if time.perf_counter() - t0 > timeout:
                raise TimeoutError("no result from FPGA")


def preprocess(bgr_or_rgb, is_bgr=True):
    import cv2
    h, w = bgr_or_rgb.shape[:2]
    s = min(h, w)
    crop = bgr_or_rgb[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    small = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    if is_bgr:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(small, dtype=np.uint8)


def run_images(acc, folder):
    import cv2
    files = sorted(f for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    n_ok = n_lab = 0
    lat, fpga, exits = [], [], [0, 0, 0]
    for f in files:
        img = preprocess(cv2.imread(f))
        r = acc.classify(img)
        lat.append(r["latency_ms"]); fpga.append(r["fpga_ms"]); exits[r["exit"]] += 1
        label = os.path.basename(os.path.dirname(f)).lower()
        mark = ""
        if label in CLASSES:
            n_lab += 1
            n_ok += CLASSES.index(label) == r["cls"]
            mark = "OK" if CLASSES.index(label) == r["cls"] else f"WRONG (true {label})"
        print(f"{os.path.basename(f):30s} -> {CLASSES[r['cls']]:5s} exit{r['exit']} fpga {r['fpga_ms']:.3f} ms "
              f"end-to-end {r['latency_ms']:.2f} ms {mark}")
    if files:
        print(f"\n{len(files)} images | FPGA compute mean {np.mean(fpga):.3f} ms | end-to-end mean {np.mean(lat):.2f} ms"
              f" | early exits {exits[1]}/{len(files)}")
    if n_lab:
        print(f"accuracy {n_ok}/{n_lab} = {100 * n_ok / n_lab:.1f}%")


def run_bench(acc, n):
    """Pipelined: keep both input banks busy, so throughput = max(SPI transfer, compute)."""
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, (8, 32, 32, 3), dtype=np.uint8)
    seq0 = acc.status()["seq"]
    sent = 0
    t0 = time.perf_counter()
    while sent < n:
        st = acc.status()
        done = (st["seq"] - seq0) & 0xFF
        if st["bank_full"] != 3 and sent - done < 2:
            acc.send(imgs[sent % 8]); sent += 1
    while ((acc.status()["seq"] - seq0) & 0xFF) != (n & 0xFF):
        pass
    dt = time.perf_counter() - t0
    print(f"{n} frames in {dt:.3f} s -> {n / dt:.1f} frames/s (incl. SPI + Python overhead)")


def run_camera(acc):
    import cv2
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.configure(cam.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"}))
    cam.start()
    fps_t, fps_n, fps = time.perf_counter(), 0, 0.0
    while True:
        frame = cam.capture_array()            # RGB888 in picamera2 is BGR order in memory
        r = acc.classify(preprocess(frame, is_bgr=True))
        fps_n += 1
        if time.perf_counter() - fps_t > 1:
            fps, fps_n, fps_t = fps_n / (time.perf_counter() - fps_t), 0, time.perf_counter()
        h, w = frame.shape[:2]
        s = min(h, w)
        cv2.rectangle(frame, ((w - s) // 2, (h - s) // 2), ((w + s) // 2, (h + s) // 2), (255, 255, 255), 2)
        color = (0, 220, 0) if r["exit"] == 1 else (0, 160, 255)
        cv2.putText(frame, CLASSES[r["cls"]].upper(), (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, color, 4)
        cv2.putText(frame, f"exit {r['exit']} ({'fast' if r['exit'] == 1 else 'deep'})  FPGA {r['fpga_ms']:.2f} ms",
                    (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"end-to-end {r['latency_ms']:.2f} ms   loop {fps:.0f} fps", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("ZERO7 CNN", frame)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--bench", type=int)
    ap.add_argument("--thr", type=int, nargs="*", default=[])
    ap.add_argument("--hz", type=int, default=25_000_000)
    args = ap.parse_args()
    acc = Zero7CNN(args.hz)
    for k, t in enumerate(args.thr[:3]):
        acc.set_thr(t, k)
    print("FPGA status:", acc.status())
    if args.images:
        run_images(acc, args.images)
    if args.bench:
        run_bench(acc, args.bench)
    if args.camera:
        run_camera(acc)


if __name__ == "__main__":
    main()
