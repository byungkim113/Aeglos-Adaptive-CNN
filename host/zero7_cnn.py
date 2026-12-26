#!/usr/bin/env python3
"""Raspberry Pi 5 host for the ZERO7 CNN accelerator.

  python3 zero7_cnn.py --images /path/to/folder      # classify image files (SD card); prints accuracy if
                                                     # files sit in cat/ dog/ deer/ horse/ subfolders
  python3 zero7_cnn.py --camera                      # live camera with on-screen overlay
  python3 zero7_cnn.py --bench 1000                  # throughput benchmark (pipelined, double-buffered)
  options: --mode adaptive|selective|accuracy|single|steady|capped|auto|four (four requires the candidate RTL and 25 MHz SPI)
           --thr T1 [T2 [T3]]  (early-exit margin thresholds, then the final head's retry threshold; omitted = keep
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
from modes import AUTO, CORE_MHZ, DISABLED, MODES, thresholds

CLASSES = ["cat", "dog", "deer", "horse"]
CMD_IMG, CMD_THR, CMD_STATUS = 0x01, 0x03, 0x00
STATUS_HZ = 5_000_000
FPGA_HZ = CORE_MHZ * 1e6
# Keep the Pi deployment independent of the Verilog source tree.
ADAPTIVE = (163932, 116272, 32209)


class Zero7CNN:
    def __init__(self, hz=25_000_000, bus=0, dev=0, spi=None):
        if spi is None:
            import spidev
            spi = spidev.SpiDev()
            spi.open(bus, dev)
        self.spi = spi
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
        """exit_idx 0/1/2 -> SPI commands 0x03/0x04/0x05; 3 -> 0x06, the load governor (0 = on, DISABLED = off)"""
        self.spi.xfer3([CMD_THR + exit_idx] + list(struct.pack("<i", thr)))

    def set_mode(self, mode):
        """Write all four slots, so leaving auto also turns the governor off."""
        for k, t in enumerate((thresholds(mode, ADAPTIVE) + [DISABLED])[:4]):
            self.set_thr(t, k)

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

    def classify_batch(self, images, timeout=1.0):
        """Overlap transfers and inference. Read every result before its slot is reused.

        Preprocess the batch first. The FPGA exposes only the latest result, so
        fail explicitly if the host is descheduled through two completions.
        """
        st = self.status()
        if st["busy"] or st["bank_full"] or st["overflow"]:
            raise RuntimeError("batch requires idle FPGA with no input overflow")
        seq, sent, results = st["seq"], 0, []
        last = time.perf_counter()
        while len(results) < len(images):
            if st["magic"] != 0xA5 or st["overflow"]:
                raise RuntimeError("SPI status corrupted or input overflow")
            if st["seq"] != seq:
                if ((st["seq"] - seq) & 0xFF) != 1 or len(results) == sent:
                    raise RuntimeError("missed FPGA result during batch")
                seq = st["seq"]
                results.append(st)
                last = time.perf_counter()
            if len(results) == len(images):
                break
            if time.perf_counter() - last > timeout:
                raise TimeoutError("no progress during batch")
            if sent < len(images) and sent - len(results) < 2 and st["bank_full"] != 3:
                self.send(images[sent])
                sent += 1
            st = self.status()
        return results


def preprocess(bgr_or_rgb, is_bgr=True):
    import cv2
    h, w = bgr_or_rgb.shape[:2]
    s = min(h, w)
    crop = bgr_or_rgb[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    small = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    if is_bgr:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(small, dtype=np.uint8)


def run_images(acc, folder, stream=False):
    import cv2
    files = sorted(f for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    n_ok = n_lab = 0
    lat, fpga, exits = [], [], [0] * 5
    inputs = []
    for f in files:
        img = cv2.imread(f)
        if img is not None:
            inputs.append((f, preprocess(img)))
    if not inputs:
        raise ValueError(f"No readable images in {folder}")
    start = time.perf_counter()
    if stream:
        rows = acc.classify_batch([image for _, image in inputs])
    else:
        rows = [acc.classify(image) for _, image in inputs]
    duration = time.perf_counter() - start
    for (f, _), r in zip(inputs, rows):
        if stream:
            fpga.append(r["cycles"] * 1000 / FPGA_HZ)
            timing = ""
        else:
            lat.append(r["latency_ms"])
            fpga.append(r["fpga_ms"])
            timing = f"round trip {lat[-1]:.2f} ms "
        exits[r["exit"]] += 1
        label = os.path.basename(os.path.dirname(f)).lower()
        mark = ""
        if label in CLASSES:
            n_lab += 1
            n_ok += CLASSES.index(label) == r["cls"]
            mark = "OK" if CLASSES.index(label) == r["cls"] else f"WRONG (true {label})"
        print(f"{os.path.basename(f):30s} -> {CLASSES[r['cls']]:5s} exit{r['exit']} fpga {fpga[-1]:.3f} ms "
              f"{timing}{mark}")
    print(f"\n{len(inputs)} images | FPGA compute mean {np.mean(fpga):.3f} ms | "
          f"{len(inputs)/duration:.1f} fps including SPI, excluding preprocessing"
          f" | exits taken {exits[1:4]} + {exits[4]} mirrored")
    if n_lab:
        print(f"accuracy {n_ok}/{n_lab} = {100 * n_ok / n_lab:.1f}%")


def run_bench(acc, n):
    """Pipelined: keep both input banks busy, so throughput = max(SPI transfer, compute)."""
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, (8, 32, 32, 3), dtype=np.uint8)
    seq = acc.status()["seq"]
    sent = done = 0
    t0 = time.perf_counter()
    last_progress = t0
    while done < n:
        st = acc.status()
        # Only two frames can be outstanding. Accumulate deltas across 8-bit wraps.
        if st["seq"] != seq:
            done += (st["seq"] - seq) & 0xFF
            seq = st["seq"]
            last_progress = time.perf_counter()
        if done > sent or st["overflow"]:
            raise RuntimeError("unexpected sequence or input overflow during benchmark")
        if time.perf_counter() - last_progress > 1:
            raise TimeoutError("no progress during benchmark")
        if sent < n and st["bank_full"] != 3 and sent - done < 2:
            acc.send(imgs[sent % 8]); sent += 1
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
        path = ("early", "early", "full", "full + mirror")[r["exit"] - 1]
        cv2.putText(frame, f"exit {r['exit']} ({path})  FPGA {r['fpga_ms']:.2f} ms",
                    (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"end-to-end {r['latency_ms']:.2f} ms   loop {fps:.0f} fps", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("ZERO7 CNN", frame)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--zoom", action="store_true", help="isolated Accuracy photos with selective 2x retry (Pillow)")
    ap.add_argument("--stream", action="store_true", help="pipeline a folder of images over SPI")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--bench", type=int)
    preset = ap.add_mutually_exclusive_group()
    preset.add_argument("--thr", type=int, nargs="+")
    preset.add_argument("--mode", choices=MODES + (AUTO, "single", "steady", "capped", "four"),
                        help="set all thresholds (four requires the four-level bitstream)")
    ap.add_argument("--hz", type=int, default=25_000_000)
    args = ap.parse_args()
    if args.zoom and (not args.images or args.mode not in (None, "accuracy") or args.thr or
                      args.stream or args.camera or args.bench is not None):
        ap.error("--zoom requires isolated --images and uses Accuracy mode")
    if args.mode == "four" and args.hz != 25_000_000:
        ap.error("--mode four assumes --hz 25000000")
    if args.stream and not args.images:
        ap.error("--stream requires --images")
    if args.thr and len(args.thr) > 3:
        ap.error("at most three thresholds supported")
    if args.bench is not None and args.bench < 1:
        ap.error("--bench must be positive")
    acc = Zero7CNN(args.hz)
    if args.zoom:
        from zoom import run_images as run_zoom
        return run_zoom(acc, args.images, CLASSES, FPGA_HZ)
    if args.mode:
        acc.set_mode(args.mode)
    for k, t in enumerate(args.thr or []):
        acc.set_thr(t, k)
    print("FPGA status:", acc.status())
    if args.images:
        run_images(acc, args.images, args.stream)
    if args.bench:
        run_bench(acc, args.bench)
    if args.camera:
        run_camera(acc)


if __name__ == "__main__":
    main()
