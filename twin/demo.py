"""Live demo on the RTL digital twin (no board needed).

  python twin/demo.py --camera                 # laptop webcam -> 32x32 -> RTL (Verilator) -> overlay
  python twin/demo.py --images DIR             # contest validation images (subfolders cat/dog/deer/horse => accuracy)
  options: --thr N (early-exit threshold, default from rtl/gen/cnn_cfg.vh), --mhz F (clock from Vivado timing report)

Every prediction and cycle count comes from clocking the actual cnn_core RTL; latency = cycles / f_clk.
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "twin"))
from twin import Twin, default_thr as twin_default_thr  # noqa: E402

CLASSES = ["cat", "dog", "deer", "horse"]


def _exit_layers():
    for line in open(os.path.join(ROOT, "rtl", "gen", "cnn_cfg.vh")):
        pass
    import re
    txt = open(os.path.join(ROOT, "rtl", "gen", "cnn_cfg.vh")).read()
    m = re.search(r"function \[2:0\] cfg_exit.*?endfunction", txt, re.S)
    return [int(l) for l, _ in re.findall(r"3'd(\d+): cfg_exit = \{1'b1, 2'd(\d+)\}", m.group(0))]


LAYER_OF_EXIT = _exit_layers()




def preprocess(bgr):
    h, w = bgr.shape[:2]
    s = min(h, w)
    crop = bgr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    small = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def overlay(frame, rgb32, r, mhz, fps):
    h, w = frame.shape[:2]
    s = min(h, w)
    cv2.rectangle(frame, ((w - s) // 2, (h - s) // 2), ((w + s) // 2, (h + s) // 2), (255, 255, 255), 1)
    thumb = cv2.resize(cv2.cvtColor(rgb32, cv2.COLOR_RGB2BGR), (128, 128), interpolation=cv2.INTER_NEAREST)
    frame[10:138, w - 138:w - 10] = thumb
    cv2.putText(frame, "32x32 input", (w - 138, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    nh = len(LAYER_OF_EXIT)
    fast = r["exit"] < nh
    col = [(60, 220, 60), (0, 220, 220), (0, 170, 255), (0, 120, 255)][min(r["exit"] - 1, 3) if fast else 3]
    lat_us = r["cycles"] / mhz
    cv2.putText(frame, CLASSES[r["cls"]].upper(), (16, 60), cv2.FONT_HERSHEY_DUPLEX, 2.0, col, 3)
    cv2.putText(frame, f"exit {r['exit']} of {nh} (after layer {LAYER_OF_EXIT[r['exit'] - 1] + 1})", (16, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    cv2.putText(frame, f"{r['cycles']:,} cycles = {lat_us:.0f} us @ {mhz:.0f} MHz  ({1e6 / lat_us:.0f} fps hw)",
                (16, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    z = np.array(r["z"][-1], dtype=float)
    p = np.exp((z - z.max()) / max(1.0, np.abs(z).max() / 8))
    p /= p.sum()
    for k, c in enumerate(CLASSES):
        y0 = 150 + 24 * k
        cv2.rectangle(frame, (16, y0), (16 + int(200 * p[k]), y0 + 16), col if k == r["cls"] else (150, 150, 150), -1)
        cv2.putText(frame, c, (224, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, "relative scores (not probabilities)", (16, 150 + 24 * 4 + 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (180, 180, 180), 1)
    cv2.putText(frame, f"RTL digital twin (Verilator, cycle-exact) | XC7S25 | demo loop {fps:.1f} fps",
                (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


def run_camera(tw, thr, mhz, cam_id):
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        sys.exit("no camera found")
    fps, n, t0 = 0.0, 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = preprocess(frame)
        r = tw.classify(rgb, thr)
        n += 1
        if time.time() - t0 > 1:
            fps, n, t0 = n / (time.time() - t0), 0, time.time()
        cv2.imshow("ZERO7 CNN - digital twin", overlay(frame, rgb, r, mhz, fps))
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break


def run_images(tw, folder, thr, mhz, show):
    files = sorted(f for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")))
    ok = lab = 0
    cyc, exits = [], [0] * 5
    conf = np.zeros((4, 4), int)
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        rgb = preprocess(img)
        r = tw.classify(rgb, thr)
        cyc.append(r["cycles"]); exits[r["exit"]] += 1
        label = os.path.basename(os.path.dirname(f)).lower()
        tag = ""
        if label in CLASSES:
            lab += 1; t = CLASSES.index(label); ok += t == r["cls"]; conf[t, r["cls"]] += 1
            tag = "OK" if t == r["cls"] else f"WRONG (is {label})"
        print(f"{os.path.relpath(f, folder):40s} {CLASSES[r['cls']]:5s} exit{r['exit']} "
              f"{r['cycles']:7d} cyc {r['cycles'] / mhz:7.1f} us  {tag}")
        if show:
            disp = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])))
            cv2.imshow("ZERO7 CNN - digital twin", overlay(disp, rgb, r, mhz, 0))
            if cv2.waitKey(300) & 0xFF in (27, ord("q")):
                break
    if cyc:
        m = np.mean(cyc)
        print(f"\n{len(cyc)} images | mean {m:,.0f} cycles = {m / mhz:.1f} us @ {mhz} MHz ({mhz * 1e6 / m:.0f} fps) | "
              f"exits taken {exits[1:len(LAYER_OF_EXIT) + 1]}")
    if lab:
        print(f"accuracy {ok}/{lab} = {100 * ok / lab:.1f}%\nconfusion (rows=true {CLASSES}):\n{conf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument("--images")
    ap.add_argument("--show", action="store_true", help="display each image with overlay (images mode)")
    ap.add_argument("--thr", type=int, default=None)
    ap.add_argument("--mhz", type=float, default=100.0)
    args = ap.parse_args()
    thr = twin_default_thr() if args.thr is None else [args.thr]
    tw = Twin()
    if args.images:
        run_images(tw, args.images, thr, args.mhz, args.show)
    if args.camera:
        run_camera(tw, thr, args.mhz, args.cam_id)


if __name__ == "__main__":
    main()
