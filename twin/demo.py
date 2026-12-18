"""Live demo on the RTL digital twin (no board needed).

  python twin/demo.py --camera                 # laptop webcam -> 32x32 -> RTL (Verilator) -> overlay
  python twin/demo.py --images DIR             # contest validation images (subfolders cat/dog/deer/horse => accuracy)
  python twin/demo.py --images DIR --compare   # all modes on identical input pixels
  options: --mode adaptive|selective|accuracy, --thr T1 [T2 [T3]] (custom), --mhz F (core clock)

Every prediction and cycle count comes from clocking the actual cnn_core RTL; latency = cycles / f_clk.
"""
import argparse
import glob
import os
import re
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "twin"))
from twin import CORE_MHZ, MODES, Twin, mode_thr, num_heads  # noqa: E402

CLASSES = ["cat", "dog", "deer", "horse"]


def _exit_layers():
    with open(os.path.join(ROOT, "rtl", "gen", "cnn_cfg.vh")) as f:
        pairs = re.findall(r"\d+'d(\d+): cfg_exit = \{1'b1, 2'd(\d+)\}", f.read())
    layers = {int(head): int(layer) + 1 for layer, head in pairs}
    return [layers[h] for h in range(num_heads())]


LAYER_OF_EXIT = _exit_layers()


def exit_label(exit_id):
    if exit_id == len(LAYER_OF_EXIT) + 1:
        return f"exit {exit_id} / layer {LAYER_OF_EXIT[-1]} + mirror"
    return f"exit {exit_id} / layer {LAYER_OF_EXIT[exit_id - 1]}"


def preprocess(bgr):
    h, w = bgr.shape[:2]
    s = min(h, w)
    crop = bgr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    small = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def overlay(frame, rgb32, r, mhz, fps, mode):
    h, w = frame.shape[:2]
    if w < 640 or h < 320:
        scale = max(640 / w, 320 / h)
        frame = cv2.resize(frame, None, fx=scale, fy=scale)
        h, w = frame.shape[:2]
    s = min(h, w)
    cv2.rectangle(frame, ((w - s) // 2, (h - s) // 2), ((w + s) // 2, (h + s) // 2), (255, 255, 255), 1)
    thumb = cv2.resize(cv2.cvtColor(rgb32, cv2.COLOR_RGB2BGR), (128, 128), interpolation=cv2.INTER_NEAREST)
    frame[10:138, w - 138:w - 10] = thumb
    cv2.putText(frame, "32x32 input", (w - 138, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    col = [(60, 220, 60), (0, 220, 220), (0, 170, 255), (0, 120, 255)][min(r["exit"] - 1, 3)]
    lat_us = r["cycles"] / mhz
    cv2.putText(frame, CLASSES[r["cls"]].upper(), (16, 60), cv2.FONT_HERSHEY_DUPLEX, 2.0, col, 3)
    cv2.putText(frame, f"{mode.upper()}   {exit_label(r['exit'])}", (16, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    cv2.putText(frame, f"{r['cycles']:,} cycles = {lat_us:.0f} us @ {mhz:.0f} MHz",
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
    footer = "XC7S25 RTL simulation"
    if fps is not None:
        footer += f"  |  demo {fps:.1f} fps  |  M switches mode  |  Q quits"
    cv2.rectangle(frame, (0, h - 35), (w, h), (24, 24, 24), -1)
    cv2.putText(frame, footer,
                (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


def run_camera(tw, thr, mhz, cam_id, mode):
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
        cv2.imshow("ZERO7 CNN - digital twin", overlay(frame, rgb, r, mhz, fps, mode))
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key in (ord("m"), ord("M")):
            mode = MODES[(MODES.index(mode) + 1) % len(MODES)] if mode in MODES else MODES[0]
            thr = mode_thr(mode)
    cap.release()
    cv2.destroyAllWindows()


def image_inputs(folder):
    files = sorted(f for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")))
    for f in files:
        img = cv2.imread(f)
        if img is not None:
            label = os.path.basename(os.path.dirname(f)).lower()
            yield os.path.relpath(f, folder), img, preprocess(img), label


def compare_images(tw, folder, mhz):
    adaptive, selective, accuracy = [mode_thr(mode) for mode in MODES]
    cycles = []
    labelled = correct = fixed = lost = changed = middle_correct = 0
    for name, _, rgb, label in image_inputs(folder):
        a = tw.classify(rgb, adaptive)
        s = tw.classify(rgb, selective)
        b = tw.classify(rgb, accuracy)
        cycles.append((a["cycles"], s["cycles"], b["cycles"]))
        before, after = CLASSES[a["cls"]], CLASSES[b["cls"]]
        changed += before != after
        tag = ""
        if label in CLASSES:
            labelled += 1
            correct += before == label
            middle_correct += CLASSES[s["cls"]] == label
            if before != after and after == label:
                fixed += 1
                tag = "corrected"
            elif before != after and before == label:
                lost += 1
                tag = "regressed"
            else:
                tag = f"true {label}"
        print(f"{name:36s} adaptive {before:5s} {a['cycles']/mhz:7.1f} us  "
              f"selective {CLASSES[s['cls']]:5s} {s['cycles']/mhz:7.1f} us  "
              f"accuracy {after:5s} {b['cycles']/mhz:7.1f} us  {tag}")
    if not cycles:
        sys.exit(f"No readable images in {folder}")
    a_ms, s_ms, b_ms = np.mean(cycles, axis=0) / (1000 * mhz)
    print(f"\n{len(cycles)} images | {changed} predictions changed from adaptive to accuracy | mean compute @ {mhz:g} MHz "
          f"adaptive {a_ms:.3f} ms, selective {s_ms:.3f} ms, accuracy {b_ms:.3f} ms")
    if labelled:
        print(f"Adaptive {correct}/{labelled} ({correct / labelled:.2%}) | "
              f"selective {middle_correct}/{labelled} ({middle_correct / labelled:.2%}) | "
              f"accuracy mode {correct + fixed - lost}/{labelled} ({(correct + fixed - lost) / labelled:.2%}) "
              f"| {fixed} corrected, {lost} regressed from adaptive to accuracy")


def run_images(tw, folder, thr, mhz, show, mode):
    ok = lab = 0
    cyc, exits = [], [0] * (len(LAYER_OF_EXIT) + 2)
    conf = np.zeros((4, 4), int)
    for name, img, rgb, label in image_inputs(folder):
        r = tw.classify(rgb, thr)
        cyc.append(r["cycles"]); exits[r["exit"]] += 1
        tag = ""
        if label in CLASSES:
            lab += 1; t = CLASSES.index(label); ok += t == r["cls"]; conf[t, r["cls"]] += 1
            tag = "OK" if t == r["cls"] else f"WRONG (is {label})"
        print(f"{name:40s} {CLASSES[r['cls']]:5s} exit{r['exit']} "
              f"{r['cycles']:7d} cyc {r['cycles'] / mhz:7.1f} us  {tag}")
        if show:
            cv2.imshow("ZERO7 CNN - digital twin", overlay(img, rgb, r, mhz, None, mode))
            if cv2.waitKey(300) & 0xFF in (27, ord("q")):
                break
    if cyc:
        m = np.mean(cyc)
        print(f"\n{len(cyc)} images | mean {m:,.0f} cycles = {m / mhz:.1f} us @ {mhz} MHz ({mhz * 1e6 / m:.0f} fps) | "
              f"exits taken {exits[1:-1]} + {exits[-1]} mirrored")
    if lab:
        print(f"accuracy {ok}/{lab} = {100 * ok / lab:.1f}%\nconfusion (rows=true {CLASSES}):\n{conf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument("--images")
    ap.add_argument("--show", action="store_true", help="display each image with overlay (images mode)")
    preset = ap.add_mutually_exclusive_group()
    preset.add_argument("--compare", action="store_true", help="compare modes on one image folder in the terminal")
    preset.add_argument("--mode", choices=MODES, default="adaptive")
    preset.add_argument("--thr", type=int, nargs="+", help="custom thresholds, omitted slots disabled")
    ap.add_argument("--mhz", type=float, default=CORE_MHZ)
    args = ap.parse_args()
    if not (args.images or args.camera):
        ap.error("choose --images DIR or --camera")
    if args.mhz <= 0 or not np.isfinite(args.mhz):
        ap.error("--mhz must be finite and positive")
    if args.compare:
        if args.camera or args.show:
            ap.error("--compare requires --images DIR without --camera or --show")
        return compare_images(Twin(), args.images, args.mhz)
    if args.thr and len(args.thr) > len(LAYER_OF_EXIT):
        ap.error("too many thresholds")
    thr = args.thr or mode_thr(args.mode)
    mode = "custom" if args.thr else args.mode
    print(f"Mode: {mode} | thresholds {thr}")
    tw = Twin()
    if args.images:
        run_images(tw, args.images, thr, args.mhz, args.show, mode)
    if args.camera:
        run_camera(tw, thr, args.mhz, args.cam_id, mode)


if __name__ == "__main__":
    main()
