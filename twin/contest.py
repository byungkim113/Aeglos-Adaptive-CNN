"""Classify an image folder and build a standalone comparison of traffic policies.

python twin/contest.py [--images DIR] [--fit center|pad] [--rtl] [--out build/contest.html]
Without --images, reuse the 64 PNGs in docs/replay.html. With --rtl, check every
mode and offered frame against a rebuilt Verilator twin before saving the page.
"""
import argparse
import base64
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps

from twin import ROOT, Twin, mode_thr
from check_traffic import PROFILES

sys.path.insert(0, str(Path(ROOT) / "train"))
import golden
from governor_study import CYC, FAST, HZ, POLICIES, SELECTIVE, simulate

ROOT = Path(ROOT)
CLASSES = ("cat", "dog", "deer", "horse")
MODES = ("four", "auto", "capped", "single", "selective", "accuracy")


def replay_rows():
    page = (ROOT / "docs/replay.html").read_text(encoding="utf8")
    return json.JSONDecoder().raw_decode(page.split("const data = ", 1)[1])[0]["rows"]


def photos(folder=None):
    if folder is None:
        for row in replay_rows():
            with Image.open(io.BytesIO(base64.b64decode(row["png"]))) as im:
                yield row["name"], row["label"], im.convert("RGB")
        return
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            continue
        label = path.parent.name.lower()
        try:
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
        except OSError as exc:
            print(f"Skipping {path.name} ({exc})", file=sys.stderr)
            continue
        yield path.relative_to(folder).as_posix(), label if label in CLASSES else None, rgb


def prepare(im, fit):
    if fit == "pad":
        small = ImageOps.pad(im, (32, 32), method=Image.Resampling.BOX, color=(128, 128, 128))
    else:
        w, h = im.size
        s = min(w, h)
        x, y = (w - s) // 2, (h - s) // 2
        small = im.crop((x, y, x + s, y + s)).resize((32, 32), Image.Resampling.BOX)
    return np.asarray(small)


def png(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def schedules(n, include_busy=False):
    for rate in (250, 800, 900, 950):
        yield str(rate), np.rint(np.arange(n) * HZ / rate).astype(np.int64)
    # Short blocks keep switching visible even on the 64-photo sample.
    for name, rate in (("bursts",250), ("busy",800)):
        if name == "busy" and not include_busy:
            continue
        gaps = HZ / np.where((np.arange(n) // 8) % 2 == 0, rate, 950)
        yield name, np.rint(np.cumsum(gaps) - gaps[0]).astype(np.int64)


def check_stream(out, start, exits, latency, scores):
    for i, row in enumerate(out):
        e = int(exits[i])
        if int(row[0]) != int(e > 0):
            raise ValueError(f"Frame {i + 1} drop mismatch")
        if e:
            z = scores[i, e - 1]
            expected = (int(z.argmax()), e, CYC[e - 1], golden.margin(z))
            wrong_logits = e >= 3 and not np.array_equal(row[8:12], z)
            if wrong_logits or tuple(row[[1, 2, 4, 5]]) != expected or abs(row[6] - start[i] - latency[i]) > 2:
                raise ValueError(f"Frame {i + 1} differs from the RTL. Check the twin build and timing.")


def analyze(samples, fit, twin=None):
    if not samples:
        raise ValueError("No readable photos")
    if tuple(mode_thr("auto")[:2]) != FAST[:2] or mode_thr("selective")[2] != SELECTIVE:
        raise ValueError("Recheck the timing model against the deployed thresholds")
    p = golden.load(ROOT / "build/params.json")
    x = np.stack([prepare(im, fit) for _, _, im in samples])
    y = np.array([CLASSES.index(label) if label else -1 for _, label, _ in samples])
    z = golden.logits_batch(p, x, bs=32)
    scores = np.stack([*z, z[-1] + golden.logits_flip_final(p, x, bs=32)], axis=1)
    frames = []
    for i, (name, label, im) in enumerate(samples):
        original = None
        if im.size != (32, 32):
            preview = im.copy()
            preview.thumbnail((480, 360))
            original = png(preview)
        frames.append(dict(name=name, label=label, original=original, png=png(Image.fromarray(x[i])),
                           scores=scores[i].tolist()))
    loads = traffic(x, y, scores, twin)
    return dict(photos=frames, loads=loads, cycles=CYC, mhz=HZ / 1e6, classes=CLASSES, fit=fit,
                threshold=FAST[1], rtl=twin is not None)


def traffic(x, y, scores, twin=None, include_busy=False):
    ordered = np.sort(scores[:, :3], axis=-1)
    margins = (ordered[:, :, -1] - ordered[:, :, -2]).T
    ok = scores.argmax(-1).T == y
    loads = {}
    labelled = int((y >= 0).sum())
    for rate, start in schedules(len(x), include_busy):
        results = {}
        for mode in MODES:
            trace = []
            policy = POLICIES[PROFILES.get(mode, mode)]
            hits, answered, _, _, _ = simulate(start, margins, ok, policy, trace)
            exits = np.zeros(len(start), int)
            latency = np.zeros(len(start), int)
            for i, e, t in trace:
                exits[i], latency[i] = e, t - start[i]
            if twin is not None:
                out = twin.stream(x, start, mode_thr(mode))
                check_stream(out, start, exits, latency, scores)
            ms = latency[exits > 0] * 1000 / HZ
            results[mode] = dict(exits=exits.tolist(), latency=latency.tolist(), labelled=labelled,
                                 correct=int(hits) if labelled else None, dropped=int(len(start) - answered),
                                 mean_ms=float(ms.mean()), p95_ms=float(np.percentile(ms, 95)))
        loads[rate] = results
    return loads


def render(data):
    template = Path(__file__).with_name("contest.html").read_text(encoding="utf8")
    return template.replace("/*DATA*/", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--fit", choices=("center", "pad"), default="center")
    ap.add_argument("--out", type=Path, default=ROOT / "build/contest.html")
    ap.add_argument("--rtl", action="store_true", help="check predictions and traffic against the rebuilt RTL twin")
    args = ap.parse_args()
    if args.out.suffix.lower() != ".html":
        ap.error("choose an .html output file")
    t0 = time.perf_counter()
    samples = list(photos(args.images))
    if not samples:
        ap.error("no readable photos")
    data = analyze(samples, args.fit, Twin() if args.rtl else None)
    args.out.write_text(render(data), encoding="utf8")
    print(f"{len(samples)} photos. Integer model and traffic replay at 125 MHz. RTL cross-check {data['rtl']}.")
    print("Traffic   Mode       Correct/labelled  Dropped  Mean ms  P95 ms")
    for rate, results in data["loads"].items():
        for mode, r in results.items():
            score = f"{r['correct']}/{r['labelled']}" if r["labelled"] else "unlabelled"
            print(f"{rate:9} {mode:10} {score:>16} {r['dropped']:8} {r['mean_ms']:8.3f} {r['p95_ms']:7.3f}")
    print(f"Local generation took {time.perf_counter() - t0:.2f} s. Open {args.out} offline.")


if __name__ == "__main__":
    main()
