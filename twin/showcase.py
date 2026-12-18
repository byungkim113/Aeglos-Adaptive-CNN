"""Build a self-contained local replay of actual RTL predictions."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

import cv2

from demo import CLASSES, image_inputs
from twin import CORE_MHZ, MODES, ROOT, Twin, mode_thr

BUILD = Path(ROOT) / "build"


def examples(folder):
    if folder:
        for name, _, rgb, label in image_inputs(folder):
            yield name, rgb, label if label in CLASSES else None
    else:
        sys.path.insert(0, str(Path(ROOT) / "train"))
        from eval_robust import load_stl4
        rgb, targets = load_stl4()
        for i in range(64):
            yield f"STL-10 · {i+1:02}", rgb[i], CLASSES[targets[i]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", help="use a local validation folder instead of the first 64 STL-4 photos")
    ap.add_argument("--out", type=Path, default=BUILD / "showcase.html")
    args = ap.parse_args()
    if args.out.suffix.lower() != ".html":
        ap.error("choose an .html output")
    scores = json.loads((BUILD / "verified_modes.json").read_text())
    spi = json.loads((BUILD / "verified_spi.json").read_text())
    presets = {name: mode_thr(name) for name in MODES}
    if (scores["params_sha256"] != hashlib.sha256((BUILD / "params.json").read_bytes()).hexdigest()
            or scores["thresholds"] != presets or scores["classes"] != CLASSES
            or scores["core_mhz"] != CORE_MHZ or spi["core_mhz"] != CORE_MHZ):
        sys.exit("Verification reports do not match the model or thresholds. Rebuild and verify first.")
    tw = Twin()
    rows = []
    for name, rgb, label in examples(args.images):
        ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError(f"Cannot encode {name}")
        predictions = {}
        for mode, thr in presets.items():
            result = tw.classify(rgb, thr)
            predictions[mode] = dict(cls=CLASSES[result["cls"]], exit=result["exit"],
                                     cycles=result["cycles"], margin=result["margin"])
        rows.append(dict(name=name, png=base64.b64encode(png).decode(), label=label, results=predictions))
    if not rows:
        sys.exit("No readable images")
    if not args.images:
        for mode in MODES:
            exits = [row["results"][mode]["exit"] for row in rows]
            if [exits.count(i) for i in range(1, 5)] != spi["modes"][mode]["exits"]:
                sys.exit(f"Replay differs from SPI exit counts for {mode}")
    data = dict(rows=rows, modes=MODES, mhz=CORE_MHZ, spi=spi["modes"],
                samples="Local folder" if args.images else "First 64 STL-10 test photos in the four classes",
                datasets={name: scores[key]["filtered"] for name, key in
                          [("STL-10", "stl_test"), ("CIFAR-10", "cifar_test")]})
    template = Path(__file__).with_name("showcase.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    args.out.write_text(template.replace("/*DATA*/", payload), encoding="utf-8")
    print(f"{len(rows)} images, {len(rows)*len(MODES)} RTL predictions saved to {args.out}")


if __name__ == "__main__":
    main()
