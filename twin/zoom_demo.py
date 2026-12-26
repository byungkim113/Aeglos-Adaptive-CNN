"""Compare host zoom and traffic policies with two checkpoints on the same local photos."""
import argparse
import json
from pathlib import Path

from PIL import Image
import numpy as np

from contest import photos, png, traffic, CYC
import field
import golden
from zoom import RETRY_MARGIN, views

# Deliberately selected CC0 field examples showing successes and regressions. Never use these to estimate accuracy.
EXAMPLES = ("193014210", "41225833", "631163864", "209695610", "163154470",
            "130108730", "207217755", "269145964", "196878431", "36847052",
            "634211184", "118842732", "691259905", "716241253", "80915636",
            "31155583", "227039283", "259677946", "458099327", "30821218")


def examples():
    records = {r["photo"]:r for r in field.rows("test")}
    for key in EXAMPLES:
        r = records[key]
        yield "iNaturalist observation " + r["observation"],r["label"],next(field.originals([r]))


def analyze(samples):
    field.checked()
    pixels, frames, centers, labels = [], [], [], []
    for name,label,im in samples:
        normal, zoom = views(im)
        preview = im.copy()
        preview.thumbnail((420,330))
        frames.append(dict(name=name,label=label,source=png(preview),center=png(Image.fromarray(normal)),
                           zoom=png(Image.fromarray(zoom)) if zoom is not None else None))
        centers.append(len(pixels))
        labels.append(field.lab.CLASSES.index(label) if label else -1)
        pixels.append(normal)
        if zoom is not None:
            pixels.append(zoom)
    if not frames:
        raise ValueError("No readable photos")
    x = np.stack(pixels)
    loads = {}
    for label,path in (("released",field.BASE),("candidate",field.ARCHIVE/"params.json")):
        model = golden.load(path)
        heads = golden.logits_batch(model, x, bs=32)
        z = heads[-1] + golden.logits_flip_final(model, x, bs=32)
        scores = np.stack([v[centers] for v in (*heads, z)], axis=1)
        loads[label] = traffic(x[centers], np.asarray(labels), scores, include_busy=True)
        it = iter(z.tolist())
        for f, s in zip(frames, scores):
            f[label] = [next(it), next(it) if f["zoom"] else None]
            f.setdefault("scores", {})[label] = s.tolist()
    return dict(photos=frames, classes=field.lab.CLASSES, threshold=RETRY_MARGIN,
                cycles=CYC[-1], mhz=125, loads=loads, exitCycles=CYC)


def render(data):
    page = Path(__file__).with_name("zoom.html").read_text(encoding="utf8")
    return page.replace("/*INPUT*/",json.dumps(data,separators=(",",":")).replace("<","\\u003c"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images",type=Path)
    ap.add_argument("--out",type=Path,default=field.ROOT/"build/zoom.html")
    args = ap.parse_args()
    if args.out.suffix.lower()!=".html":
        ap.error("Choose an HTML output path")
    data = analyze(photos(args.images) if args.images else examples())
    data["sample"] = args.images is None
    args.out.write_text(render(data),encoding="utf8")
    print("Local page:",args.out,"with",len(data["photos"]),"photos. Contains previews.")
