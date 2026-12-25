"""Frozen-trunk experiment on public CC0 photos. Produces separate, unbuilt model files.

From the project root, run python train/rehearse.py fit, then python train/rehearse.py score.
Use python train/rehearse.py fetch to populate the cache explicitly. No other mode uses the network.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

import golden

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "twin"))
from contest import CLASSES, prepare
from robustness import perturb

MODEL = ROOT / "build/params.json"
INDEX = ROOT / "docs/rehearsal_photos.csv"
OUT = ROOT / "build/rehearsal"
VIEWS = ("center", "motion", "jpeg")
LAMBDAS = (0.5, 0.1, 0.03, 0.01)
STANDARD = [76303] * 4
PAIR = [120000, 120000, 76303, 76303]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(rows):
    for key in ("observation", "photo", "sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Repeated {key}")
    for split, year in (("development", "2024"), ("rehearsal", "2025")):
        for label in CLASSES:
            part = [r for r in rows if (r["split"], r["year"], r["label"]) == (split, year, label)]
            if len(part) != 32:
                raise ValueError(f"Expected 32 {label} photos in {split}")
    for r in rows:
        prefix = f"https://inaturalist-open-data.s3.amazonaws.com/photos/{r['photo']}/medium."
        if not r["photo"].isdigit() or r["url"] not in (prefix + "jpg", prefix + "jpeg", prefix + "JPG"):
            raise ValueError(f"Unexpected photo URL for {r['photo']}")
    if len(rows) != 256:
        raise ValueError("Unexpected extra rows")


def manifest():
    with INDEX.open() as source:
        rows = list(csv.DictReader(source))
    validate(rows)
    return rows


def image_path(row):
    return OUT / "cache" / (row["photo"] + ".jpg")


def fetch(rows):
    import urllib.request
    import time
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    for r in rows:
        path = image_path(r)
        if path.exists() and digest(path.read_bytes()) == r["sha256"]:
            continue
        req = urllib.request.Request(r["url"], headers={"User-Agent": "Aeglos-Photo-Check/1.0"})
        with urllib.request.urlopen(req, timeout=45) as response:
            data = response.read(3_000_000)
        if digest(data) != r["sha256"]:
            raise ValueError(f"Content changed for photo {r['photo']}")
        path.write_bytes(data)
        time.sleep(.25)


def visible_rows(rows, split):
    return [r for r in rows if r["split"] == split and r["visible"] == "1"]


def originals(rows):
    for r in rows:
        path = image_path(r)
        if not path.is_file() or digest(path.read_bytes()) != r["sha256"]:
            raise ValueError(f"Missing or changed photo {r['photo']}. See the fetch command.")
        with Image.open(path) as im:
            yield ImageOps.exif_transpose(im).convert("RGB")


def images(rows):
    return (prepare(im, "center") for im in originals(rows))


def scenes(rows):
    """Apply each perturbation before resizing, unlike the reduced-image head study."""
    from robustness import evaluate
    fields = ["split", "condition", "fit", "n", "correct", "cat_dog_errors", "fixed", "regressed"]
    writer = csv.DictWriter(sys.stdout, fields, lineterminator="\n")
    writer.writeheader()
    for split in ("development", "rehearsal"):
        selected = visible_rows(rows, split)
        samples = [(r["photo"], r["label"], im) for r, im in zip(selected, originals(selected))]
        for result in evaluate(samples):
            writer.writerow(dict(split=split, **result))
            sys.stdout.flush()


def features(p, x):
    result = []
    for first in range(0, len(x), 32):
        f = np.asarray(x[first:first+32], np.int64).transpose(0, 3, 1, 2)
        for layer in p["layers"]:
            f = golden.conv_layer_batch(f, layer)
        result.append(golden.pool_feat(f, 1))
    return np.concatenate(result)


def stress(x, kind):
    return np.stack([np.asarray(perturb(Image.fromarray(im), kind)) for im in x])


def deblur(x):
    """Regularized inverse of a known five-pixel horizontal exposure, with replicated edges."""
    a = np.eye(32)
    box = np.stack([np.mean(a[np.clip(i + np.arange(-2, 3), 0, 31)], axis=0) for i in range(32)])
    diff = np.diff(a, axis=0)
    def gram(m):
        return np.einsum("ki,kj->ij", m, m)
    kernel = np.linalg.solve(gram(box) + .002 * gram(diff), box.T)
    return np.clip(np.rint(np.einsum("ij,nhjc->nhic", kernel, x)), 0, 255).astype(np.uint8)


def logits(f, h, views=1):
    return f @ h["w"].T + views * h["b"]


def fit(h, sums, y, penalty):
    """Train an L2-regularized correction to the existing four-class head, then requantize."""
    labels = np.tile(y, len(sums))
    data = sums.reshape(len(labels), -1)
    # Weight the four classes equally. Split by original photo before constructing labels.
    weights = 1.0 / np.bincount(labels)[labels]
    weights /= weights.sum()
    x = np.column_stack([data / 2048, np.ones(len(data))])
    delta = np.zeros((x.shape[1], 4))
    base = logits(data, h, 2) / 90000
    target = np.eye(4)[labels]
    step = 1.0 / (0.5 * np.sum(weights * (x*x).sum(1)) + penalty)
    for _ in range(300):
        scores = base + np.einsum("ni,ik->nk", x, delta)
        v = np.exp(scores - scores.max(1, keepdims=True))
        err = v / v.sum(1, keepdims=True) - target
        grad = np.einsum("ni,nk,n->ik", x, err, weights)
        delta -= step * (grad + penalty * delta)
    w = np.clip(h["w"] + np.rint(delta[:-1].T * (90000 / 2048)), -127, 127).astype(np.int64)
    b = h["b"] + np.rint(delta[-1] * 45000).astype(np.int64)
    if np.max(np.abs(b)) >= 2**31:
        raise OverflowError("Head bias out of range")
    return dict(h, w=w, b=b)


def folds(y):
    group = np.zeros(len(y), int)
    for label in range(4):
        mask = y == label
        group[mask] = np.arange(mask.sum()) % 4
    return group


def metrics(y, pred):
    conf = np.bincount(y * 4 + pred, minlength=16).reshape(4, 4)
    return dict(n=len(y), correct=int(conf.trace()), cat_dog_swaps=int(conf[0, 1] + conf[1, 0]),
                confusion=conf.tolist())


def retry(first, both, thresholds):
    pred = first.argmax(1)
    ordered = np.sort(first, axis=1)
    again = (ordered[:, -1] - ordered[:, -2]) < np.array(thresholds)[pred]
    return np.where(again, both.argmax(1), pred), again


def select(head, f, y):
    """Stratified out-of-fold correctness, split before combining the three conditions."""
    group = folds(y)
    scores = []
    for penalty in LAMBDAS:
        pred = np.zeros(f.shape[:2], int)
        for k in range(4):
            learned = fit(head, f[:, group != k], y[group != k], penalty)
            pred[:, group == k] = logits(f[:, group == k], learned, 2).argmax(-1)
        scores.append(dict(penalty=penalty, correct=(pred == y).sum(1).tolist()))
    # Prefer stronger regularization in a tie.
    best = max(scores, key=lambda r: sum(r["correct"]))
    return best["penalty"], scores


def sha(path):
    return digest(path.read_bytes().replace(b"\r\n", b"\n"))


def seal(directory, head, penalty, scores):
    model = json.loads(MODEL.read_text())
    model["heads"][-1].update(w=head["w"].tolist(), b=head["b"].tolist())
    path = directory / "candidate.json"
    path.write_text(json.dumps(model, separators=(",", ":")) + "\n")
    lock = dict(model=sha(MODEL), index=sha(INDEX), candidate=sha(path), penalty=penalty,
                conditions=list(VIEWS), cv=scores, thresholds=PAIR)
    (directory / "selection.json").write_text(json.dumps(lock, indent=2) + "\n")


def candidate(directory):
    lock = json.loads((directory / "selection.json").read_text())
    path = directory / "candidate.json"
    if (sha(MODEL), sha(INDEX), sha(path), PAIR) != (lock["model"], lock["index"], lock["candidate"],
                                                      lock["thresholds"]):
        raise ValueError("Model, selection or photo list changed after fitting")
    return golden.load(path)


def compare(pair, old, new, y):
    f, fm = pair
    both = logits(f + fm, old, 2)
    baseline = both.argmax(1)
    changed = logits(f + fm, new, 2).argmax(1)
    out = dict(baseline=metrics(y, baseline), candidate=metrics(y, changed),
               fixed=int(((baseline != y) & (changed == y)).sum()),
               regressed=int(((baseline == y) & (changed != y)).sum()))
    for name, thresholds in (("selective", STANDARD), ("class_specific", PAIR)):
        pred, again = retry(logits(f, old), both, thresholds)
        out[name] = dict(metrics(y, pred), retries=int(again.sum()))
    return out


def batch(p, x, kind):
    if kind == "restored":
        x = deblur(stress(x, "motion"))
    elif kind != "center":
        x = stress(x, kind)
    return features(p, x), features(p, x[:, :, ::-1])


def train_head(p, x, y):
    h = p["heads"][-1]
    f = np.stack([sum(batch(p, x, kind)) for kind in VIEWS])
    penalty, scores = select(h, f, y)
    learned = fit(h, f, y, penalty)
    seal(OUT, learned, penalty, scores)
    print("Development set", len(y), "photos. Baseline counts", (logits(f, h, 2).argmax(-1) == y).sum(1))
    print("Out-of-fold counts", scores, "chosen penalty", penalty)
    print("Saved experimental parameters separately in", OUT)


def replay(x, labels):
    """Run the deployed model with no labels, then score each returned exit in input order."""
    from contest import analyze
    samples = [(str(i), None, Image.fromarray(a)) for i, a in enumerate(x)]
    demo = analyze(samples, "center")
    pred = np.asarray([p["scores"] for p in demo["photos"]]).argmax(-1)
    summary = {}
    for rate, modes in demo["loads"].items():
        summary[rate] = {}
        for mode, data in modes.items():
            exits = np.array(data["exits"])
            i = np.flatnonzero(exits)
            correct = (pred[i, exits[i] - 1] == np.asarray(labels)[i]).sum()
            summary[rate][mode] = dict(offered=len(x), correct=int(correct), dropped=data["dropped"])
    return summary


def score(p, new, x, y, visible):
    results = {"selection": json.loads((OUT / "selection.json").read_text()),
               "classes": CLASSES, "scope": "Integer model. The candidate is not synthesized.",
               "all": {}, "visible": {}, "replay": replay(x, y)}
    for kind in (*VIEWS, "restored"):
        f, fm = batch(p, x, kind)
        for subset, keep in (("all", np.ones(len(x), bool)), ("visible", visible)):
            r = compare((f[keep], fm[keep]), p["heads"][-1], new["heads"][-1], y[keep])
            results[subset][kind] = r
            print(subset, kind, len(y[keep]), "baseline", r["baseline"]["correct"], "candidate",
                  r["candidate"]["correct"], "fixed", r["fixed"], "regressed", r["regressed"], flush=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")


def archived():
    # Load the exact alternative even on platforms that round a fit differently.
    study = json.loads((ROOT / "docs/photo_study.json").read_text())
    if study["selection"]["model"] != sha(MODEL):
        raise ValueError("The baseline parameters have changed")
    p = json.loads(MODEL.read_text())
    h = study["head"]
    p["heads"][-1] = h
    raw = (json.dumps(p, separators=(",", ":")) + "\n").encode()
    if digest(raw) != study["selection"]["candidate"]:
        raise ValueError("Incorrect archived weights")
    return dict(h, w=np.asarray(h["w"], np.int64), b=np.asarray(h["b"], np.int64))


def predict(x, head):
    p = golden.load(MODEL)
    f, fm = batch(p, x, "center")
    return np.stack([logits(f + fm, h, 2).argmax(1) for h in (p["heads"][-1], head)], axis=1)


def compare_folder(folder, restore):
    from contest import photos
    # Retain only the reduced inputs, even if the source photos are large.
    samples = [(name, label, prepare(im, "center")) for name, label, im in photos(folder)]
    if not samples:
        raise ValueError("No readable images")
    x = np.stack([pixels for _, _, pixels in samples])
    if restore:
        x = deblur(x)
    result = predict(x, archived())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["photo", "baseline_mirrored", "experimental_mirrored", "label"])
    for (name, label, _), (a, b) in zip(samples, result):
        writer.writerow([name, CLASSES[a], CLASSES[b], label or ""])


def jpeg_sheet():
    """Decode the existing lossy contact sheet. Its pixels differ from the original STL images."""
    import base64
    import io
    import re
    page = (ROOT / "docs/slider.html").read_text(encoding="utf8")
    data = json.JSONDecoder().raw_decode(page.split("const D = ", 1)[1])[0]
    encoded = re.search("data:image/jpeg;base64,([a-zA-Z0-9+/=]+)", page)[1]
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as im:
        a = np.asarray(im.convert("RGB"))
    x = a.reshape(-1, 32, data["cols"], 32, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 32, 32, 3)
    y = np.asarray(data["photos"]) >> 8 & 3
    return x[:len(y)], y


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("fetch", "fit", "score", "compare", "jpeg", "scenes"))
    ap.add_argument("--images", type=Path, help="folder of photos for compare")
    ap.add_argument("--deblur", action="store_true", help="only for known five-pixel horizontal exposure")
    args = ap.parse_args()
    if args.action == "compare":
        if not args.images:
            ap.error("compare requires --images DIR")
        compare_folder(args.images, args.deblur)
        return
    if args.images or args.deblur:
        ap.error("--images and --deblur apply only to compare")
    if args.action == "jpeg":
        x, y = jpeg_sheet()
        p = golden.load(MODEL)
        for kind in ("center", "motion"):
            pair = batch(p, x, kind)
            print(kind, json.dumps(compare(pair, p["heads"][-1], archived(), y)), flush=True)
        return
    rows = manifest()
    if args.action == "scenes":
        scenes(rows)
        return
    if args.action == "fetch":
        fetch(rows)
        return
    p = golden.load(MODEL)
    if args.action == "fit":
        dev = visible_rows(rows, "development")
        train_head(p, np.stack(list(images(dev))), np.array([CLASSES.index(r["label"]) for r in dev]))
    else:
        frozen = candidate(OUT)
        test = [r for r in rows if r["split"] == "rehearsal"]
        score(p, frozen, np.stack(list(images(test))), np.array([CLASSES.index(r["label"]) for r in test]),
              np.array([r["visible"] == "1" for r in test]))


if __name__ == "__main__":
    main()
