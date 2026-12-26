"""Sanity check against the 64 lossless STL-10 inputs embedded in the earlier RTL replay."""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "train"))
import field
import golden
from contest import photos, replay_rows, mode_thr, CYC


def main():
    field.checked()
    originals = replay_rows()
    _, labels, images = zip(*photos())
    x = np.stack([np.asarray(img) for img in images])
    y = np.array([field.lab.CLASSES.index(c) for c in labels])
    out = {"scope": "First 64 four-class STL-10 test images from docs/replay.html. Previously used, unfiltered."}
    for name, path in (("released", field.BASE), ("candidate", HERE / "params.json")):
        model = golden.load(path)
        z = golden.logits_batch(model, x, bs=32)
        flip = golden.logits_flip_final(model, x, bs=32)
        choices = z + [z[-1] + flip]
        out[name] = {}
        for mode in ("adaptive", "selective", "accuracy", "single"):
            thr = mode_thr(mode)
            pred, ex = golden.cascade_retry(z, flip, thr, golden.retry_thr(thr, len(z)))
            if name == "released" and mode != "single":
                for i, code in enumerate(ex):
                    got = dict(cls=field.lab.CLASSES[pred[i]], exit=code+1, cycles=CYC[code],
                               margin=golden.margin(choices[code][i]))
                    if got != originals[i]["results"][mode]:
                        raise ValueError((mode, i, got, originals[i]["results"][mode]))
            out[name][mode] = field.stats(y, pred)
            print(name, mode, int((pred == y).sum()), "/", len(y))
    field.OUT.mkdir(parents=True, exist_ok=True)
    (field.OUT / "replay.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
