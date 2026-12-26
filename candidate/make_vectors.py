"""Regenerate the four CC0 SPI test inputs from the frozen field-photo cache."""
from pathlib import Path
import json
import sys
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "train"))
import field
import golden
from governor_study import CYC, FAST
from modes import thresholds, DISABLED


def main():
    config = field.checked()
    selected = [next(r for r in field.rows("test") if r["label"] == c)
                for c in ("horse", "cat", "dog", "deer")]
    photos = [field.views(im)[0] for im in field.originals(selected)]
    packed = "".join(f"{b:02x}{g:02x}{r:02x}\n" for x in photos for r, g, b in x.reshape(-1, 3))
    out = field.OUT / "power"
    out.mkdir(parents=True, exist_ok=True)
    (out / "images.hex").write_bytes(packed.encode("ascii"))
    model = golden.load(HERE / "params.json")
    vectors = dict(params=config["candidate"], observations=[r["observation"] for r in selected],
                   pixels=hashlib.sha256(packed.encode("ascii")).hexdigest(), modes={})
    for mode in ("single", "selective", "accuracy", "four"):
        words = (thresholds(mode, FAST) + [DISABLED])[:4]
        rows = []
        for i, x in enumerate(photos):
            # At 950/s the next three transfers trigger the layer 4 cap.
            # No transfer follows the fourth image, so allow a mirrored result.
            expected = words[:3] if mode != "four" else (
                [FAST[0], 0, DISABLED - 1] if i < 3 else [DISABLED, DISABLED, DISABLED - 1])
            r = golden.infer(model, x, thr=expected)
            rows.append([i+1, int(r['cls']), r['exit'], CYC[r['exit']-1], golden.margin(r["heads"][-1][1])])
        vectors["modes"][mode] = dict(words=words, period_ns=1052632 if mode == "four" else 0,
                                      results=rows)
    (out / "vectors.json").write_text(json.dumps(vectors, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
