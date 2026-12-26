"""Stress the frozen weights on lossy 32x32 inputs, independently of source-photo zoom."""
from pathlib import Path
import json
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"train"))
import field
import golden


def main():
    field.checked()
    rec = field.rows("test")
    x = np.stack([field.views(im)[0] for im in field.originals(rec)])
    y = np.array([field.lab.CLASSES.index(r["label"]) for r in rec])
    results = {}
    for case in ("motion", "jpeg", "dark", "shift", "wide_shift", "pad"):
        if case == "pad":
            inputs = np.stack([field.lab.prepare(im, "pad") for im in field.originals(rec)])
        elif case == "wide_shift":
            inputs = np.stack([field.lab.prepare(field.lab.perturb(im, case), "center")
                               for im in field.originals(rec)])
        else:
            inputs = field.lab.stress(x, case)
        results[case] = {}
        for model, path in (("released",field.BASE),("candidate",HERE/"params.json")):
            p = golden.load(path)
            z = golden.logits_batch(p,inputs,bs=32)[-1]+golden.logits_flip_final(p,inputs,bs=32)
            results[case][model] = field.stats(y,z.argmax(1))
            print(case, model, results[case][model]["correct"],flush=True)
    (field.OUT/"stress.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
