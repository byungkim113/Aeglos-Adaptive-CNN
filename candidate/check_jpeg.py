"""Secondary regression screen on the lossy tiles in docs/slider.html. Same photos as the old replay."""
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
    x,y = field.lab.jpeg_sheet()
    outputs = {}
    scores = {}
    for mode,path in [("released",field.BASE),("candidate",HERE/"params.json")]:
        p = golden.load(path)
        z = golden.logits_batch(p,x,bs=32)
        both = z[-1]+golden.logits_flip_final(p,x,bs=32)
        scores[mode] = z
        outputs[mode] = dict(single=field.stats(y,z[-1].argmax(1)),mirrored=field.stats(y,both.argmax(1)),
                             four=field.traffic(y,z,both))
        print(mode,outputs[mode]["mirrored"],flush=True)
    for k in (0,1):
        np.testing.assert_array_equal(scores["released"][k],scores["candidate"][k])
    outputs['scope'] = "Decoded JPEG tiles of previously used photos. Pixels differ from clean STL-10."
    field.OUT.mkdir(exist_ok=True,parents=True)
    (field.OUT/"jpeg.json").write_text(json.dumps(outputs,indent=2)+"\n")


if __name__ == "__main__":
    main()
