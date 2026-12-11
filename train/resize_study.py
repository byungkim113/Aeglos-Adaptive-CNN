"""How much does the 96->32 downscale (filter, crop) change STL-10 accuracy? Golden integer model, adaptive + retry."""
import os, sys, json
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import golden
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_raw():
    import torchvision
    from eval_robust import STL_MAP as M
    ds = torchvision.datasets.STL10(root=os.path.join(ROOT, "data"), split="test", download=False)
    keep = np.isin(ds.labels, list(M))
    return ds.data[keep].transpose(0, 2, 3, 1), np.vectorize(M.get)(ds.labels[keep])


def down(im, method, crop):
    h = im.shape[0]; c = int(round(h * crop)); o = (h - c) // 2
    im = im[o:o + c, o:o + c]
    if method.startswith("cv_"):
        f = dict(area=cv2.INTER_AREA, linear=cv2.INTER_LINEAR, cubic=cv2.INTER_CUBIC, lanczos=cv2.INTER_LANCZOS4,
                 nearest=cv2.INTER_NEAREST)[method[3:]]
        return cv2.resize(im, (32, 32), interpolation=f)
    if method.startswith("pil_"):
        f = dict(bilinear=Image.BILINEAR, bicubic=Image.BICUBIC, lanczos=Image.LANCZOS, box=Image.BOX)[method[4:]]
        return np.asarray(Image.fromarray(im).resize((32, 32), f))
    if method == "area_sharp":   # area then mild unsharp mask
        s = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        b = cv2.GaussianBlur(s, (0, 0), 1.0)
        return np.clip(s + 0.5 * (s - b), 0, 255).astype(np.uint8)
    raise ValueError(method)


def main():
    p = golden.load(os.path.join(ROOT, "build", "params.json"))
    raw, y = load_raw()
    res = []
    for method in ["cv_area", "cv_linear", "cv_cubic", "cv_lanczos", "cv_nearest", "pil_bilinear", "pil_bicubic",
                   "pil_lanczos", "pil_box", "area_sharp"]:
        for crop in [1.0, 0.9, 0.8]:
            if method not in ("cv_area", "pil_bicubic", "area_sharp") and crop != 1.0:
                continue
            x = np.stack([down(im, method, crop) for im in raw]).astype(np.uint8)
            zs = golden.logits_batch(p, x); zf = golden.logits_flip_final(p, x)
            pr, ex = golden.cascade_retry(zs, zf, p["thr"], p["retry_thr"])
            r = dict(method=method, crop=crop, full=float((zs[-1].argmax(1) == y).mean()),
                     adaptive=float((pr == y).mean()), retried=float((ex == len(zs)).mean()))
            print(r, flush=True); res.append(r)
    json.dump(res, open(os.path.join(ROOT, "build", "resize_study.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
