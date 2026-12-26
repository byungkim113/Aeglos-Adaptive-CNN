"""Train a separate late-layer candidate and compare it to the version in the Vivado archive.

python train/field.py fetch    # optional, only selected CC0 photos
python train/field.py fit      # PyTorch CPU, Pillow, NumPy
python train/field.py score    # NumPy integer model and Pillow, no torch dependency

All outputs go to build/revision. The committed split and candidate are never overwritten.
"""
import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import golden
import rehearse as lab
from zoom import RETRY_MARGIN, views

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "build/params.json"
ARCHIVE = ROOT / "candidate"
OUT = ROOT / "build/revision"
LATE = ("head", "tail")
CONDITIONS = ("original", "crop", "motion", "jpeg")


def rows(split):
    with (ARCHIVE / "photos.csv").open() as f:
        chosen = [r for r in csv.DictReader(f) if r["screen"] == "1"]
    for name in ("group", "observation", "photo", "sha256"):
        a, b = ({r[name] for r in chosen if r["split"] == k} for k in ("fit", "test"))
        if a & b:
            raise ValueError(f"Overlapping {name}")
    for r in chosen:
        prefix = f"https://inaturalist-open-data.s3.amazonaws.com/photos/{r['photo']}/medium."
        if not r["photo"].isdigit() or r["url"] not in {prefix+e for e in ("jpg","JPG","jpeg")}:
            raise ValueError("Unexpected photo URL")
    return [r for r in chosen if r["split"] == split]


def originals(records):
    for r in records:
        path = OUT / "cache" / (r['photo'] + ".jpg")
        if not path.is_file() or lab.digest(path.read_bytes()) != r["sha256"]:
            raise ValueError(f"Missing or changed photo {path.name}. Run the fetch command.")
        with Image.open(path) as im:
            yield ImageOps.exif_transpose(im).convert("RGB")


def fetch():
    import urllib.request
    import time
    cache = OUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for r in rows("fit") + rows("test"):
        path = cache / (r["photo"] + ".jpg")
        if path.exists() and lab.digest(path.read_bytes()) == r["sha256"]:
            continue
        req = urllib.request.Request(r["url"], headers={"User-Agent": "Aeglos-Photo-Check/1.0"})
        with urllib.request.urlopen(req, timeout=40) as res:
            blob = res.read(3_000_000)
        if lab.digest(blob) != r["sha256"]:
            raise ValueError(f"Unexpected contents for {r['photo']}")
        path.write_bytes(blob)
        time.sleep(.25)


def stats(y, pred):
    d = lab.metrics(y, pred)
    d["false_deer"] = int(((y != 2) & (pred == 2)).sum())
    d["missed_deer"] = int(((y == 2) & (pred != 2)).sum())
    return d


def conv(x, w, b, cfg):
    import torch
    from torch.nn import functional as F
    a = F.conv2d(x, w, b, padding=1).clamp(-golden.ACC_SAT, golden.ACC_SAT-1)
    scale = torch.tensor(cfg["M"], dtype=torch.double)[None,:,None,None] / (2 ** cfg['S'])
    # Do the multiply in double to keep the half-LSB decision exact.
    y = (a.double()*scale).clamp(0,255)
    y = (y + ((y+.5).floor()-y).detach()).float()
    return F.max_pool2d(y,2) if cfg['pool'] else y


def trunk(images, p):
    import torch
    features = []
    with torch.no_grad():
        for batch in range(0,len(images),32):
            x = torch.tensor(np.ascontiguousarray(images[batch:batch+32]),dtype=torch.float32).permute(0,3,1,2)
            for l in p["layers"][:4]:
                x = conv(x, torch.Tensor(l["w"]), torch.Tensor(l["b"]), l)
            features.append(x)
    return torch.cat(features)


class Tail:
    """Quantized residual updates with the first four layers and both early heads frozen."""
    def __init__(self, p, method="tail"):
        import torch
        self.config = p['layers'][4:]
        self.parts = self.config + [p['heads'][-1]]
        self.base = []
        self.delta = []
        for i, layer in enumerate(self.parts):
            for key in ('w','b'):
                x = torch.Tensor(layer[key])
                self.base.append(x)
                self.delta.append(torch.zeros_like(x, requires_grad=(method=="tail" or i==2)))

    def tensors(self):
        for i, (x, d) in enumerate(zip(self.base, self.delta)):
            # The bias registers are in accumulator units.
            units = (150 if i < 4 else 1300) if i%2 else (1 if i < 4 else 2)
            v = x + units*d.clamp(-6,6)
            if i%2 == 0:
                v = v.clamp(-127,127)
            yield v + (v.round()-v).detach()

    def __call__(self, feat):
        import torch.nn.functional as F
        a,b,c,d,w,u = self.tensors()
        x = conv(feat,a,b,self.config[0])
        x = conv(x,c,d,self.config[1])
        return F.linear(x.sum((2,3)),w,u)

    def export(self, p):
        out = copy.deepcopy(p)
        params = iter(self.tensors())
        for obj in out["layers"][4:]+[out['heads'][-1]]:
            for key in ("w","b"):
                obj[key] = next(params).detach().long().tolist()
        return out


def prepare_train(records):
    """Keep every crop, distortion and horizontal mirror in the original photographer's fold."""
    rng = np.random.default_rng(1752)
    center, crop = [], []
    for im in originals(records):
        center.append(views(im)[0])
        w,h = im.size
        s = int(rng.uniform(.68,.95)*min(w,h))
        x = round((w-s)*rng.uniform(.25,.75))
        y = round((h-s)*rng.uniform(.25,.75))
        crop.append(np.asarray(im.crop((x,y,x+s,y+s)).resize((32,32),Image.Resampling.BOX)))
    x = np.stack(center)
    a = np.stack([x,np.stack(crop),lab.stress(x,"motion"),lab.stress(x,"jpeg")],axis=1)
    return np.stack([a,a[:,:,:,::-1]], axis=2)


def tune(p, features, labels, method):
    import torch
    import torch.nn.functional as F
    m = Tail(p, method)
    params = [d for d in m.delta if d.requires_grad]
    optimizer = torch.optim.Adam(params,lr=.155 if method=="tail" else .35)
    # Weight classes equally. Keep four times as much weight on clean photos as on any one stress.
    w = len(labels)/(4*torch.bincount(labels).float())
    gen = torch.Generator().manual_seed(4327)
    for epoch in range(8):
        for ids in torch.randperm(len(labels),generator=gen).split(48):
            z = m(features[ids].reshape(-1,64,8,8)).reshape(-1,4,2,4).sum(2)
            ce = F.cross_entropy((z/90000).reshape(-1,4),labels[ids].repeat_interleave(4),
                                 weight=w,reduction="none").reshape(-1,4)
            loss = (ce*torch.Tensor([4,1,1,1])).sum(1).mean()/7
            loss = loss + .006*sum(d.square().mean() for d in params)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return m


def fit():
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p = json.loads(BASE.read_text())
    rec = rows("fit")
    y = torch.tensor([lab.CLASSES.index(r['label']) for r in rec])
    group = torch.tensor([int(r['group']) % 3 for r in rec])
    x = prepare_train(rec)
    print("Computing frozen features",x.shape,flush=True)
    f = trunk(x.reshape(-1,32,32,3),p).reshape(len(x),4,2,64,8,8)
    print("Three grouped validation folds",flush=True)
    counts = {}
    for method in ("original", *LATE):
        pred = torch.zeros(len(y),4,dtype=torch.int64)
        for i in range(3):
            mask = group==i
            model = Tail(p) if method=="original" else tune(p,f[~mask],y[~mask],method)
            with torch.no_grad():
                z = model(f[mask].reshape(-1,64,8,8)).reshape(-1,4,2,4).sum(2)
                pred[mask] = z.argmax(-1)
        counts[method] = (pred==y[:,None]).sum(0).tolist()
        print(method,counts[method],flush=True)
    winner = max(LATE, key=lambda k: 4*counts[k][0]+sum(counts[k][1:]))
    model = tune(p,f,y,winner).export(p)
    path = OUT/"params.json"
    path.write_text(json.dumps(model,separators=(",",":"))+"\n")
    record = dict(source=lab.sha(BASE), manifest=lab.sha(ARCHIVE/"photos.csv"),
                  candidate=lab.sha(path), groups=3, conditions=CONDITIONS, cv_counts=counts,
                  selected=winner, train_n=len(rec), zoom_margin=RETRY_MARGIN, torch=str(torch.__version__))
    (OUT/"fit.json").write_text(json.dumps(record,indent=2)+"\n")
    print("Candidate",winner,lab.sha(path),flush=True)


def margin(z):
    return np.diff(np.sort(z, axis=-1)[:, -2:], axis=1).ravel()


def choose(z, enlarged):
    # All field photos have at least 96 pixels on their shorter side.
    retry = margin(z) < RETRY_MARGIN
    pred = np.where(retry & (margin(enlarged) > margin(z)), enlarged.argmax(1), z.argmax(1))
    return pred, retry


def checked():
    record = json.loads((ARCHIVE/"fit.json").read_text())
    if (lab.sha(BASE), lab.sha(ARCHIVE/"params.json"), lab.sha(ARCHIVE/"photos.csv"), RETRY_MARGIN) != (
            record["source"],record["candidate"],record["manifest"],record["zoom_margin"]):
        raise ValueError("Evaluation files changed since the fit")
    return record


def paired(y, base, trial):
    return dict(fixed=int(((base!=y)&(trial==y)).sum()), regressed=int(((base==y)&(trial!=y)).sum()))


def traffic(y, outputs, both):
    from governor_study import arrivals, simulate, POLICIES
    margins = np.stack([margin(z) for z in outputs])
    ok = [z.argmax(1)==y for z in [*outputs,both]]
    report = {}
    for load,start in arrivals(len(y)):
        correct,answered,_,exits,_ = simulate(start,margins,ok,POLICIES["four"])
        report[load] = dict(correct=int(correct), dropped=int(len(y)-answered),exits=exits.tolist())
    return report


def score():
    record = checked()
    rec = rows('test')
    pixels = [views(im) for im in originals(rec)]
    x, zoom = [np.stack(a) for a in zip(*pixels)]
    y = np.asarray([lab.CLASSES.index(r["label"]) for r in rec])
    report = dict(fit=record,classes=lab.CLASSES,scope="NumPy integer inference and modeled core cycles")
    predictions = {}
    for name, path in (("released",BASE),("candidate",ARCHIVE/"params.json")):
        p = golden.load(path)
        z = golden.logits_batch(p,x,bs=32)
        both = z[-1]+golden.logits_flip_final(p,x,bs=32)
        enlarged = golden.logits_batch(p,zoom,bs=32)[-1]+golden.logits_flip_final(p,zoom,bs=32)
        np.savez(OUT/(name+".npz"),y=y,z=both,zoom=enlarged,single=z[-1],early1=z[0],early2=z[1])
        pred, run = choose(both,enlarged)
        predictions[name] = (both.argmax(1),pred)
        keys = {"standard":both.argmax(1), "selective_zoom":pred, "single":z[-1].argmax(1),
                "always_compare":np.where(margin(enlarged)>margin(both),enlarged.argmax(1),both.argmax(1))}
        data = {k:stats(y,v) for k,v in keys.items()}
        data.update(retries=int(run.sum()),mean_zoom_core_ms=2.26096*(1+float(run.mean())),
                    effects=paired(y,keys["standard"],pred),four=traffic(y,z,both))
        print(name,{k:v["correct"] for k,v in data.items() if k in keys},data['effects'],flush=True)
        report[name] = data
    a,b = predictions["released"]
    c,d = predictions["candidate"]
    report.update(weights=paired(y,a,c),combined=paired(y,a,d),weights_with_zoom=paired(y,b,d))
    (OUT/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("fit","fetch","score"))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.action=="fit":
        fit()
    elif args.action=="fetch":
        fetch()
    else:
        score()
