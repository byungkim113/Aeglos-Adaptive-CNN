"""Check the slider page's timing model (slider_sim.js) against the real RTL under moving traffic.

A random sequence of slider positions and bursts drives both. Every answer, exit, drop and answer time must match.
usage: python twin/verify_slider.py [--n 3116] [--seeds 4]
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from slider import photos
from twin import DISABLED, Twin, mode_thr

TX = 3073 * 40 + 45
MODES = {"auto": mode_thr("auto"), "fast": mode_thr("adaptive")[:2] + [DISABLED], "careful": mode_thr("accuracy")}
NODE = """
const fs = require('fs'), {Chip, classAt} = require(process.argv[1]);
const {jobs, codes} = JSON.parse(fs.readFileSync(process.argv[2]));
console.log(JSON.stringify(jobs.map(({mode, start}) => {
  const out = start.map(() => [0, 0, 0, 0]), chip = new Chip(mode, codes);
  let k = 0;
  // Step in uneven slices, as the page does between animation frames.
  for (let t = 0, i = 0; t < start.at(-1) + 4e6; t += 1 + (i++ * 7919 % 2100000)) {
    while (k < start.length && start[k] <= t) { chip.arrive(k, start[k]); k++; }
    chip.run(t, (f, exit, at) => { out[f.id] = [1, classAt(codes[f.id], exit), exit, at]; }, () => {});
  }
  return out;
})));
"""


def traffic(n, seed):
    rng = np.random.default_rng(seed)
    gaps = []
    while len(gaps) < n:
        gaps += [125e6 / (rng.integers(25, 96) * 10)] * int(rng.integers(3, 120))
    return np.round(np.cumsum(gaps[:n])).astype(np.int64)


def rtl(job):
    mode, start, x = job
    return Twin().stream(x, start, MODES[mode], TX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3116)
    ap.add_argument("--seeds", type=int, default=4)
    args = ap.parse_args()
    x, code = photos()
    x, code = x[:args.n], code[:args.n]
    jobs = [(mode, traffic(len(x), seed)) for seed in range(args.seeds) for mode in MODES]
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "jobs.json"
        f.write_text(json.dumps(dict(codes=code.tolist(), jobs=[dict(mode=m, start=s.tolist()) for m, s in jobs])))
        sim = Path(__file__).with_name("slider_sim.js")
        js = json.loads(subprocess.run(["node", "-e", NODE, str(sim), str(f)], check=True, capture_output=True).stdout)
    with multiprocessing.Pool(6) as pool:
        outs = pool.map(rtl, [(m, s, x) for m, s in jobs], 1)
    seen = set()
    for (mode, _), page, out in zip(jobs, js, outs):
        page = np.array(page)
        done = out[:, 0] == 1
        bad = page[:, 0] != out[:, 0]
        bad |= done & ((page[:, 1] != out[:, 1]) | (page[:, 2] != out[:, 2]) | (np.abs(page[:, 3] - out[:, 6]) > 2))
        print(f"{mode:8s} answered {done.sum()}  dropped {(~done).sum()}  mismatches {bad.sum()}", flush=True)
        assert not bad.any(), np.flatnonzero(bad)[:10]
        seen |= set(out[done, 2].tolist())
    assert seen == {1, 2, 3, 4}
    print(f"PASS: {len(jobs)} runs of {len(x)} photos under moving traffic, page model equals RTL")


if __name__ == "__main__":
    main()
