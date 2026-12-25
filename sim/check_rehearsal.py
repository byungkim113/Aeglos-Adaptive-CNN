"""Check the first visible rehearsal photo of each class in mirrored mode for both heads.

Run train/rehearse.py fetch and fit first. Keep all regenerated ROMs in build/rehearsal.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
import golden
import rehearse as lab

THRESHOLDS = [2147483647, 2147483647, 2147483646]


def check(name, path, samples):
    out = lab.OUT / name
    out.mkdir(exist_ok=True)
    subprocess.run([sys.executable, ROOT / "train/gen_rtl.py", "--params", path, "--outdir", out],
                   check=True)
    subprocess.run(["iverilog", "-g2012", "-DSIM", "-I", out, "-s", "tb_core", "-o", "tb.vvp",
                    ROOT / "sim/tb_core.v", ROOT / "rtl/cnn_core.v"], cwd=out, check=True)
    pixels = (f"{b:02x}{g:02x}{r:02x}\n" for x in samples for r, g, b in x.reshape(-1, 3))
    (out / "img.hex").write_text("".join(pixels))
    p = golden.load(path)
    refs = [golden.infer(p, x, THRESHOLDS) for x in samples]
    raw = subprocess.check_output(["vvp", "-n", "tb.vvp", f"+N={len(samples)}",
                                   f"+THR2={THRESHOLDS[2]}"], cwd=out, timeout=480, text=True)
    (out / "results.log").write_text(raw)
    heads = [list(map(int, s.split()[1:])) for s in raw.splitlines() if s.startswith("HEAD ")]
    if "TIMEOUT" in raw or "ERROR" in raw or heads != [
        [h, *z.tolist()] for result in refs for h, z in result["heads"]
    ]:
        raise AssertionError(f"{name}: simulation error or mismatched scores. See {out}/results.log")
    predictions = re.findall(r"RES (\d+) cls (\d+) exit (\d+) cycles (\d+) margin (-?\d+)", raw)
    expected = [[i+1, r["cls"], 4, 282620, golden.margin(r["heads"][-1][-1])]
                for i, r in enumerate(refs)]
    if [list(map(int, row)) for row in predictions] != expected:
        raise AssertionError(f"{name}: expected {expected}, got {predictions}")
    print(name, "PASS", len(refs), "images at 282620 cycles each", flush=True)


def main():
    lab.candidate(lab.OUT)  # Verify the frozen fit and input hashes before exporting.
    rows = [r for r in lab.manifest() if r["split"] == "rehearsal" and r["visible"] == "1"]
    selected = [next(r for r in rows if r["label"] == c) for c in lab.CLASSES]
    print("Observations", [s["observation"] for s in selected], flush=True)
    samples = list(lab.images(selected))
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(check, name, path, samples)
                for name, path in (("baseline", lab.MODEL), ("experimental", lab.OUT / "candidate.json"))]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
