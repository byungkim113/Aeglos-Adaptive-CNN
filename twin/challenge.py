"""Run one photo through the integer model, core RTL and ZERO7 SPI pins."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from demo import CLASSES, exit_label, preprocess
from twin import CORE_MHZ, MODES, ROOT, Twin, mode_thr
from verify_spi import SpiTwin, Zero7CNN

sys.path.insert(0, str(Path(ROOT) / "train"))
import golden  # noqa: E402

BASE = Path(ROOT)


def load_image(path, sample):
    if path:
        raw = path.read_bytes()
    else:
        # Read only the input pixels. No labels or recorded predictions enter inference.
        html = (BASE / "docs/replay.html").read_text(encoding="utf-8")
        rows = json.JSONDecoder().raw_decode(html.split("const data = ", 1)[1])[0]["rows"]
        if not 1 <= sample <= len(rows):
            raise ValueError(f"choose a sample in 1..{len(rows)}")
        raw = base64.b64decode(rows[sample - 1]["png"], validate=True)
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR) if raw else None
    if bgr is None:
        raise ValueError("cannot decode this picture")
    return preprocess(bgr)


def compare(ref, core, pins, seq):
    # The core exposes one vector per head. Retry overwrites the final vector.
    scores = {i: z.tolist() for i, z in ref["heads"]}
    if core["z"] != list(scores.values()):
        raise ValueError("core logits disagree with the integer reference")
    if pins["magic"] != 0xA5 or pins["overflow"] or pins["seq"] != (seq + 1) % 256:
        raise ValueError("invalid SPI frame or sequence")
    expected = (ref["cls"], ref["exit"], golden.margin(ref["heads"][-1][1]))
    for source, row in (("core", core), ("SPI", pins)):
        actual = (row["cls"], row["exit"], row["margin"])
        if actual != expected:
            raise ValueError(f"{source} returned {actual}, expected {expected}")
    if pins["cycles"] != core["cycles"]:
        raise ValueError("SPI cycle count differs from core RTL")


def run(rgb):
    model = BASE / "build/params.json"
    p = golden.load(model)
    core = Twin()
    bus = SpiTwin(phase=0)
    host = Zero7CNN(spi=bus)
    record = dict(input_sha256=sha256(rgb.tobytes()).hexdigest(),
                  params_sha256=sha256(model.read_bytes()).hexdigest(), core_mhz=CORE_MHZ,
                  scope="RTL simulation with SPI. No physical board.", modes={})
    print(f"32x32 RGB SHA-256  {record['input_sha256']}")
    print("Mode        Class   Route                         Core cycles    Core ms   SPI total ms")
    for mode in MODES:
        thr = mode_thr(mode)
        ref = golden.infer(p, rgb, thr=thr)
        result = core.classify(rgb, thr)
        for k, value in enumerate(thr):
            host.set_thr(value, k)
        before = host.status()
        if before["thr"] != thr[0] or before["busy"] or before["bank_full"]:
            raise ValueError("device was not ready after mode selection")
        start = bus.cycles()
        pins = host.classify(rgb, timeout=5)
        clocks = bus.cycles() - start
        compare(ref, result, pins, before["seq"])
        cls = CLASSES[result["cls"]]
        ms = clocks / (CORE_MHZ * 1000)
        print(f"{mode:11} {cls:7} {exit_label(result['exit']):28} {pins['cycles']:10,} "
              f"{pins['fpga_ms']:10.3f} {ms:13.3f}", flush=True)
        record["modes"][mode] = dict(prediction=cls, thresholds=thr, core=result,
                                      spi={k: v for k, v in pins.items() if k != "latency_ms"},
                                      spi_total_clocks=clocks, spi_total_ms=ms)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("photo", type=Path, nargs="?")
    source.add_argument("--sample", type=int, help="recompute a replay photo, numbered from 1")
    args = ap.parse_args()
    start = perf_counter()
    try:
        record = run(load_image(args.photo, args.sample))
    except (OSError, ValueError, RuntimeError, TimeoutError, cv2.error) as error:
        sys.exit(f"Challenge failed: {error}")
    record["host_elapsed_seconds"] = perf_counter() - start
    out = BASE / "build" / f"challenge-{record['input_sha256'][:16]}.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("PASS  Integer reference, core RTL and SPI agree in each mode.")
    print(f"Times above are simulated. Laptop verification took {record['host_elapsed_seconds']:.2f} seconds.")
    print(f"Record  {out}")


if __name__ == "__main__":
    main()
