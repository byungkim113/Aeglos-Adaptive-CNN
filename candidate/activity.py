"""Run the same four CC0 SPI vectors against the candidate in Icarus or routed XSim."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import subprocess

import stage

DIR = stage.HERE / "power"


def validate(log, expected):
    rows = [list(map(int, v)) for v in re.findall(
        r"(?m)^AEGLOS\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(-?\d+)\s*$", log)]
    if (rows != expected or log.count("COMPLETE 4") != 1 or
            any(s in log for s in ("FAIL", "TIMEOUT", "ERROR:", "FATAL:"))):
        raise ValueError(f"Unexpected SPI capture, expected {expected}, got {rows}")
    return rows


def saif_seconds(path):
    text = path.read_text(errors="replace")
    scale = re.search(r"\(TIMESCALE\s+([\d.]+)\s*(fs|ps|ns|us|ms|s)\s*\)", text)
    span = re.search(r"\(DURATION\s+([\d.]+)\s*\)", text)
    if not scale or not span or not re.search(r"\(TC\s+[1-9]", text):
        raise ValueError("No timed switching activity")
    seconds = float(span[1]) * float(scale[1]) * dict(
        fs=1e-15, ps=1e-12, ns=1e-9, us=1e-6, ms=1e-3, s=1)[scale[2]]
    if seconds <= 0:
        raise ValueError("Zero capture interval")
    return seconds


def total_watts(report):
    value = re.search(r"\|\s*Total On-Chip Power \(W\)\s*\|\s*([\d.]+)\s*\|", report)
    if not value or float(value[1]) <= 0:
        raise ValueError("Missing power estimate")
    return float(value[1])


def run(cmd, cwd, logfile):
    with (cwd / logfile).open("w") as log:
        subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)
    return (cwd / logfile).read_text(errors="replace")


def settings_files(dest, config):
    shutil.copyfile(DIR / "images.hex", dest / "images.hex")
    settings = config["words"] + [config["period_ns"]]
    (dest / "settings.hex").write_text("".join(f"{v:08x}\n" for v in settings))


def simulate(root, name, config):
    dest = root / name
    dest.mkdir()
    settings_files(dest, config)
    for rom in stage.ROM:
        shutil.copyfile(stage.HERE / "gen" / rom, dest / rom)
    rtl = [stage.ROOT / f for f in stage.SOURCES if f.endswith(".v")]
    run(["iverilog", "-g2012", "-DSIM", "-I", dest, "-s", "tb_activity", "-o", "sim.vvp",
         DIR / "tb_activity.v", *rtl], dest, "compile.log")
    log = run(["vvp", "-n", "sim.vvp"], dest, "results.log")
    rows = validate(log, config["results"])
    duration_ns = int(re.search(r"TRANSFER_NS\s+(\d+)", log)[1])
    print(name, "PASS", duration_ns, "ns", flush=True)
    return dict(status_rows=rows, transaction_ns=duration_ns, core_cycles=sum(r[3] for r in rows))


def coverage(report):
    match = re.search(r"\|\s*Design Nets Matched\s*\|\s*([^|\n]+)\|", report)
    first = re.search(r"\d+(?:\.\d+)?", match[1]) if match else None
    if not first or float(first[0]) <= 0:
        raise ValueError("No confirmed SAIF match. Inspect annotation.rpt and power.rpt.")
    return match[1].strip()


def routed(root, spec):
    stage.verify(root)
    checkpoint = root / "vivado/out/post_route.dcp"
    if not checkpoint.is_file():
        raise ValueError("Use the staged run that contains post_route.dcp")
    tools = {key: shutil.which(key) for key in ("vivado", "xvlog", "xelab", "xsim")}
    if not all(tools.values()):
        raise ValueError("Run from the Vivado command prompt with XSim on PATH")
    job = root / "activity"
    job.mkdir(exist_ok=False)
    for f in ("netlist.tcl", "capture.tcl", "estimate.tcl", "tb_activity.v"):
        shutil.copyfile(DIR / f, job / f)
    batch = [tools["vivado"], "-mode", "batch", "-source"]
    run(batch + ["netlist.tcl", "-tclargs", checkpoint], job, "netlist.log")
    run([tools["xvlog"], "-work", "work", "routed.v", "glbl.v", "tb_activity.v"], job, "compile.log")
    run([tools["xelab"], "-debug", "typical", "-L", "unisims_ver", "-L", "unimacro_ver",
         "-L", "secureip", "work.tb_activity", "work.glbl", "-s", "power_run"], job, "elaboration.log")
    result = dict(params=spec["params"], checkpoint=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  scope="Vivado on-chip estimate, routed functional simulation without SDF, four photos per mode",
                  observations=spec["observations"], modes={})
    for name, config in spec["modes"].items():
        dest = job / name
        dest.mkdir()
        settings_files(job, config)
        shutil.copyfile(job / "settings.hex", dest / "settings.hex")
        log = run([tools["xsim"], "power_run", "-onfinish", "stop", "-tclbatch", "capture.tcl"],
                  job, name + "/simulation.log")
        rows = validate(log, config["results"])
        tx = int(re.search(r"TRANSFER_NS\s+(\d+)", log)[1])
        saif = dest / "switching.saif"
        (job / "switching.saif").rename(saif)
        duration = saif_seconds(saif)
        # 100 ns preamble and four command writes of 1950 ns each before timing transfers.
        if abs(duration * 1e9 - (tx + 7900)) > 1000:
            raise ValueError(f"{name} SAIF duration is inconsistent with the simulated workload")
        run(batch + ["../estimate.tcl", "-tclargs", checkpoint], dest, "estimate.log")
        rpt = (dest / "power.rpt").read_text(errors="replace")
        matched = coverage(rpt)
        watts = total_watts(rpt)
        result["modes"][name] = dict(status_rows=rows, watts=watts, matched=matched, seconds=duration,
                                     estimated_mJ_per_answer=1000*watts*duration/len(rows))
        print(name, result["modes"][name], flush=True)
    (job / "power.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Review annotation and confidence before quoting estimates:", job)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path, help="new RTL simulation folder or existing Vivado build root")
    ap.add_argument("--vivado", action="store_true", help="use this staged post-route checkpoint and XSim")
    args = ap.parse_args()
    root = args.output.resolve()
    spec = json.loads((DIR / "vectors.json").read_text())
    if spec["params"] != stage.sha(stage.HERE / "params.json") or spec["pixels"] != stage.sha(DIR / "images.hex"):
        raise ValueError("Activity vectors differ from their manifest")
    if args.vivado:
        routed(root, spec)
        return
    root.mkdir(parents=True, exist_ok=False)
    stage.prepare(root / "sources")
    modes = spec["modes"]
    with ThreadPoolExecutor(4) as pool:
        jobs = {k: pool.submit(simulate, root, k, v) for k, v in modes.items()}
        results = {k: v.result() for k, v in jobs.items()}
    report = dict(scope="Icarus SPI transaction timing. Excludes host and board delays.",
                  params=spec["params"], observations=spec["observations"], modes=results)
    (root / "pins.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
