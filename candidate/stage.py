"""Create a clean, standalone build of the field candidate without changing this checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROM = ("cnn_cfg.vh", "w.mem", "hw.mem", "q.mem")
SOURCES = ("rtl/cnn_core.v", "rtl/zero7_top.v", "rtl/spi_slave.v", "constraints/zero7_cnn.xdc",
           "vivado/build.tcl", "vivado/check_manifest.py", "train/gen_rtl.py")
REPORTS = ("synth_utilization.rpt", "synth_utilization_hier.rpt", "synth_timing.rpt",
           "impl_utilization.rpt", "impl_timing.rpt", "impl_power.rpt", "zero7_cnn.bit")


# Archived four-level and Auto outputs cannot contain this candidate's ROMs.
RELEASE_BITS = {
    "33dd6de38766a1692f60ac7e275c0d1158ee742723738bc55da9284ca172ee1f",
    "c954bbe2da2175264974ea0acdca77c017a313d326482fd16cefaa05816fd471",
}


def sha(path):
    data = path.read_bytes()
    if path.suffix != ".bit":
        data = data.replace(b"\r\n",b"\n")
    return hashlib.sha256(data).hexdigest()


def manifest(path, entries):
    path.write_text("".join(f"{sha(f)} *{name}\n" for name,f in entries))


def source_files():
    yield "build/params.json", HERE/"params.json"
    for f in ROM:
        yield "rtl/gen/"+f, HERE/"gen"/f
    for name in SOURCES:
        yield name, ROOT/name


def verify_sources(target):
    fit = json.loads((HERE/"fit.json").read_text())
    if sha(HERE/"params.json") != fit["candidate"]:
        raise ValueError("Unexpected candidate parameters")
    trusted = {line.split()[1].lstrip("*"):line.split()[0] for line in (HERE/"SHA256SUMS").read_text().splitlines()}
    for name,src in source_files():
        if sha(src)!=trusted[name] or sha(target/name)!=trusted[name]:
            raise ValueError(f"Changed source or ROM: {name}")


def prepare(target):
    if target.exists():
        raise FileExistsError(f"Use a new folder. Already exists: {target}")
    target.mkdir(parents=True, exist_ok=False)
    for name,src in source_files():
        dst = target/name
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src,dst)
    verify_sources(target)
    # Regenerate from JSON. A mixed header/ROM set fails before Vivado is invoked.
    subprocess.run([sys.executable,"train/gen_rtl.py","--params","build/params.json",
                    "--outdir","rtl/gen","--po","16"],cwd=target,check=True)
    verify_sources(target)
    shutil.copyfile(HERE/"SHA256SUMS",target/"MANIFEST.sha256")
    subprocess.run([sys.executable,"vivado/check_manifest.py","MANIFEST.sha256"],cwd=target,check=True)


def timing(text):
    rows = text.splitlines()
    for i,line in enumerate(rows):
        if "WNS(ns)" in line and "WHS(ns)" in line and "WPWS(ns)" in line:
            values = rows[i+2].split() if i+2<len(rows) else []
            if len(values)!=12:
                break
            slacks = [float(values[j]) for j in (0,4,8)]
            if not all(x>=0 for x in slacks) or any(int(values[j]) for j in (2,6,10)):
                raise ValueError("Negative timing slack or failing endpoints")
            if any(int(values[j]) <= 0 for j in (3, 7, 11)):
                raise ValueError("No constrained paths for a timing check")
            return slacks
    raise ValueError("Cannot read the Vivado timing table")


def routed_timing(report):
    checks = [r"Design\s*:\s*zero7_top\b", r"Device\s*:\s*7s25-csga225\b",
              r"Speed File\s*:\s*-1\b", r"Design State\s*:\s*Routed\b",
              r"(?m)^\s*clk_unbuf\s+\{[^}]+\}\s+8\.0+\s+125\.0+\s*$"]
    if not all(re.search(pattern, report, re.I) for pattern in checks):
        raise ValueError("Expected a routed zero7_top, 7s25-csga225 -1, 125 MHz clk_unbuf")
    return timing(report)


def verify(target):
    verify_sources(target)
    if sha(target / "MANIFEST.sha256") != sha(HERE / "SHA256SUMS"):
        raise ValueError("Unexpected candidate source manifest")
    return check_outputs(target)


def check_outputs(target):
    """Caller must verify this variant's sources and manifest first."""
    out = target/"vivado/out"
    for name in REPORTS:
        f = out/name
        if not f.is_file() or f.stat().st_size==0:
            raise ValueError(f"Missing {f}")
    if sha(out / "zero7_cnn.bit") in RELEASE_BITS:
        raise ValueError("Found a released bitstream. Rebuild from the staged candidate.")
    report = (out/"impl_timing.rpt").read_text(errors="replace")
    slack = routed_timing(report)
    print("Implementation slack in ns, setup / hold / pulse width:",slack)
    output_hashes = "".join(f"{hashlib.sha256((out/f).read_bytes()).hexdigest()} *{f}\n" for f in REPORTS)
    stored = out / "OUTPUTS.sha256"
    if stored.exists() and stored.read_text() != output_hashes:
        raise ValueError("Generated files differ from the previous output check")
    stored.write_text(output_hashes)
    shutil.copyfile(target / "MANIFEST.sha256", out / "MANIFEST.sha256")
    print("Check clocks, utilization, DRC, ROM initialization and power in",out)
    return slack


def vivado_build(target):
    exe = shutil.which("vivado")
    if not exe:
        raise RuntimeError("Vivado missing on PATH. Run vivado -mode batch -source vivado/build.tcl inside the staged directory.")
    subprocess.run([exe,"-mode","batch","-source","vivado/build.tcl"],cwd=target,check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path,help="new staging directory, preferably a short path without spaces")
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--vivado",action="store_true",help="stage, build using Vivado on PATH and check reports")
    action.add_argument("--verify",action="store_true",help="check a previously staged and built folder")
    args = ap.parse_args()
    target = args.dest.resolve()
    if args.verify:
        verify(target)
        return
    prepare(target)
    print("Staged candidate only at",target,flush=True)
    if args.vivado:
        vivado_build(target)
        verify(target)


if __name__=="__main__":
    main()
