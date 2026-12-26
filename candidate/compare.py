"""Map matched candidate variants under Yosys, or route both controls in Vivado.

The full design is kept byte-for-byte unchanged. Control builds are for analysis only.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import stage

GATES = {
    "gov": "    wire gov = (NH < 4) && !thr_f[96];",
    "four_level": "    wire four_level = (PO == 16) && (NL == 6) && (NH == 3) && (thr_f[127:96] == 32'd4);",
}
DISABLE = {"four": (), "auto": ("four_level",), "fixed": ("gov", "four_level")}
YOSYS = ("read_verilog -Irtl/gen rtl/spi_slave.v rtl/cnn_core.v rtl/zero7_top.v; "
         "synth_xilinx -family xc7 -top zero7_top; tee -o mapped.json stat -json")


def expected_core(variant):
    src = (stage.ROOT / "rtl/cnn_core.v").read_text()
    for key in DISABLE[variant]:
        if src.count(GATES[key]) != 1:
            raise ValueError("Unexpected governor gate in cnn_core.v")
        src = src.replace(GATES[key], f"    wire {key} = 1'b0;")
    return src


def verify_variant(dest, variant):
    if variant == "four":
        stage.verify_sources(dest)
    trusted = dict(line.split(" *")[::-1] for line in
                   (stage.HERE / "SHA256SUMS").read_text().splitlines())
    for rel, src in stage.source_files():
        if stage.sha(src) != trusted[rel]:
            raise ValueError(f"Unexpected input {rel}")
        if rel == "rtl/cnn_core.v":
            if (dest / rel).read_text() != expected_core(variant):
                raise ValueError("Unexpected core variant")
        elif stage.sha(dest / rel) != trusted[rel]:
            raise ValueError(f"Unexpected staged file {rel}")
    expected = "".join(f"{stage.sha(dest / name)} *{name}\n" for name, _ in stage.source_files())
    if (dest / "MANIFEST.sha256").read_text() != expected:
        raise ValueError("Staged manifest differs from sources")


def stage_variant(dest, variant):
    core = expected_core(variant)
    stage.prepare(dest)
    if variant != "four":
        (dest / "rtl/cnn_core.v").write_text(core)
        stage.manifest(dest / "MANIFEST.sha256", ((rel, dest / rel) for rel, _ in stage.source_files()))
        (dest / "CONTROL_ONLY.txt").write_text(f"Analysis only. {variant} control. Do not deploy.\n")
    verify_variant(dest, variant)


def mapped_counts(types):
    result = dict(luts=sum(types.get(f"LUT{i}", 0) for i in range(1, 7)),
                  registers=sum(count for name, count in types.items() if name.startswith("FD")),
                  dsps=types.get("DSP48E1", 0),
                  bram_tiles=types.get("RAMB36E1", 0) + types.get("RAMB18E1", 0) / 2)
    if not all(result.values()):
        raise ValueError("Incomplete Xilinx mapping")
    return result


def vivado_counts(report):
    result = {}
    for key, row in (("luts", "Slice LUTs"), ("registers", "Slice Registers"),
                     ("dsps", "DSPs"), ("bram_tiles", "Block RAM Tile")):
        match = re.search(r"(?m)^\s*\|\s*" + row + r"\*?\s*\|\s*([\d.]+)\s*\|", report)
        if not match:
            raise ValueError(f"Missing utilization row {row}")
        result[key] = float(match[1]) if "." in match[1] else int(match[1])
    return result


def yosys_run(root):
    version = subprocess.check_output(["yosys", "-V"], text=True).strip()
    result = dict(tool=version, command=YOSYS, weights=stage.sha(stage.HERE / "params.json"),
                  scope="Unconstrained xc7 primitive counts only. No placement or timing.", variants={})
    root.mkdir(parents=True, exist_ok=False)
    for variant in DISABLE:
        dest = root / variant
        stage_variant(dest, variant)
        with (dest / "mapping.log").open("w") as log:
            subprocess.run(["yosys", "-p", YOSYS], cwd=dest, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        data = json.loads((dest / "mapped.json").read_text())
        types = data["design"]["num_cells_by_type"]
        counts = mapped_counts(types)
        result["variants"][variant] = dict(counts=counts, primitives=types,
                                           core_sha256=stage.sha(dest / "rtl/cnn_core.v"))
        print(variant, counts, flush=True)
    (root / "yosys.json").write_text(json.dumps(result, indent=2) + "\n")


def difference(current, baseline):
    return {k: current[k] - baseline[k] for k in current}


def vivado_run(root, build):
    """Use the completed four-level candidate and two new independent control routes."""
    stage.verify(root)
    folder = root / "comparison"
    if build:
        folder.mkdir(exist_ok=False)
    report = {"weights": stage.sha(stage.HERE / "params.json"), "variants": {}}
    for variant in DISABLE:
        dest = root if variant == "four" else folder / variant
        if build and variant != "four":
            stage_variant(dest, variant)
            stage.vivado_build(dest)
        verify_variant(dest, variant)
        setup, hold, pulse = stage.check_outputs(dest)
        out = dest / "vivado/out"
        counts = vivado_counts((out / "impl_utilization.rpt").read_text(errors="replace"))
        report["variants"][variant] = dict(counts=counts, setup_ns=setup, hold_ns=hold,
                                            pulse_ns=pulse, core_sha256=stage.sha(dest / "rtl/cnn_core.v"))
    versions = report["variants"]
    for variant in ("fixed", "auto"):
        report["four_minus_" + variant] = difference(versions["four"]["counts"], versions[variant]["counts"])
    (folder / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="new directory for Yosys, completed candidate for Vivado")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--yosys", action="store_true")
    mode.add_argument("--vivado", action="store_true", help="route Auto and fixed controls in comparison/")
    mode.add_argument("--verify", action="store_true", help="verify existing matched routes")
    args = ap.parse_args()
    if args.yosys:
        yosys_run(args.root.resolve())
    else:
        vivado_run(args.root.resolve(), args.vivado)


if __name__ == "__main__":
    main()
