#!/usr/bin/env bash
# Build both engine widths for XC7S25 and keep their reports apart:
#   vivado/out_po8/   (8 lanes, all-DSP, safe fit)   vivado/out_po16/  (16 lanes, 2x faster, LUT-heavy); both at 125 MHz
# usage (repo root, Git Bash):  bash vivado/run_all.sh [params.json]   (VIVADO=path/to/vivado.bat to override)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PARAMS="${1:-$ROOT/build/params.json}"
VIVADO="${VIVADO:-$(ls -d /c/AMDDesignTools/*/Vivado/bin/vivado.bat /c/Xilinx/Vivado/*/bin/vivado.bat 2>/dev/null | tail -1 || true)}"
[ -n "$VIVADO" ] || { echo "Vivado not found; set VIVADO=/c/.../vivado.bat"; exit 1; }
PY="$ROOT/.venv/Scripts/python.exe"
cd "$ROOT"
trap '"$PY" train/gen_rtl.py --params "$PARAMS" > /dev/null' EXIT   # always restore the default 16-lane sources
for PO in 8 16; do
  "$PY" train/gen_rtl.py --params "$PARAMS" --po $PO
  rm -rf vivado/out
  "$VIVADO" -mode batch -nojournal -log "vivado/build_po$PO.log" -source vivado/build.tcl
  rm -rf "vivado/out_po$PO" && mv vivado/out "vivado/out_po$PO"
  sha256sum "$(realpath --relative-to="$ROOT" "$PARAMS")" rtl/gen/* rtl/*.v constraints/*.xdc > "vivado/out_po$PO/MANIFEST.sha256"   # what was built
  grep -E "WNS|Slice LUTs|DSPs|Block RAM Tile" "vivado/out_po$PO/impl_timing.rpt" "vivado/out_po$PO/impl_utilization.rpt" | head -12
done
