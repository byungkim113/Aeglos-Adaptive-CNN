#!/usr/bin/env bash
# Build the Verilator digital twin DLL (build/twin/cnn_twin.dll) from rtl/cnn_core.v + rtl/gen/*.
# Rebuild after every retrain (gen_rtl.py) since the weight ROMs are baked in at Verilate time.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OSS="$HOME/tools/oss-cad-suite"
export VERILATOR_ROOT="$OSS/share/verilator"
GPP="$(ls -d "$LOCALAPPDATA"/Microsoft/WinGet/Packages/BrechtSanders.WinLibs*/mingw64/bin | head -1)"
export PATH="$OSS/bin:$OSS/lib:$GPP:$PATH"
MEMDIR="$(cygpath -m "$ROOT/rtl/gen")/"
rm -rf "$ROOT/build/twin" && mkdir -p "$ROOT/build/twin"
cd "$ROOT"
verilator_bin --cc -O3 --x-assign fast --x-initial fast -Wno-fatal -Wno-WIDTH -Wno-lint -Irtl/gen \
  "-GMEMDIR=\"$MEMDIR\"" --Mdir build/twin --top-module cnn_core rtl/cnn_core.v
g++ -O2 -shared -static -std=c++20 -DVL_TIME_CONTEXT -I build/twin -I "$VERILATOR_ROOT/include" -I "$VERILATOR_ROOT/include/vltstd" \
  build/twin/Vcnn_core*.cpp twin/twin.cpp "$VERILATOR_ROOT/include/verilated.cpp" \
  "$VERILATOR_ROOT/include/verilated_threads.cpp" -o build/twin/cnn_twin.dll
echo "built build/twin/cnn_twin.dll"
