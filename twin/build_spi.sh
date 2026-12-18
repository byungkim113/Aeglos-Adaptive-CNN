#!/usr/bin/env bash
# Build a separate pin-level twin. Keep the faster cnn_core DLL intact.
set -euo pipefail
cd "$(dirname "$0")/.."
OSS="$HOME/tools/oss-cad-suite"
export VERILATOR_ROOT="$OSS/share/verilator"
GPP="$(ls -d "$LOCALAPPDATA"/Microsoft/WinGet/Packages/BrechtSanders.WinLibs*/mingw64/bin | head -1)"
export PATH="$OSS/bin:$OSS/lib:$GPP:$PATH"
MEMDIR="$(cygpath -m "$PWD/rtl/gen")/"
OUT=build/spi_twin
mkdir -p "$OUT"
verilator_bin --cc -O3 --x-assign fast --x-initial fast -Wno-fatal -Wno-WIDTH -Wno-lint \
  -DSIM -Irtl/gen "-GMEMDIR=\"$MEMDIR\"" --Mdir "$OUT" --top-module zero7_top \
  rtl/zero7_top.v rtl/spi_slave.v rtl/cnn_core.v
g++ -O2 -shared -static -std=c++20 -DVL_TIME_CONTEXT -I "$OUT" -I "$VERILATOR_ROOT/include" \
  -I "$VERILATOR_ROOT/include/vltstd" "$OUT"/Vzero7_top*.cpp twin/spi.cpp \
  "$VERILATOR_ROOT/include/verilated.cpp" "$VERILATOR_ROOT/include/verilated_threads.cpp" \
  -o "$OUT/zero7_spi.dll"
echo "built $OUT/zero7_spi.dll"
