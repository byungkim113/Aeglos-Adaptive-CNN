# Vivado results for the four-level governor

**Use one design revision for the RTL, synthesis report and all hardware claims.** The existing
[16-lane Auto build](out_po16_gov) at [`3e8e19c`](https://github.com/byungkim113/Aeglos-Adaptive-CNN/tree/3e8e19c1481bb44993a7c866188dd2ba4f683f4b)
is the fallback. If we keep that design, verify it with `python vivado/check_manifest.py` on that revision.
Its [synthesis utilization report](out_po16_gov/synth_utilization.rpt) and
[synthesis timing report](out_po16_gov/synth_timing.rpt) are already available.

Vivado 2025.2 routed the [four-level governor](../docs/four-level.md) at **125 MHz** and generated
the [bitstream](out_po16_four/zero7_cnn.bit) from [these sources](https://github.com/byungkim113/Aeglos-Adaptive-CNN/tree/af4cb3646d12727a0c4d958332ab2da768f73da6).
The [original build ID](out_po16_four/REVISION.txt) is `518b0c3`. The same hardware sources are at `af4cb36` in this repository.
Both designs target the XC7S25CSGA225-1 with 16 lanes. The candidate uses 535 fewer LUTs.
Its estimated power is 39 mW higher. Both estimates have medium confidence and use no
simulation activity file. Neither design has been measured on a board.

| Routed figure | Auto at `3e8e19c` | Four-level at `af4cb36` |
|---|---:|---:|
| Setup / hold slack | +0.132 / +0.030 ns | +0.272 / +0.032 ns |
| Slice LUTs / registers | 11,695 / 11,115 | 11,160 / 11,087 |
| DSP48E1 / block RAM tiles | 73 / 39 | 73 / 39 |
| Estimated power | 0.622 W | 0.661 W |

## Evidence for the candidate

- **Synthesis** — [utilization](out_po16_four/synth_utilization.rpt),
  [hierarchy](out_po16_four/synth_utilization_hier.rpt) and [timing](out_po16_four/synth_timing.rpt).
  Vivado loaded all three ROMs. Its 16 warnings covered a deprecated retiming flag, trimmed
  registers and small memories implemented in registers. There were no critical warnings or errors.
- **Implementation** — [timing](out_po16_four/impl_timing.rpt), [utilization](out_po16_four/impl_utilization.rpt)
  and [power](out_po16_four/impl_power.rpt). The 20 MHz input produces an 8 ns core clock. Setup,
  hold and pulse width all passed with zero failing endpoints. Worst pulse width slack was
  +3.020 ns. There were no unconstrained internal endpoints, unrouted nets or DRC errors.
- **Scope** — The [constraints](../constraints/zero7_cnn.xdc) exclude asynchronous SPI, result-ready
  and LED paths from core timing. Pin simulations exercise the protocol. Electrical timing on a
  physical board remains unverified.

Check the [source manifest](out_po16_four/MANIFEST.sha256) from the repository root.

```bash
python vivado/check_manifest.py vivado/out_po16_four/MANIFEST.sha256
```

## Build and archive once

Run in Git Bash from the root of a clean checkout of `af4cb36` with Vivado and Python
on PATH. [build.tcl](build.tcl) runs synthesis through bitstream generation. The guard protects
earlier runs. Use a fresh checkout if either output folder exists. The two-width `run_all.sh` flow
replaces earlier comparison builds, so skip it for this check.

```bash
(
  set -eu
  dest=vivado/out_po16_four
  test ! -e vivado/out && test ! -e "$dest" || { echo "Use a fresh checkout"; exit 1; }
  test -z "$(git status --porcelain)" || { echo "Use a clean revision"; exit 1; }
  grep -q '^localparam PO = 16;' rtl/gen/cnn_cfg.vh
  grep -q 'wire four_level' rtl/cnn_core.v || { echo "Select the four-level candidate"; exit 1; }
  vivado -mode batch -nojournal -source vivado/build.tcl
  for f in synth_utilization synth_utilization_hier synth_timing impl_utilization impl_timing impl_power
  do
    test -s "vivado/out/$f.rpt"
  done
  test -s vivado/out/zero7_cnn.bit
  mv vivado/out "$dest"
  git rev-parse HEAD > "$dest/REVISION.txt"
  sha256sum -b build/params.json rtl/gen/cnn_cfg.vh rtl/gen/{hw,q,w}.mem \
    rtl/{cnn_core,spi_slave,zero7_top}.v constraints/zero7_cnn.xdc vivado/build.tcl > "$dest/MANIFEST.sha256"
  python vivado/check_manifest.py "$dest/MANIFEST.sha256"
)
```

The manifest checks source identity. Review the timing and utilization reports separately.
Keep checkpoints and tool logs local. Share the six reports, bitstream, revision and manifest
with the team. The [contest instructions](https://www.lsi-contest.com/index_e.html) list the
final report and synthesis report for submission.

## Work that can proceed without Vivado

Traffic replays, Icarus SPI tests, Verilator twin checks, the photo demo, preprocessing and robustness
tests can all run independently. Changing a host preset alone reuses the same FPGA build. Changing
RTL, ROM contents, clocking or constraints requires fresh implementation evidence. Label simulated
times, software wall time and Vivado power estimates separately.
