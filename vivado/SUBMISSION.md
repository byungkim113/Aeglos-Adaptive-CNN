# Vivado checklist for the contest build

**Use one design revision for the RTL, synthesis report and all hardware claims.** The existing
[16-lane Auto build](out_po16_gov) at [`3e8e19c`](https://github.com/byungkim113/Aeglos-Adaptive-CNN/tree/3e8e19c1481bb44993a7c866188dd2ba4f683f4b)
is the fallback. If we keep that design, verify it with `python vivado/check_manifest.py` on that revision.
Its [synthesis utilization report](out_po16_gov/synth_utilization.rpt) and
[synthesis timing report](out_po16_gov/synth_timing.rpt) are already available.

The [four-level governor](https://github.com/Richard-Y-W/LSI_Design_Contest/tree/four-level-governor)
changes the RTL to time early exits and cap work under congestion. **Its build is pending.**
Use the steps below if we want to submit it. A physical board is unnecessary for this flow.

## What needs Vivado

- [ ] **Synthesize the candidate.** Use Vivado 2025.2 with Spartan-7 support, top `zero7_top`,
      part `xc7s25csga225-1`, 16 lanes, the checked-in ROMs and [constraints](../constraints/zero7_cnn.xdc).
      Check warnings, memory initialization, DSPs and block RAM. Save all three `synth_*.rpt` files.
- [ ] **Place, optimize and route.** Confirm the 20 MHz input generates a 125 MHz core clock (8 ns).
      Inspect `impl_timing.rpt` for setup, hold and pulse width. Require nonnegative worst slacks,
      zero failing endpoints and no unexplained unconstrained paths. Review critical warnings and DRCs.
      SPI pins have asynchronous exceptions. Routed core timing alone cannot verify the link.
- [ ] **If timing fails**, inspect the worst paths, especially governor control to the sequencer.
      Try registering control decisions earlier or adjusting placement and physical optimization.
      Repeat simulation and the full build after any logic change. Keep the clock constraints intact.
      If the clock or cycle counts change, recalculate both governor cutoffs and all latency figures.
- [ ] **Compare area and estimated power.** Record the rows below from `impl_utilization.rpt`,
      `impl_timing.rpt` and `impl_power.rpt`. Note the power confidence level and switching assumptions.
- [ ] **Archive the candidate.** Check that bitstream generation succeeded. Keep `zero7_cnn.bit`,
      the reports, revision and manifest in a separate folder. Review results before changing the
      submission build. If the candidate fails, retain the original Auto build and its results.

| Routed figure | Auto at `3e8e19c` | Four-level candidate |
|---|---:|---:|
| Setup / hold slack | +0.132 / +0.030 ns | pending |
| Slice LUTs / registers | 11,695 / 11,115 | pending |
| DSP48E1 / block RAM tiles | 73 / 39 | pending |
| Estimated power | 0.622 W | pending |

## Build and archive once

Run in Git Bash from the root of a clean checkout of `four-level-governor` with Vivado and Python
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
