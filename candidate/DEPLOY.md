# Team Aeglos | Vivado implementation and controller checks

Build this candidate separately. The [completed build and evidence](https://github.com/byungkim113/Aeglos-Adaptive-CNN/tree/main/candidate/verified-a60dd4b) cover source revision `a60dd4b`. The normal repository build still selects the released weights. The archived four-level bitstream remains the competition fallback. The source kit omits the bitstream. The verified FPGA package includes it.

## 1. Build and route the candidate

Use the root of the extracted ZIP or the `aeglos-selective-zoom` Git checkout. Use the Vivado 2025.2 Command Prompt with Python 3.9 or newer and Vivado on PATH. Choose a **new**, short destination outside the checkout. The build helper uses only the Python standard library.

```bat
python candidate/stage.py C:\lsi\aeglos-v2 --vivado
```

This first command is the only one needed to make the candidate bitstream. Run it through implementation and bitstream generation. The optional studies below depend on that completed run and are independent of each other.

The helper stages the 16-lane zero7_top design for XC7S25CSGA225-1. It checks the source hashes, regenerates the header and three ROMs from the candidate parameters, and compares all four against the frozen versions. It then runs the existing batch Tcl flow from the staged directory. Running that Tcl directly in the main checkout would build the old weights.

If Vivado lives in a different terminal, omit `--vivado` when staging. In the Vivado terminal run the following from the staged directory.

```bat
cd /d C:\lsi\aeglos-v2
vivado -mode batch -source vivado/build.tcl
```

Back at the original ZIP or Git root, verify the output with the command below. The combined command already runs this check.

```bat
python candidate/stage.py C:\lsi\aeglos-v2 --verify
```

For another attempt, use a fresh directory. Keep the new results separate from `vivado/out_po16_four`. The helper refuses to stage over an existing directory.

## 2. Compare the controller cost

Run this from the original Git or extracted ZIP root, pointing at the completed build.

```bat
python candidate/compare.py C:\lsi\aeglos-v2 --vivado
```

This reuses the four-level implementation and runs two additional routes under `comparison/` with the same weights, constraints and Tcl. Auto removes the four-level decision. Fixed disables both load controls while retaining selectable thresholds, early classifiers and mirror hardware. Only the copied control sources change. **Never deploy the two control bitstreams.** Review `comparison\results.json` for LUT, register, DSP and block RAM differences, setup, hold and pulse-width margins. Use `--verify` in place of `--vivado` to check both completed routes again. If a control misses timing, keep the failed reports for diagnosis. The primary build remains separate.

## 3. Estimate workload power with XSim

Use the same Git or ZIP root, with `vivado`, `xvlog`, `xelab` and `xsim` on PATH.

```bat
python candidate/activity.py C:\lsi\aeglos-v2 --vivado
```

This test uses the original build's `vivado\out\post_route.dcp`. It writes a functional netlist, simulates four SPI workloads and checks all 16 replies before publishing `activity\power.json`. Each workload uses the same four photos. The single, selective and accuracy runs wait between transfers. Four-level streams at 950 offers/s and drains the final image. Record those different schedules when comparing energy. The simulation excludes startup and includes threshold configuration, uploads, polling and drain. The estimate is total on-chip watts times the SAIF duration divided by four answers, converted to millijoules. It excludes the Pi, board losses and any wall-clock measurement.

Review each `activity\<mode>\simulation.log`, `annotation.rpt` and `power.rpt`. Check the SAIF path, matched nets, clock rates, unannotated logic, confidence and warnings. The helper rejects missing activity and zero or unknown matching. Low coverage can still invalidate estimates. Retain the ordinary `impl_power.rpt` separately. The first routed XSim study matched 22,241 of 36,422 nets and verified all 16 responses. The offline checks cover RTL transactions, Tcl structure and report parsing. AMD describes [SAIF capture](https://docs.amd.com/r/2025.2-English/ug900-vivado-logic-simulation/Generating-SAIF-Dumping) and [activity annotation](https://docs.amd.com/r/2025.2-English/ug907-vivado-power-analysis-optimization/Running-Power-Analysis-from-the-Vivado-IDE).

Each study creates a fresh subfolder. If one fails, keep its logs and rename its `comparison` or `activity` folder before retrying just that command. A failed study does not require rebuilding the primary candidate unless the primary files changed.

## What to return

1. Save the Vivado version, run log and source commit if using Git. The expected SHA-256 of the LF-normalized candidate parameters is `862e8347095d9387a90fb1bbd3d5a787d3ac7308e11d80165c5904fb106255a1`.
2. Check the staged `vivado/out/impl_timing.rpt` for the routed part and 125 MHz core clock, setup, hold and pulse width. The helper rejects negative slack, failing endpoints, missing output files and bitstreams identical to either archived release. Review unconstrained paths and warnings, especially missing or truncated ROM initializers. Check routing, DRC, LUTs, registers, DSPs, block RAM and the power estimate. Report failures too.
3. Return `vivado/out/zero7_cnn.bit`, the six `.rpt` files, `MANIFEST.sha256` and `OUTPUTS.sha256` from the same successful run. The source manifest uses paths relative to the staging root and normalized line endings. The output hashes use exact bytes. Keep both checkpoints locally. Use a separate results folder for this candidate.
4. Include `comparison/results.json` and the controls' timing and utilization reports if run. Include `activity/power.json` with the four sets of power reports, annotation reports and simulation logs if run. Keep the large SAIFs and checkpoints local. If something fails, return the failing command, log and partial reports.
5. A clean build is necessary but cannot establish recognition accuracy. Before promotion, repeat the clean benchmark comparison and rebuild both Verilator twins as described in [the Git regression checklist](https://github.com/byungkim113/Aeglos-Adaptive-CNN/blob/aeglos-selective-zoom/candidate/README.md#before-changing-the-competition-entry). Run `python train/eval_clean.py build/params.json candidate/params.json` from the full repository with the original datasets and masks. Recheck the release report and evidence together if the team changes the submitted model.

## How to use the new weights

A bitstream with the updated ROMs is required to run these weights on an FPGA. Loading a JSON file on the Pi cannot change those ROMs. This candidate uses the existing four-level controller and changes convolution layers 5 and 6 plus the last classifier. The first four layers, two early exits, SPI protocol, and thresholds are unchanged.

On a connected system keep `host/zero7_cnn.py`, `host/modes.py` and `host/zoom.py` together. The ordinary Accuracy command and the optional host retry are separate choices.

```sh
python3 host/zero7_cnn.py --images photos --mode accuracy
python3 host/zero7_cnn.py --images photos --zoom
python3 host/zero7_cnn.py --images photos --stream --mode four
```

Zoom requires original photos, Pillow, NumPy and the normal Pi SPI driver. It can also be tried with the released four-level bitstream. It is disabled in streaming. The host selects Accuracy mode and may send a second crop only for a low score margin.

## Why retain the fallback

The new weights improved the unfamiliar-photo study from 348 to 378 correct out of 555. Optional host zoom reached 400. On 3,116 older JPEG thumbnails, mirrored accuracy fell from 2,380 to 2,367 correct, and cat/dog swaps increased from 216 to 268. These tests are software results. The thumbnail pixels differ from the clean benchmark. On the 64 previously used lossless demo inputs, the candidate got 48 right versus 51 for the release. The candidate met 125 MHz timing. The choice of weights still depends on the organizers' input format and image distribution.
