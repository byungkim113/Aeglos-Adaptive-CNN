# Team Aeglos | Build the new weights

Richard, build this candidate separately. The normal repository build still selects the released weights. The archived four-level bitstream remains the competition fallback. There is no candidate bitstream in this package.

## Run the build

Use the root of the extracted ZIP or the `aeglos-selective-zoom` Git checkout. Use the Vivado 2025.2 Command Prompt with Python 3 and Vivado on PATH. Choose a **new**, short destination outside the checkout. The build helper uses only the Python standard library.

```bat
python candidate/stage.py C:\lsi\aeglos-v1 --vivado
```

The helper stages the 16-lane zero7_top design for XC7S25CSGA225-1. It checks the source hashes, regenerates the header and three ROMs from the candidate parameters, and compares all four against the frozen versions. It then runs the existing batch Tcl flow from the staged directory. Running that Tcl directly in the main checkout would build the old weights.

If Vivado lives in a different terminal, omit `--vivado` when staging. In the Vivado terminal run the following from the staged directory.

```bat
cd /d C:\lsi\aeglos-v1
vivado -mode batch -source vivado/build.tcl
```

Back at the original ZIP or Git root, verify the output with the command below. The combined command already runs this check.

```bat
python candidate/stage.py C:\lsi\aeglos-v1 --verify
```

For another attempt, use a fresh directory. Keep the new results separate from `vivado/out_po16_four`. The helper refuses to stage over an existing directory.

## What to return

1. Save the Vivado version, run log and source commit if using Git. The expected SHA-256 of the LF-normalized candidate parameters is `862e8347095d9387a90fb1bbd3d5a787d3ac7308e11d80165c5904fb106255a1`.
2. Check the staged `vivado/out/impl_timing.rpt` for the routed part and 125 MHz core clock, setup, hold and pulse width. The helper rejects negative slack, failing endpoints, missing output files and bitstreams identical to either archived release. Review unconstrained paths and warnings, especially missing or truncated ROM initializers. Check routing, DRC, LUTs, registers, DSPs, block RAM and the power estimate. Report failures too.
3. Return `vivado/out/zero7_cnn.bit`, the six `.rpt` files, `MANIFEST.sha256` and `OUTPUTS.sha256` from the same successful run. The source manifest uses paths relative to the staging root and normalized line endings. The output hashes use exact bytes. Keep both checkpoints locally. Use a separate results folder for this candidate.
4. A clean build is necessary but cannot establish recognition accuracy. Before promotion, repeat the clean benchmark comparison and rebuild both Verilator twins as described in `candidate/README.md` in Git. Recheck the release report and evidence together if the team changes the submitted model.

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

The new weights improved the unfamiliar-photo study from 348 to 378 correct out of 555. Optional host zoom reached 400. On 3,116 older JPEG thumbnails, mirrored accuracy fell from 2,380 to 2,367 correct, and cat/dog swaps increased from 216 to 268. These tests are software results. The thumbnail pixels differ from the clean benchmark. On the 64 previously used lossless demo inputs, the candidate got 48 right versus 51 for the release. The FPGA benefit still depends on the new routed results and the organizers' input format.
