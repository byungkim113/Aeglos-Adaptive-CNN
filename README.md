# Self-Switching CNN Accelerator for Spartan-7

> **Four-level governor at 125 MHz.** The [routed candidate](vivado/SUBMISSION.md) uses
> 11,160 LUTs (76.44%) and has +0.272 ns setup slack. The [pin simulation](build/verified_spi_four.json)
> streamed 956 photos/s with the Pi driver. In [RTL simulation](build/verified_four.json)
> at 950 photos/s, four-level dropped 0 of 3,116 photos and Auto dropped 669.
> See the [traffic comparison](docs/four-level.md),
> try the [RTL-checked demo](docs/contest.html) or [run your own photos](docs/four-level.md#photo-demo).
> Download the [build package](build/zero7-four-518b0c3.zip) or use the
> [new bitstream](vivado/out_po16_four/zero7_cnn.bit) with `--mode four`.
> The tables and slider below describe the original [Auto fallback](vivado/out_po16_gov) at `3e8e19c`.

**Careful when quiet, fast when busy.** An int8 image classifier in Verilog that sets its own depth from the traffic on
its input link.

Entry for the **30th LSI Design Contest (2027), Class 1, Level 3**. It classifies 32×32 photos as cat, dog, deer or
horse, and fits the contest's AMD Spartan-7 **XC7S25CSGA225-1** with every weight stored on the chip.

| | Result |
|---|---|
| Clock | **125 MHz**, timing met after routing (+0.132 ns setup slack) |
| Area | 11,695 LUT (80.1%), 73 DSP (91.3%), 39 block RAM (86.7%) |
| Compute time per photo | **0.54 ms** to 2.26 ms, depending on how deep the network runs |
| Accuracy on 1,000 new photos | **86.8%** careful, 83.9% fast |
| Verification | RTL matches the integer reference model on every photo tested |

> **Scope.** Timing, area and power come from Vivado reports for the routed design. Accuracy and speed come from
> cycle-accurate simulation of the RTL. The design has not been run on a physical board.

![Traffic demo comparing the self-switching, always fast and always careful chips](docs/slider.png)

**Try it:** download [`docs/slider.html`](docs/slider.html) and open it in a browser. It works offline with nothing to
install.

## Contents

- [Vivado checklist and submission reports](vivado/SUBMISSION.md)
- [How it works](#how-it-works)
- [Results](#results)
- [Architecture](#architecture)
- [Verification](#verification)
- [Getting started](#getting-started)
- [SPI interface](#spi-interface)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)

## How it works

The network has six convolution layers and can answer at four points:

| Exit | Work done | Cycles | Time at 125 MHz |
|---|---|---:|---:|
| 1 | 3 layers | 67,838 | 0.54 ms |
| 2 | 4 layers | 106,322 | 0.85 ms |
| 3 | All 6 layers | 143,685 | 1.15 ms |
| 4 | All 6 layers, then a second look at the mirrored photo | 282,620 | 2.26 ms |

Exits 1 and 2 are used only when the gap between the top two scores clears a calibrated threshold.

The **load governor** in the FPGA decides how much work each photo gets:

- **Quiet link:** run all six layers, then take the mirrored second look and add the two sets of scores.
- **Another photo is arriving or waiting:** allow the early exits and skip the second look.

The host turns the governor on once and does nothing per photo.

## Results

### Accuracy under load

Share of **all photos sent** that were classified correctly. A dropped photo counts as wrong. Each figure uses 3,116
STL-10 test photos sent to the simulated RTL at the stated rate, with transfers timed for a 25 MHz SPI link.

| Traffic | Self-switching | Always fast | Always careful |
|---|---:|---:|---:|
| 250 and 430 photos/s | **82.06%** | 80.20% | **82.06%** |
| 500 photos/s | **81.19%** | 80.20% | 68.36% |
| 600 photos/s | **80.26%** | 80.20% | 58.76% |
| 800 photos/s | **80.20%** | **80.20%** | 45.73% |
| 950 photos/s | **63.32%** | 63.03% | 37.90% |
| Bursts between 250 and 950 photos/s | **73.04%** | 71.82% | 60.30% |
| Random arrivals, 500 photos/s mean | **70.25%** | 70.19% | 51.89% |

The table compares two fixed policies. A single six-layer pass gives 81.19% at 800/s in the
[extended replay](docs/four-level.md), ahead of both Auto and Always fast. The link saturates near 1,000 photos/s.

All runs, including a fourth mode, are in [`build/verified_governor.json`](build/verified_governor.json).

### Photos the project had never used

1,000 photos from Open Images V7, 250 per class. The selection rules were fixed before any result was seen, and the set
is used only for reporting.

| Mode | Correct | 95% interval |
|---|---:|---:|
| Careful | **86.8%** | 84.6 to 88.8% |
| Fast | 83.9% | 81.5 to 86.0% |

In careful mode, cats and deer score 88.8%, horses 87.2% and dogs 82.4%. Some photos labelled deer show antelope, and 16
of the 1,000 closely resemble a training photo. Full results: [`build/fresh_photos.json`](build/fresh_photos.json).

### Fixed modes

The governor is optional. Three fixed modes are also available at run time, with no new bitstream:

- **Adaptive** allows early exits and takes a second look at uncertain final answers.
- **Selective** always runs six layers and takes a second look only when the final margin is low.
- **Accuracy** always takes the second look.

| Mode | CIFAR-10 (3,662) | Mean compute | STL-10 (3,116) | Mean compute |
|---|---:|---:|---:|---:|
| Adaptive | 88.83% | 0.905 ms | 80.71% | 0.970 ms |
| Selective | 89.46% | 1.325 ms | 81.90% | 1.416 ms |
| Accuracy | 89.57% | 2.261 ms | 82.06% | 2.261 ms |

These test sets leave out photos that closely resemble a training photo (thumbnail correlation above 0.90). Counts with
and without that filter are in [`build/verified_modes.json`](build/verified_modes.json).

### Throughput over SPI

Pin-level simulation of the full design driven by the Raspberry Pi driver, using 64 photos. It excludes camera capture,
preprocessing and host scheduling, so a real Pi may be slower.

| Mode | Round trip | One at a time | Streamed |
|---|---:|---:|---:|
| Adaptive | 2.048 ms | 488 photos/s | 828 photos/s |
| Selective | 2.483 ms | 403 photos/s | 693 photos/s |
| Accuracy | 3.320 ms | 301 photos/s | 439 photos/s |

### FPGA implementation

Vivado 2025.2, XC7S25CSGA225-1, after routing at 125 MHz.

| Resource | Used | Available | Use |
|---|---:|---:|---:|
| LUT | 11,695 | 14,600 | 80.1% |
| Registers | 11,115 | 29,200 | 38.1% |
| DSP48E1 | 73 | 80 | 91.3% |
| Block RAM (36 Kb) | 39 | 45 | 86.7% |

Worst setup slack is +0.132 ns and worst hold slack is +0.030 ns, with no failing endpoints. Vivado estimates 0.622 W
total power at medium confidence.

Reports and bitstream: [`vivado/out_po16_gov`](vivado/out_po16_gov). Two earlier builds without the governor are kept
for comparison: [16 lanes](vivado/out_po16) and [8 lanes](vivado/out_po8), which uses 4,867 LUT.

## Architecture

```mermaid
flowchart LR
    PI["Raspberry Pi 5"] -- "photo, SPI" --> RX["SPI receiver"]
    RX --> BUF["Two input banks"]
    BUF --> ENG["Conv engine<br/>16 lanes × 8 MACs"]
    ENG <--> MEM["Feature map<br/>buffers"]
    ROM["Weights<br/>on-chip ROM"] --> ENG
    ENG --> HEAD["Exit heads<br/>after L3, L4, L6"]
    RX -- "arriving or waiting" --> GOV["Load governor"]
    GOV --> SEQ["Sequencer"]
    HEAD -- "score margin" --> SEQ
    SEQ -- "continue, mirror or stop" --> ENG
    SEQ --> RES["Class, exit,<br/>cycles, margin"]
    RES -- SPI --> PI
```

- **Compute:** one engine of 128 int8 multiply-accumulates per cycle is reused for every layer. Eight lanes use DSP
  blocks and eight use LUTs.
- **Memory:** about 110,000 weights sit in on-chip memory, with no external RAM and no processor in the loop.
- **Overlap:** two input banks let one photo arrive while the previous one is being classified.
- **Pooling:** 2×2 max-pooling is fused into the engine, so full-size feature maps are never stored before pooling.

| Layer | Operation | Output | Weights |
|---|---|---|---:|
| 1 | 3×3 conv | 32×32×16 | 432 |
| 2 | 3×3 conv, pool | 16×16×32 | 4,608 |
| 3 | 3×3 conv | 16×16×32 | 9,216 |
| | *Exit 1:* 4×4 bins, fully connected | 4 | 2,048 |
| 4 | 3×3 conv, pool | 8×8×64 | 18,432 |
| | *Exit 2:* 2×2 bins, fully connected | 4 | 1,024 |
| 5 | 3×3 conv | 8×8×64 | 36,864 |
| 6 | 3×3 conv, pool | 4×4×64 | 36,864 |
| | *Exits 3 and 4:* global sum, fully connected | 4 | 256 |

The network is trained in PyTorch with quantization-aware training and distilled from a ResNet-18 teacher.

## Verification

Three implementations are checked against each other: the integer reference model in Python, the RTL in Verilator, and
the full SPI system in Verilator and Icarus Verilog.

| Check | Coverage | Script |
|---|---|---|
| Fixed modes | 7,200 photos in 3 modes: class, exit, margin and scores | `twin/verify_modes.py` |
| Load governor | 11 traffic patterns, 4 modes, 3,116 photos each, plus 405 arrival offsets around the decision points | `twin/verify_governor.py` |
| Fresh photos | 1,000 photos, 2 crops, 2 modes | `twin/verify_fresh.py` |
| SPI pins | The real Pi driver against the full design, including mode changes | `twin/verify_spi.py` |
| Malformed traffic | Bad transfers, queued photos and threshold writes during inference | `sim/run_core.py --top --stress` |
| Demo page timing | 37,392 photo checks against the RTL under changing traffic | `twin/verify_slider.py` |

Each FPGA build includes a `MANIFEST.sha256` of the sources used. Check the four-level build here.

```bash
.venv/Scripts/python vivado/check_manifest.py vivado/out_po16_four/MANIFEST.sha256
```

The script allows for Git changing line endings on checkout. To verify the original Auto sources,
run the same command without the manifest argument on revision `3e8e19c`.

## Getting started

Commands are for Git Bash on Windows, run from the repository root.

### Requirements

| Tool | Needed for |
|---|---|
| Python 3.12 and [`requirements.txt`](requirements.txt) | Everything below |
| [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) in `~/tools/oss-cad-suite` | Verilator and Icarus simulation |
| WinLibs MinGW-w64 (`winget install BrechtSanders.WinLibs.POSIX.UCRT`) | Compiling the simulators |
| Node.js | `twin/verify_slider.py` only |
| Vivado 2025.2 with Spartan-7 support | FPGA builds only |

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

### Run the simulated chip on your own photos

```bash
bash twin/build.sh                                            # compile the RTL into a simulator
.venv/Scripts/python twin/demo.py --images DIR --compare      # compare the fixed modes on a folder
.venv/Scripts/python twin/demo.py --camera                    # webcam: M changes mode, Q quits
```

Put photos in `cat/`, `dog/`, `deer/` and `horse/` subfolders to get an accuracy score.

### Run the checks

The datasets are not included. `train/train.py` downloads CIFAR-10. Place STL-10 in `data/stl10_binary` and CINIC-10 in
`data/cinic`. STL-10 is needed for most checks, and CINIC-10 for training and the overlap audit.

```bash
bash twin/build.sh && bash twin/build_spi.sh
.venv/Scripts/python train/audit_overlap.py                   # find test photos that resemble training photos
.venv/Scripts/python twin/test_modes.py -v
.venv/Scripts/python twin/verify_modes.py --workers 4
.venv/Scripts/python twin/verify_governor.py --four --workers 8  # candidate report in build/verified_four.json
.venv/Scripts/python twin/verify_spi.py --four                # separate report in build/verified_spi_four.json
.venv/Scripts/python sim/run_core.py --n 8
.venv/Scripts/python sim/run_core.py --n 2 --top --stress --mode accuracy --clkmhz 125 --sclk 20,20 --sclk-status 100,100
```

For the fresh photo test, put `validation-annotations-bbox.csv` and `test-annotations-bbox.csv` from
`https://storage.googleapis.com/openimages/v5/` in `data/openimages` as `validation-bbox.csv` and `test-bbox.csv`:

```bash
.venv/Scripts/python train/fetch_openimages.py                # download the 1,000 photos
.venv/Scripts/python train/eval_fresh.py                      # score the integer model
.venv/Scripts/python twin/verify_fresh.py                     # repeat through the RTL
```

### Rebuild the demo pages

```bash
.venv/Scripts/python twin/contest.py --rtl                    # build/contest.html
.venv/Scripts/python twin/slider.py                           # build/slider.html
.venv/Scripts/python twin/verify_slider.py
.venv/Scripts/python twin/showcase.py                         # build/showcase.html
```

[`docs/replay.html`](docs/replay.html) is a second offline page that compares the fixed modes photo by photo.

### Build for the FPGA

For this branch use the [isolated 16-lane build](vivado/SUBMISSION.md). The legacy width comparison command is

```bash
bash vivado/run_all.sh                                        # 8 and 16 lanes, into vivado/out_po8 and vivado/out_po16
```

This replaces the reports in those two folders. Set `VIVADO` if the script cannot find `vivado.bat`.

### Retrain the network

The trained weights are already in `build/params.json`, and the matching ROM files are in `rtl/gen`. These steps train a
new set in `build/retrain` and leave the originals alone. New weights will not match the saved ones exactly.

```bash
mkdir -p build/retrain
.venv/Scripts/python train/teacher.py --extra cinic,stl --out build/retrain/teacher
.venv/Scripts/python train/train.py --epochs 60 --qat-epochs 15 --extra cinic,stl \
    --kd build/retrain/teacher/logits.npz --out build/retrain/trunk.json
.venv/Scripts/python train/attach_heads.py --params build/retrain/trunk.json --exits 2:4,3:2,5:1 \
    --kd build/retrain/teacher/logits.npz --out build/retrain/params.json
.venv/Scripts/python train/calib_retry.py --params build/retrain/params.json
```

To use the new weights, copy `build/retrain/params.json` over `build/params.json` and run `train/gen_rtl.py`. Then rebuild
the simulators and the FPGA design, and repeat the checks.

### Run on a Raspberry Pi 5

The driver has been tested only against the simulated SPI pins. Enable SPI, then copy `host/zero7_cnn.py` and
`host/modes.py` to the Pi.

```bash
python3 zero7_cnn.py --mode auto --images DIR --stream        # auto = load governor on
python3 zero7_cnn.py --mode accuracy --bench 1000
```

## SPI interface

SPI mode 0, most significant bit first, up to 25 MHz for writes. The driver reads status at 5 MHz. The first byte of each
transaction selects the command:

| Command | Payload | Action |
|---|---|---|
| `0x01` | 3,072 bytes, RGB, row by row | Send a photo |
| `0x03` | 4 bytes | Score margin needed for exit 1 |
| `0x04` | 4 bytes | Score margin needed for exit 2 |
| `0x05` | 4 bytes | Take the second look when the final margin is below this |
| `0x06` | 4 bytes | `0` = Auto, `4` = four-level candidate, `0x7FFFFFFF` = off (default) |
| Other | None | Read status only |

Multi-byte values are little-endian. `0x7FFFFFFF` disables a threshold. Every transaction also returns a 16-byte status
frame with the class, exit, cycle count and margin. The full layout is at the top of [`rtl/zero7_top.v`](rtl/zero7_top.v).

## Repository layout

| Path | Contents |
|---|---|
| `rtl/` | Verilog: CNN core, SPI receiver, top level. `gen/` holds the generated weights and layer table |
| `train/` | Training, quantization, integer reference model, calibration and evaluation |
| `twin/` | Verilator simulators, demos and verification scripts |
| `sim/` | Icarus testbenches and power simulation |
| `vivado/` | Build scripts, reports and bitstreams |
| `constraints/` | Pin and timing constraints |
| `host/` | Raspberry Pi driver and mode presets |
| `build/` | Trained weights and saved results |
| `docs/` | Offline demo pages and images |
| `ref/` | Files supplied by the contest organisers |

## Limitations

- **No board measurements.** Signal integrity, real power and Raspberry Pi scheduling are untested.
- **Small accuracy gain.** Self-switching helps most on a quiet link and adds almost nothing under sustained load.
- **Little spare room.** Timing slack is small and most DSP and memory blocks are in use.
- **Cats and dogs.** Mixing these two up is the most common error.
- **Four classes only.** The network always picks one of the four, even when the photo shows something else.
