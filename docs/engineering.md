# Aeglos engineering guide

[Project overview](../README.md) · [Offline demo](zoom.html) · [Vivado reports](../vivado/SUBMISSION.md)

The release uses the four-level design at `af4cb36`. The [refitted candidate](#candidate-weights-for-unfamiliar-photos)
has its own weights, bitstream, validation sets and simulation results. Run the commands in this guide from the repository root.

## Contents

- [Released FPGA design](#released-fpga-design)
- [Reproduce the alternating workload](../experiments/)
- [Vivado checklist and submission reports](../vivado/SUBMISSION.md)
- [Rehearsal with unfamiliar photos](photo-study.md)
- [Offline demo](#offline-demo)
- [How it works](#how-it-works)
- [Results](#results)
- [Architecture](#architecture)
- [Verification](#verification)
- [Getting started](#getting-started)
- [SPI interface](#spi-interface)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Candidate weights for unfamiliar photos](#candidate-weights-for-unfamiliar-photos)

## Released FPGA design

This Verilog classifier recognizes cats, dogs, deer and horses in 32×32 RGB photos. The FPGA watches
the next image transfer and the two input banks to decide how much work to spend on the current image.
The four-level build targets **AMD Spartan-7 XC7S25CSGA225-1**. The 109,744 weights fit on chip.

| Four-level build at `af4cb36` | Result |
|---|---|
| Clock after routing | 125 MHz, +0.272 ns setup and +0.032 ns hold slack |
| Area | 11,160 LUTs, 11,087 registers, 73 DSPs, 39 block RAM tiles |
| Core time at 125 MHz | 0.543 to 2.261 ms per photo |
| Individual photos | 2,557/3,116 on filtered STL-10 with both views, 868/1,000 on Open Images V7 |
| Open-loop traffic at 950/s | 2,372 correct and 0 drops, versus 1,973 correct and 669 drops with Auto |
| Pin simulation with a waiting sender | 956.2 photos/s with four-level, 906.3/s with Auto on a 64-photo stream |

Vivado reports establish fit and timing. Rates and classification results come from simulation.
The team has no physical board measurements.

The [bitstream](../vivado/out_po16_four/zero7_cnn.bit) and [build archive](../build/zero7-four-518b0c3.zip)
match the four-level design. Select `--mode four`. The [Auto fallback](../vivado/out_po16_gov)
at `3e8e19c` treats that setting as Auto.

## Offline demo

Download [zoom.html](zoom.html) and open the file in a browser. Choose **Traffic** and
**Released weights** to see how the controller responds to the same 20 photos at different
rates. The strip shows the last layer used for each answer. M indicates a mirrored pass.

These examples come from the [CC0 photo collection](../candidate/photos.csv). The links
identify the original iNaturalist observations. Photo numbers start at 1.

| Photo | 250/s | 800/s | 900/s | 950/s |
|---|---:|---:|---:|---:|
| [5. Horse](https://www.inaturalist.org/observations/98041745) | 6 + M | 6 | 4 | 4 |
| [8. Deer](https://www.inaturalist.org/observations/155684917) | 6 + M | 6 | 4 | 4 |
| [11. Cat](https://www.inaturalist.org/observations/347800273) | 6 + M | 6 | 6 | 4 |
| [18. Dog](https://www.inaturalist.org/observations/150579446) | 6 + M | 6 | 3 | 3 |

The horse changes from a correct prediction at 800/s to deer at 950/s. The dog is
correct at both rates. For a larger sample, open [contest.html](contest.html) or
[run your own photos](#run-the-simulated-chip-on-your-own-photos). The [photo study](photo-study.md)
covers a separate evaluation of unfamiliar photos.

## How it works

The network has six convolutional layers. It can predict after layers 3, 4 and 6.
A second pass over a mirrored copy provides a fourth processing option.

| Exit | Work done | Cycles | Time at 125 MHz |
|---|---|---:|---:|
| 1 | 3 layers | 67,838 | 0.54 ms |
| 2 | 4 layers | 106,322 | 0.85 ms |
| 3 | All 6 layers | 143,685 | 1.15 ms |
| 4 | All 6 layers, then a second look at the mirrored photo | 282,620 | 2.26 ms |

The host selects `four` once. The FPGA samples pressure at 10,402 and 20,805 clocks from the
start of inference and checks for live activity again at each decision.

| Traffic | Policy |
|---|---|
| Quiet | Run six layers and add the scores from a mirrored pass. |
| Moderate | Run six layers once if the next transfer comes late. |
| Heavy | Allow a confident answer at layer 3 or 4, otherwise finish layer 6. |
| Extreme | Take a confident layer 3 answer or stop at layer 4 regardless of confidence. |

The [control logic and timing derivation](four-level.md) explain how the cutoffs depend on
the 125 MHz core and 25 MHz SPI. The [original slider](slider.html) shows the older Auto policy.

## Results

### Accuracy under load

Correct answers as a percentage of all 3,116 offered STL-10 test photos. Each policy sees the
same arrivals and photo order in Verilator. Each drop counts as incorrect. Single always runs
six layers once. Auto permits confidence exits whenever busy. Capped also stops at layer 4
when busy. Four-level uses the two cutoffs.

| Offered traffic | Single | Auto | Capped | Four-level |
|---|---:|---:|---:|---:|
| 250/s | 81.19% | 82.06% | 82.06% | **82.06%** |
| 430/s | 81.19% | 82.06% | 82.06% | **82.06%** |
| 500/s | 81.19% | 81.19% | 81.19% | **81.19%** |
| 600/s | 81.19% | 80.26% | 75.99% | **81.19%** |
| 700/s | 81.19% | 80.20% | 76.12% | **81.19%** |
| 800/s | 81.19% | 80.20% | 76.12% | **81.19%** |
| 900/s | 67.88% | 79.14% | 76.12% | **79.59%** |
| 950/s | 54.24% | 63.32% | 76.12% | **76.12%** |
| 1,000/s | 54.24% | 63.32% | 76.12% | **76.12%** |
| Bursts at 250 and 950/s | 67.81% | 73.04% | 79.24% | **79.24%** |
| Random, 500/s mean | 64.47% | 70.25% | 77.41% | **77.95%** |

At 950/s, four-level got 399 more correct answers than Auto while accuracy on answered photos fell
from 80.63% to 76.12%. Capped tied four-level at that rate but lost 158 correct answers at 800/s.
At 800/s four-level matched Single, with mean arrival-to-answer time of 2.134 ms versus Auto's
1.861 ms. The policies were explored on these same photos.

See the [44 RTL runs](../build/verified_four.json), [latencies and reshuffles](four-level.md#open-loop-traffic)
and [original Auto comparison](../build/verified_governor.json).

### Alternating traffic

In the [100 paired trials](../experiments/alternating.csv) on the released weights, we shuffled the same 3,116 photos
and alternated 50-image blocks at 800 and 950 offers/s. Four-level averaged 2,452.08 correct answers and Capped
averaged 2,372.06. Both accepted every photo. The extra 80.02 correct answers cost 0.196 ms in mean latency.
The [reproduction instructions](../experiments/) explain how we checked
the timing model against all 44 RTL runs. The 555-photo study below uses a different model and data.

### Open Images V7

1,000 photos from Open Images V7, 250 per class. The selection rules were fixed before any result was seen, and the set
is used only for reporting.

| Mode | Correct | 95% interval |
|---|---:|---:|
| Careful | **86.8%** | 84.6 to 88.8% |
| Fast | 83.9% | 81.5 to 86.0% |

In careful mode, cats and deer score 88.8%, horses 87.2% and dogs 82.4%. Some photos labelled deer show antelope, and 16
of the 1,000 closely resemble a training photo. The [full results](../build/fresh_photos.json) include both crops.

### Fixed modes

The shared classifier also supports three fixed modes. On filtered STL-10, **Selective saves
37.4% of mean core time** compared with always mirroring, for five fewer correct answers in 3,116.

- **Adaptive** allows early exits and takes a second look at uncertain final answers.
- **Selective** always runs six layers and takes a second look only when the final margin is low.
- **Accuracy** always takes the second look.

| Mode | CIFAR-10 (3,662) | Mean compute | STL-10 (3,116) | Mean compute |
|---|---:|---:|---:|---:|
| Adaptive | 88.83% | 0.905 ms | 80.71% | 0.970 ms |
| Selective | 89.46% | 1.325 ms | 81.90% | 1.416 ms |
| Accuracy | 89.57% | 2.261 ms | 82.06% | 2.261 ms |

These test sets leave out photos that closely resemble a training photo (thumbnail correlation above 0.90). Counts with
and without that filter are in [`build/verified_modes.json`](../build/verified_modes.json).

### Throughput over SPI

Pin-level simulation of the full design driven by the Raspberry Pi driver, using 64 photos. It excludes camera capture,
preprocessing and host scheduling, so a real Pi may be slower.

| Mode | Round trip | One at a time | Streamed |
|---|---:|---:|---:|
| Adaptive | 2.048 ms | 488 photos/s | 828 photos/s |
| Selective | 2.483 ms | 403 photos/s | 693 photos/s |
| Accuracy | 3.320 ms | 301 photos/s | 439 photos/s |

The [four-level pin simulation](../build/verified_spi_four.json) also streams these images with
the driver waiting for free banks. Both tested SPI clock alignments reached 956.2 photos/s
and produced 19 layer 3 answers, 44 layer 4 answers and one mirrored result.

### FPGA implementation

Vivado 2025.2, XC7S25CSGA225-1, after routing at 125 MHz.

| Resource | Used | Available | Use |
|---|---:|---:|---:|
| LUT | 11,160 | 14,600 | 76.44% |
| Registers | 11,087 | 29,200 | 37.97% |
| DSP48E1 | 73 | 80 | 91.25% |
| Block RAM (36 Kb) | 39 | 45 | 86.67% |

Worst setup slack is +0.272 ns and worst hold slack is +0.032 ns with zero failing endpoints.
Vivado estimates 0.661 W with medium confidence. The [implementation reports](../vivado/out_po16_four)
and [comparison against Auto](../vivado/SUBMISSION.md) describe the constraints and power assumptions.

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

- **Compute.** One engine of 128 int8 multiply-accumulates per cycle is reused for every layer. Eight lanes use DSP
  blocks and eight use LUTs.
- **Memory.** About 110,000 weights sit in on-chip memory, with no external RAM and no processor in the loop.
- **Overlap.** Two input banks let one photo arrive while the previous one is being classified.
- **Pooling.** The 2×2 max-pooling is fused into the engine, so full-size feature maps are never stored before pooling.

| Layer | Operation | Output | Weights |
|---|---|---|---:|
| 1 | 3×3 conv | 32×32×16 | 432 |
| 2 | 3×3 conv, pool | 16×16×32 | 4,608 |
| 3 | 3×3 conv | 16×16×32 | 9,216 |
| | *Exit 1* · 4×4 bins, fully connected | 4 | 2,048 |
| 4 | 3×3 conv, pool | 8×8×64 | 18,432 |
| | *Exit 2* · 2×2 bins, fully connected | 4 | 1,024 |
| 5 | 3×3 conv | 8×8×64 | 36,864 |
| 6 | 3×3 conv, pool | 4×4×64 | 36,864 |
| | *Exits 3 and 4* · global sum, fully connected | 4 | 256 |

The network is trained in PyTorch with quantization-aware training and distilled from a ResNet-18 teacher.

## Verification

We compare the Python integer reference model, the RTL in Verilator, and
the full SPI system in Verilator and Icarus Verilog.

| Check | Coverage | Script |
|---|---|---|
| Fixed modes | 7,200 photos in 3 modes: class, exit, margin and scores | `twin/verify_modes.py` |
| Load governor | 11 traffic patterns, 4 modes, 3,116 photos each, plus 405 arrival offsets around the decision points | `twin/verify_governor.py` |
| Fresh photos | 1,000 photos, 2 crops, 2 modes | `twin/verify_fresh.py` |
| SPI pins | The real Pi driver against the full design, including mode changes | `twin/verify_spi.py` |
| Malformed traffic | Bad transfers, queued photos and threshold writes during inference | `sim/run_core.py --top --stress` |
| Original slider timing | 37,392 photo checks against the RTL under changing traffic | `twin/verify_slider.py` |
| Four-level offline demo | 64 photos across 5 schedules and 6 policies | `twin/contest.py --rtl` |
| Photo rehearsal | First visible observation per class with both classifier heads in mirrored mode | `sim/check_rehearsal.py` |

Each archived FPGA build includes a `MANIFEST.sha256` of the sources used. Check the four-level build here.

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
| Python 3.12 and [`requirements.txt`](../requirements.txt) | Everything below |
| [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) in `~/tools/oss-cad-suite` | Verilator and Icarus simulation |
| WinLibs MinGW-w64 (`winget install BrechtSanders.WinLibs.POSIX.UCRT`) | Compiling the simulators |
| Node.js | `twin/verify_slider.py` only |
| Vivado 2025.2 with Spartan-7 support | FPGA builds only |

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

### Run the simulated chip on your own photos

For a local report from a folder, use `python twin/contest.py --images DIR --out build/contest.html`.
This uses the integer and traffic models. Add `--rtl` after building the Verilator twin to verify the
generated report. For the live Verilator demo, use these commands.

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
`https://storage.googleapis.com/openimages/v5/` in `data/openimages` as `validation-bbox.csv` and `test-bbox.csv`.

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

[`docs/replay.html`](replay.html) is a second offline page that compares the fixed modes photo by photo.

### Build for the FPGA

For the released design use the [isolated 16-lane build](../vivado/SUBMISSION.md). The legacy command below compares two engine widths.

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
python3 zero7_cnn.py --mode four --images DIR --stream        # requires the four-level bitstream
python3 zero7_cnn.py --mode accuracy --bench 1000
```

## SPI interface

SPI mode 0, most significant bit first, up to 25 MHz for writes. The driver reads status at 5 MHz. The first byte of each
transaction selects the command.

| Command | Payload | Action |
|---|---|---|
| `0x01` | 3,072 bytes, RGB, row by row | Send a photo |
| `0x03` | 4 bytes | Score margin needed for exit 1 |
| `0x04` | 4 bytes | Score margin needed for exit 2 |
| `0x05` | 4 bytes | Take the second look when the final margin is below this |
| `0x06` | 4 bytes | `0` = Auto, `4` = four-level governor, `0x7FFFFFFF` = off (default) |
| Other | None | Read status only |

Multi-byte values are little-endian. `0x7FFFFFFF` disables a threshold. Every transaction also returns a 16-byte status
frame with the class, exit, cycle count and margin. The full layout is at the top of [`rtl/zero7_top.v`](../rtl/zero7_top.v).

## Repository layout

| Path | Contents |
|---|---|
| `rtl/` | Verilog CNN core, SPI receiver and top level. `gen/` holds the generated weights and layer table |
| `train/` | Training, quantization, integer reference model, calibration and evaluation |
| `twin/` | Verilator simulators, demos and verification scripts |
| `sim/` | Icarus testbenches and power simulation |
| `vivado/` | Build scripts, reports and bitstreams |
| `constraints/` | Pin and timing constraints |
| `host/` | Raspberry Pi driver and mode presets |
| `build/` | Trained weights and saved results |
| `docs/` | Offline demo pages, traffic replays and photo study |
| `experiments/` | Alternating workload replay and results for 100 trials |
| `candidate/` | Refitted model, field study, simulated workload comparisons and separate Vivado build |
| `ref/` | Files supplied by the contest organisers |

## Limitations

- **No board measurements.** Signal integrity, real power and Raspberry Pi scheduling are untested.
- **Accuracy under load.** The layer 4 cap can admit low-confidence predictions. Capped ties four-level on some workloads.
- **Little spare room.** Timing slack is small and most DSP and memory blocks are in use.
- **Unfamiliar photos.** Cat/dog swaps account for 206 of 559 errors on filtered STL-10 in Accuracy mode. The [separate field-photo rehearsal](photo-study.md) also shows difficulty with small and partly visible animals.
- **Four classes only.** The network always picks one of the four, even when the photo shows something else.

## Candidate weights for unfamiliar photos

**[Verified candidate at 125 MHz](../candidate/verified-a60dd4b/)** ·
[Bitstream and Pi driver](../candidate/verified-a60dd4b/Aeglos-a60dd4b-fpga.zip) ·
[Complete build and verification archive](../candidate/verified-a60dd4b/Aeglos-a60dd4b-full.zip)

[Rebuild instructions](../candidate/DEPLOY.md) · [Study and regressions](../candidate/README.md) ·
[Traffic, SPI and controller cost](../candidate/analysis/README.md) ·
[Offline zoom and traffic demo](zoom.html) · [Vivado build kit](../candidate/Aeglos-Richard-Vivado-v2.zip)

On 555 held-out iNaturalist photos, the released weights got 348 right, new weights got 378
and new weights with host zoom got 400. On 3,116 older JPEG thumbnails the new weights lost
13 correct answers. The candidate passed routing and simulation. Mirrored accuracy fell from 89.57% to 85.28% on filtered CIFAR and from 82.06% to 77.70% on filtered STL.
The regular build and results above use the released weights.

For the live demonstration, download and open **zoom.html**. Switch from **Photo zoom** to
**Traffic** and choose **Bursts · 800 ↔ 950 / s**. Click any exit to inspect a decision.
The interactive page replays integer-model scores for 20 examples. The separate 555-photo
analysis found 29.82 more correct answers per stream on average than the congestion cap
over 100 permutations at those alternating rates. Both policies tied at 250 ↔ 950 / s.
All traffic results are simulated.
