# ZERO7 adaptive-exit CNN: LSI Design Contest 2027, Class 1 Level 3

A bit-exact int8 CNN accelerator for cat / dog / deer / horse (32×32) on the Spartan-7 XC7S25 (ZERO7 HAT on a
Raspberry Pi 5), with confidence-gated early exits after layers 3, 4 and 6 (spatial-bin heads) and a mirrored retry for images
that are still uncertain at the end (exit 4).

## Runtime modes

The same six-layer, 16-lane design supports three policies. **Adaptive** can stop after layer 3 or 4
and retries uncertain final predictions. **Selective** runs all six layers, then mirrors only when
the final margin is below 76,303. **Accuracy** always runs the original and its mirror. Exit 4
means that the FPGA added the two final score vectors before choosing a class.

| Mode | CIFAR-10 correct (3,662) | Mean core time | STL-10 correct (3,116) | Mean core time |
| --- | ---: | ---: | ---: | ---: |
| Adaptive | 88.83% | 0.905 ms | 80.71% | 0.970 ms |
| Selective | 89.46% | 1.325 ms | 81.90% | 1.416 ms |
| Accuracy | 89.57% | 2.261 ms | 82.06% | 2.261 ms |

The Verilator twin matched the integer reference on all 7,200 images in **all three modes** for class, exit,
margin and returned logits. Accuracy mode used 282,620 cycles per image. Times use the
[routed 125 MHz clock](vivado/out_po16/impl_timing.rpt) and exclude transfers, preprocessing and
simulation overhead. There are no physical board measurements.

The table excludes images with thumbnail correlation above 0.90 against any audited training pool.
This heuristic can miss duplicates or flag distinct images. On the retained STL-10 photos, switching
from adaptive to selective corrected 77 errors and introduced 40. Switching from selective to accuracy
corrected another 10 and introduced 5. The latter difference is small. The main benefit of selective
is lower mean compute time. Its 95th percentile is still 2.261 ms. See the [full and filtered counts](build/verified_modes.json).

The selective threshold comes from the lower quartile of the final score margins on 2,000 calibration
images withheld by the training script. That gives 500 retries without using labels. The actual
retry rate depends on the input, reaching 23.94% on the filtered STL-10 subset.

### Auto mode: depth set by link load

With the load governor on (`--mode auto`, SPI command `0x06`), the FPGA picks the depth for each frame. On an idle
link every image gets the full network and the mirrored second look. While another frame is arriving or waiting, the
confidence exits are allowed and the second look is skipped. The host does nothing per frame.

Share of **all offered** images classified correctly (dropped frames count as wrong), 3,116 filtered STL-10 images,
real RTL with open-loop arrivals timed as 25 MHz SPI writes:

| Arrivals | Auto | Fast, no mirror | Adaptive | Accuracy |
|---|---:|---:|---:|---:|
| 250/s and 430/s | 82.06% | 80.20% | 80.71% | 82.06% |
| 500/s | 81.19% | 80.20% | 80.71% | 68.36% |
| 600/s | 80.26% | 80.20% | 80.20% | 58.76% |
| 800/s | 80.20% | 80.20% | 74.78% | 45.73% |
| 950/s | 63.32% | 63.03% | 59.60% | 37.90% |
| Bursts, 250 and 950/s | 73.04% | 71.82% | 70.31% | 60.30% |
| Random, 500/s mean | 70.25% | 70.19% | 68.61% | 51.89% |

"Fast, no mirror" (adaptive exits with the retry off) is the strongest fixed rival. Auto gains about 1.9 points on it
when the link is quiet and ties it under load. No fixed setting does both. The link itself saturates near 1,000
images/s. The rule was chosen on 2,000 withheld calibration images (`train/governor_study.py`). Cancelling a second
look already under way was tried and removed because it did not help.

Every governed answer matched the integer reference at its reported exit, including 405 second-frame arrival offsets
around the decision points (`twin/verify_governor.py`, [results](build/verified_governor.json)). The 16-lane build
meets 125 MHz with +0.132 ns setup slack, 11,695 LUT (80.1%), 73 DSP and 39 BRAM
([reports](vivado/out_po16_gov)). The earlier build without the governor stays in `vivado/out_po16`.

### Try the demo

```bash
.venv/Scripts/python twin/demo.py --camera --mode adaptive   # M switches modes, Q quits
.venv/Scripts/python twin/demo.py --images DIR --mode accuracy --show
.venv/Scripts/python twin/demo.py --images DIR --compare      # per-image changes and mean compute
python3 host/zero7_cnn.py --mode selective --images DIR --stream  # Pi, ordered batch output
python3 host/zero7_cnn.py --mode accuracy --bench 1000       # Pi with host/modes.py alongside
python3 host/zero7_cnn.py --mode adaptive                     # restore v3e thresholds
```

The twin defaults to adaptive. The Pi retains the board settings when both `--mode` and `--thr` are
omitted. The three SPI threshold slots are `163932 116272 32209` for adaptive,
`2147483647 2147483647 76303` for selective and
`2147483647 2147483647 2147483646` for accuracy. The last slot uses the highest enabled retry
threshold because `2147483647` disables retries.

### SPI performance

The [pin-level results](build/verified_spi.json) use the first 64 four-class STL-10 test images in
dataset order. The Python Pi driver talks to Verilated `zero7_top` via simulated SPI. Each mode was
checked sequentially and streamed, with four images repeated at the other clock alignment. The 408
returned classes, exits and margins matched the integer reference, including in-order batch delivery.

| Mode | Mean sequential round trip | Sequential images/s | Streamed images/s |
|---|---:|---:|---:|
| Adaptive | 2.048 ms | 488 | 828 |
| Selective | 2.483 ms | 403 | 693 |
| Accuracy | 3.320 ms | 301 | 439 |

The model includes command bytes, 25 MHz image writes, 5 MHz status reads, 45 core cycles of overhead
per transaction, and pipeline fill and drain. The timing excludes initial mode setup, physical signal
delays, camera capture, preprocessing and host scheduling. The driver stops on a sequence gap because
only the latest result is readable. Physical Pi throughput may be lower.

```
train/   qcnn.py (model + QAT + integer export), train.py, golden.py (bit-exact reference), gen_rtl.py
rtl/     cnn_core.v (engine, buffers, heads, sequencer), spi_slave.v, zero7_top.v; gen/ = generated ROMs + layer table
sim/     tb_core.v (core), tb_top.v (full system via SPI), run_core.py (runs Icarus, compares with golden)
constraints/zero7_cnn.xdc   vivado/build.tcl   host/zero7_cnn.py (Raspberry Pi side)
ref/     organiser files (sample xdc/verilog/python, ZERO7 guides)
```

## Flow
```bash
# 1. train (CPU is enough: ~10-15 s/epoch on 20 cores)
.venv/Scripts/python train/teacher.py --out build/teacher2          # ResNet-18 teacher logits (held-out calib split)
.venv/Scripts/python train/train.py --epochs 60 --qat-epochs 15 --extra cinic,stl --kd build/teacher2/logits.npz --out build/v3/params.json
.venv/Scripts/python train/attach_heads.py --params build/v3b/params.json --exits 2:4,3:2,5:1     --kd build/teacher2/logits.npz --out build/params.json             # exit heads on the frozen integer trunk
.venv/Scripts/python train/calib_retry.py                            # mirrored-retry threshold (held-out split)
.venv/Scripts/python train/eval_robust.py                            # CIFAR-4 + STL-10 (benchmark only) accuracy
.venv/Scripts/python train/gen_rtl.py                                # ROMs + layer table -> rtl/gen
# 2. generate ROMs + layer table, then check RTL against golden (Icarus from OSS CAD Suite in ~/tools)
.venv/Scripts/python sim/run_core.py --n 8                 # core, bit-exact check
.venv/Scripts/python sim/run_core.py --n 2 --top --stress  # full system via SPI + malformed/oversize/streaming tests
# 3. Vivado 2025.2 (synthesis report = mandatory deliverable)
bash vivado/run_all.sh                                     # 8- and 16-lane builds -> vivado/out_po*/
# 4. on the Pi 5 (SPI enabled):
python3 host/zero7_cnn.py --mode adaptive --images /media/sd/val
```

## No board? Digital twin (the exact RTL, cycle-accurate, on your PC)
```bash
bash twin/build.sh                                  # Verilator + MinGW g++ -> build/twin/cnn_twin.dll
.venv/Scripts/python twin/verify_all.py             # RTL == golden on all 4000 test images + latency stats
.venv/Scripts/python twin/demo.py --camera          # webcam live demo with overlay
.venv/Scripts/python twin/demo.py --images DIR      # e.g. the organisers' validation images (cat/ dog/ ... => accuracy)
```

### Reproduce the mode comparison

Start with the six-layer weights, matching RTL and a built twin. The audit needs the local CIFAR-10,
CINIC-10 and STL-10 data. Repeat it if those datasets or their ordering change.

```bash
.venv/Scripts/python train/audit_overlap.py
.venv/Scripts/python train/calib_selective.py   # prints the threshold, leaves ROMs untouched
.venv/Scripts/python twin/verify_modes.py --workers 4
bash twin/build_spi.sh                         # Git Bash on Windows
.venv/Scripts/python twin/verify_spi.py
.venv/Scripts/python twin/showcase.py            # open build/showcase.html offline
.venv/Scripts/python twin/test_modes.py -v
.venv/Scripts/python sim/run_core.py --n 2 --top --stress --mode accuracy --clkmhz 125 --sclk 20,20 --sclk-status 100,100
```

The last command tests the SPI path in Icarus with 25 MHz writes and 5 MHz reads, including
malformed transfers, queued frames and a threshold update during inference. Simulation builds
its own tables under `sim/out` to preserve the routed inputs.

The offline replay embeds 32×32 inputs and RTL predictions. To replay a local folder, use
`twin/showcase.py --images DIR --out build/local.html`. Parent folder names supply optional labels.
The lower table always uses the saved benchmark results. Use `node twin/test_showcase.cjs` with
Playwright and Chrome to test the default replay.

### Traffic-slider demo

```bash
.venv/Scripts/python twin/verify_governor.py --workers 12   # RTL results shown in the chart
.venv/Scripts/python twin/slider.py                         # open build/slider.html offline
.venv/Scripts/python twin/verify_slider.py                  # page timing == RTL under moving traffic (needs Node)
```

The page sends the same photos to three chips: self-switching, always fast and always careful. It replays recorded
answers with a timing model. It is a simulation, not a board.

### Fresh photo test

Put the Open Images V7 `validation-bbox.csv` and `test-bbox.csv` in `data/openimages`, from
`https://storage.googleapis.com/openimages/v5/{validation,test}-annotations-bbox.csv`. The set is for reporting only.

```bash
.venv/Scripts/python train/fetch_openimages.py   # 250 photos per class, rules fixed in the script
.venv/Scripts/python train/eval_fresh.py         # integer model -> build/fresh_photos.json
.venv/Scripts/python twin/verify_fresh.py        # the same photos through the RTL
```

On 1,000 photos: careful 86.8% (95% interval 84.6 to 88.8%), fast without the mirrored look 83.9%. Some photos that
Open Images labels deer show antelope, and 16 closely resemble a training image at thumbnail size.

## Installing Vivado (needed for the mandatory XC7S25 synthesis report)
1. Create a free AMD account, then download the **Vivado 2025.2 Unified Web Installer (Windows)** from AMD's
   Downloads page.
2. In the installer pick **Vivado → Vivado ML Standard** (free) and under devices tick **only 7 Series → Spartan-7**
   (keeps the install around 30 GB instead of 100+). Default path `C:\AMDDesignTools\2025.2\Vivado`.
3. Then from the repo root in a terminal: `C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat -mode batch -source vivado/build.tcl`
