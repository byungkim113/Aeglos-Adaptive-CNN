![Aeglos — Adaptive CNN inference on a Spartan-7 FPGA at 125 MHz](docs/figures/aeglos.svg)

**[Try the offline demo](docs/zoom.html)** · **[Explore the RTL](rtl/cnn_core.v)** · **[Download the FPGA build](build/zero7-four-518b0c3.zip)** · **[Engineering guide](docs/engineering.md)**

Aeglos classifies cats, dogs, deer and horses on a Spartan-7 FPGA. **The arrival of the next photo helps decide how much work to spend on the current one.** With time to spare, the chip checks a mirrored view. As traffic rises, it can answer after just three of the six convolutional layers.

Two input banks let the FPGA receive one image over SPI while it classifies another. The host selects the four-level controller once. The FPGA then chooses a path for each image without a host estimate of the input rate.

## Watch the same photos at four speeds

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/figures/inference.png">
  <img src="docs/figures/inference.gif" width="1440" alt="Simulation of four images at 250, 800, 900 and 950 photos per second. At 900, the cat uses six layers, the dog uses three, and the deer and horse use four. The horse is misclassified as a deer.">
</picture>

At 900 photos/s the dog takes **0.543 ms** of core time. The cat needs **1.149 ms**. The horse shows the cost of answering early. Layer 4 predicts deer, while a full pass at 800 photos/s gets it right. [View the still frame and photo sources](docs/figures/).

**To try it yourself**, download [`zoom.html`](docs/zoom.html) using GitHub’s **Download raw file** button and open it in a browser. Choose **Traffic → Released weights → 900 / s**. Select an exit to inspect the scores, latency and six policies. The 20 examples run offline with no board or installation.

## What changes under load?

We offered the same 3,116 filtered STL-10 photos to four policies in Verilator. **Six once** runs every layer once. **Auto** allows confidence exits whenever the link is busy. **Capped** also stops by layer 4 when busy. **Four-level** uses transfer timing to decide when to apply those limits.

![At 800 photos per second, Four-level and Six once each get 2,530 correct. At 950, Four-level and Capped each get 2,372 correct without drops. Auto gets 1,973 correct and drops 669.](docs/figures/outcomes.svg)

At **800 photos/s**, keeping all six layers available gives Four-level 158 more correct answers than Capped. At **950 photos/s**, the two tie. Four-level handles 669 photos that Auto drops and gets **399 more correct overall**. Accuracy among answered photos falls from 80.63% with Auto to 76.12% with Four-level.

### When traffic alternates

We alternated 50-photo blocks at 800 and 950 photos/s and shuffled the same 3,116 inputs 100 times. Each policy saw the same order in each trial.

| Timing-model replay | Mean correct per stream | Mean drops | Mean latency |
|---|---:|---:|---:|
| Capped | 2,372.06 | 0 | 1.745 ms |
| Four-level | **2,452.08** | 0 | 1.940 ms |

Four-level gained **62 to 104 correct answers in every trial**, averaging **80.02** more at a cost of **0.196 ms** per answer, calculated before rounding. These replays test sensitivity to photo order. With bursts at 250 and 950 photos/s, the two policies tied.

[All 44 RTL runs](build/verified_four.json) · [100 paired trials](experiments/alternating.csv) · [Reproduce the experiment](experiments/) · [Other traffic patterns](docs/four-level.md#open-loop-traffic)

## FPGA implementation

The [released design](vivado/out_po16_four/) uses the original weights and four-level controller at `af4cb36`. One engine performs up to 128 integer multiply-accumulates per cycle. All 109,744 weights fit on chip.

| Spartan-7 XC7S25CSGA225-1 | Result |
|---|---|
| Routed clock | **125 MHz** with +0.272 ns setup and +0.032 ns hold slack |
| Logic and memory | 11,160 LUTs · 11,087 registers · 73 DSPs · 39 block RAM tiles |
| Core time per photo | 0.543 ms at layer 3 to 2.261 ms with a mirrored pass |
| Individual photos, mirrored | 89.57% on filtered CIFAR-10 · 82.06% on filtered STL-10 · 86.80% on Open Images |

Vivado established fit and timing after routing. Classification, latency and throughput results come from simulation. We have no physical board measurements.

**Why keep the original weights?** A [separately routed refit](candidate/verified-a60dd4b/) raised accuracy from 62.70% to 68.11% on 555 held-out field photos, but lost accuracy on all three benchmarks above. Both builds are available for comparison.

## Run locally

Open `docs/zoom.html` directly after cloning. For your own image folder, the following commands use Python, NumPy and Pillow. Replace `path/to/photos` with a directory of JPEG, PNG, BMP or WebP files.

```sh
python3 twin/contest.py --images path/to/photos --out build/contest.html
python3 vivado/check_manifest.py vivado/out_po16_four/MANIFEST.sha256
```

Open `build/contest.html` to inspect each prediction. For accuracy totals, group images in `cat/`, `dog/`, `deer/` and `horse/` subfolders. The second command checks that the sources match the archived FPGA build.

[Architecture](docs/engineering.md#architecture) · [Training and simulation](docs/engineering.md#getting-started) · [SPI driver](host/zero7_cnn.py) · [Vivado reports](vivado/SUBMISSION.md)

---

**Team Aeglos** · 30th LSI Design Contest in Hokkaido · 2027 · Class 1, Level 3

Byung Kim, United States Air Force Academy · Richard Wang, University of Wisconsin–Madison

This repository preserves the development history of [our original contest project](https://github.com/Richard-Y-W/LSI_Design_Contest).
