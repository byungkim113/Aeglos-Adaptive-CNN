# How the four-level governor spends time

The four-level governor adds a timing check to Auto. For example, when photos arrive every 1.25 ms,
a full six-layer pass takes 1.149 ms and can overlap the next transfer. Giving up layers
at that rate saves latency but can lose a correct prediction. At 950 photos/s the link
and the two input banks leave less room, and a confident answer can free a bank in time.

## Control decisions

Write the `four` preset once. The FPGA uses the next accepted transfer or occupied input bank.
The host supplies no rate estimate. The four cases assume the checked-in six-layer, 16-lane
configuration, a 125 MHz core and 25 MHz image writes.

| Traffic observed during this photo | Allowed work |
|---|---|
| Quiet at the final head | Six layers and a mirrored pass |
| Activity at the final head, absent at the early cutoff | Six layers once |
| Active at the early cutoff, quiet at the earlier cap cutoff | Exit at layer 3 or 4 if confident, otherwise layer 6 |
| Active at both cutoffs | Exit at layer 3 if confident, otherwise answer at layer 4 even with a low margin |

A full pass takes 143,685 cycles. The next 3,072-byte payload needs at least 122,880 clocks.
Their difference gives the early cutoff of **20,805 cycles** after compute starts. For regularly
spaced arrivals, two intervals shorter in total than one transfer plus one full pass can leave
both banks occupied at the third arrival. The cap cutoff uses half the difference, **10,402
cycles**. This is a heuristic for uneven traffic. Both early decisions recheck live activity.
An in-progress mirrored pass still finishes. The next frame samples the mode anew.

### Host presets

Use `--mode` in [the Pi driver](../host/zero7_cnn.py) with `--images DIR --stream`.
The host waits for free banks. The open-loop replay below deliberately keeps offering images.

| Preset | Behavior | Works with existing Auto bitstream |
|---|---|---|
| `single` | Six layers once, even on a quiet link | Yes |
| `steady` | Six layers once when busy and both views when quiet | Yes |
| `auto` | Confidence exits whenever busy | Yes |
| `capped` | Auto with the second exit threshold set to zero | Yes |
| `four` | Timed early exits and congestion cap, register `0x06 = 4` | No |

Use the [four-level bitstream](../vivado/out_po16_four/zero7_cnn.bit) for `four`. The older
bitstream treats value 4 as Auto. The [routed build](../vivado/SUBMISSION.md) meets 125 MHz
with 73 DSPs, 39 block RAM tiles and 11,160 LUTs.

### Streaming with the Pi driver

The [pin simulation](../build/verified_spi_four.json) ran the Pi driver against `zero7_top`
using the first 64 STL-4 test photos in dataset order. With 25 MHz writes and 5 MHz status reads,
the driver streamed **956.2 photos/s** in four-level mode and **906.3 photos/s** in Auto.
The driver waits for free banks. These rates exclude physical delays and host scheduling.

At both SPI clock alignments, four-level took exit 1 on 19 photos and exit 2 on 44.
The last photo got both views. When sent individually, all 64 got both views. The test
also checks aborted transfers and switching back to Adaptive. This is a throughput check
on a small batch. The open-loop comparison below measures the cost of missed arrivals.

## Open-loop traffic

The [Verilator core report](../build/verified_four.json) covers 11 schedules and four policies.
All 44 runs matched the event model on which photos were dropped and which exit answered.
Every returned class, margin and cycle count matched the integer reference and expected
exit timing. The separate two-frame sweep tested 405 arrival offsets and reached all four exits.

The table counts correct answers out of 3,116 offered STL-10 photos, with each drop counted
as incorrect. Each policy sees the same order and arrival schedule. We explored the policies
on these photos, so these results need independent evaluation before generalizing to new data.

| Traffic | Single | Auto | Capped | Four-level | Drops, Auto → four-level |
|---|---:|---:|---:|---:|---:|
| 250/s | 2,530 | 2,557 | 2,557 | 2,557 | 0 → 0 |
| 430/s | 2,530 | 2,557 | 2,557 | 2,557 | 0 → 0 |
| 500/s | 2,530 | 2,530 | 2,530 | 2,530 | 0 → 0 |
| 600/s | 2,530 | 2,501 | 2,368 | 2,530 | 0 → 0 |
| 700/s | 2,530 | 2,499 | 2,372 | 2,530 | 0 → 0 |
| 800/s | 2,530 | 2,499 | 2,372 | 2,530 | 0 → 0 |
| 900/s | 2,115 | 2,466 | 2,372 | 2,480 | 40 → 0 |
| 950/s | 1,690 | 1,973 | 2,372 | 2,372 | 669 → 0 |
| 1,000/s | 1,690 | 1,973 | 2,372 | 2,372 | 669 → 0 |
| 50-photo bursts at 250 and 950/s | 2,113 | 2,276 | 2,469 | 2,469 | 334 → 0 |
| Random, 500/s mean | 2,009 | 2,189 | 2,412 | 2,429 | 415 → 40 |

Four-level tied or beat Auto on total correct answers across all 11 schedules. Capped
matched four-level at 950/s, 1,000/s and during bursts. Under random arrivals Capped
dropped 14 fewer photos but got 17 fewer correct answers.

At 800/s the four-level policy takes **2.134 ms** on average from arrival to answer, up from
1.861 ms. At 950/s, accuracy among answered photos falls from **80.63% to 76.12%**. The gain
of 399 correct answers comes from processing more inputs. With random arrivals the governor
still drops 40 photos, and mean latency rises from 2.67 to 2.75 ms. The [event replay](traffic_replay.csv)
uses recorded decisions from [the slider](slider.html) and includes both denominators, drop
counts, exit counts, mean latency and 95th percentile latency.

In 100 paired event-model reshuffles each of the burst and random schedules, four-level beat Auto on
correct answers in all 200. It tied Capped on every burst shuffle. On random arrivals it beat
Capped 96 times, tied once and lost three times. Shuffling reuses the same photos.

## Photo demo

Open [contest.html](contest.html) locally in a browser. The page embeds 64 photos and works
offline. Change the input rate and watch the highlighted layers, class scores, core cycles and
time to answer. Photo 2 at 900/s and 950/s shows a low-margin dog going from six layers to four.
The last image receives a mirrored pass whenever the link has gone quiet. Playback is deliberately
slow. The short demo switches rates every eight images in burst mode, while the 3,116-photo
study above uses 50-image blocks.

To generate a new page, run the following from the repository root with NumPy and Pillow.

```bash
python twin/contest.py --images DIR --out build/contest.html
python twin/contest.py --images DIR --fit pad --out build/padded.html
```

Omit `--images DIR` to use the 64 embedded examples. A flat folder works without labels.
Use subfolders named `cat`, `dog`, `deer` and `horse` for scoring. The script prints a text
summary and embeds the file names, thumbnails and results in the local HTML. Keep private
validation photos and pages local. The default uses centered squares and Pillow BOX resizing.
Padding preserves more of a wide scene. The Pi driver uses OpenCV area resizing, so compare
identical 32×32 pixels when checking agreement across tools.

By default, the integer model computes the scores and the two-bank timing model schedules the
answers. Append `--rtl` with a rebuilt Verilator twin to cross-check every schedule before
writing the page. A stale DLL, unexpected drop, wrong exit, differing class, margin or cycle
count, mismatched final logits or a time discrepancy over two cycles should stop the comparison.
Reported milliseconds use the assumed clock. Local generation time appears separately in the terminal.

### Which photo settings help?

For isolated photos, [Selective](../build/verified_modes.json) got 2,552/3,116 correct at
1.416 ms mean core time. Always mirroring got 2,557 at 2.261 ms. The selective retry saves
37.4% of mean core time for five fewer correct answers.

A separate experiment mirrored every image initially predicted as cat or dog. Using saved
predictions, this reduced cat/dog swaps from 202 to 195 relative to a single pass, but only
got 2,537 correct in 1.702 ms of estimated mean compute. Selective is faster and more accurate
on this sample. The class-specific experiment remains a software comparison.

[Robustness diagnostics](robustness.csv) use 64 previously seen 32×32 photos with both views.
Center cropping scored 51/64 originally, 50 with 55% brightness, 38 with five-pixel horizontal
motion blur, 41 with quality-20 JPEG and 49 after shifting right four pixels. On a 48×32 gray
canvas with the photo aligned right, both center and pad got 45. Keep center cropping as the
default. The [separate photo rehearsal](photo-study.md) checks the same conditions on larger
source images, compares center cropping with padding and tests a new final classifier.

## Reproduce

Run from the repository root. The replay needs NumPy. Pin tests also use Pillow and Icarus Verilog.
The included photos suffice.

```bash
python twin/test_traffic.py
python twin/test_contest.py
python twin/robustness.py > build/robustness.csv
python twin/robustness.py --retry-study
python twin/check_traffic.py > build/traffic_replay.csv
python twin/check_traffic.py --shuffles 100 > build/traffic_shuffles.csv
python sim/check_governor.py
iverilog -g2012 -DSIM -I rtl/gen -s tb_cutoffs -o build/cutoffs.vvp sim/tb_cutoffs.v rtl/cnn_core.v
vvp -n build/cutoffs.vvp
```

Run 0 uses the original order and verifies the saved Auto, Fast and Accuracy counts for every
workload. Later runs shuffle photo order and resample the random schedule. The SPI check exercises
nine pairs at four rates, comparing every emitted class, exit, cycle count, margin and head logit
with the integer model. The separate cutoff bench tests the two adjacent cycles on each boundary,
reset, a mid-frame mode write and an aborted transfer. These tests require no physical board.

### Full RTL checks

Use the Windows Verilator environment and STL-10. The core comparison also requires the
overlap audit files. Build both simulators after changing the RTL or ROMs.

```bash
bash twin/build.sh
bash twin/build_spi.sh
.venv/Scripts/python twin/verify_governor.py --four --workers 6
.venv/Scripts/python twin/verify_spi.py --four
.venv/Scripts/python twin/contest.py --rtl --out build/contest.html
```

The core test sweeps arrivals around both cutoffs and the last head and compares Four, Auto,
Capped and Single on all loads. The pin test drives SPI through the host driver. Both scripts
write separate candidate reports and leave the original Auto reports in place.
