# How the four-level governor spends time

The candidate adds a timing check to Auto. For example, when photos arrive every 1.25 ms,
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
| `four` | Timed early exits and congestion cap, register `0x06 = 4` | **Requires a rebuild** |

The older bitstream treats value 4 as Auto. Use the [Vivado checklist](../vivado/SUBMISSION.md)
before attributing area, timing or power to this candidate.

## Open-loop timing replay

Correct out of 3,116 offered STL-10 photos. Each drop counts as incorrect. These are **event-model
estimates** from the recorded decisions in [the traffic slider](slider.html). The policies were
explored on these data. They need independent evaluation for any generalization claim.

| Traffic | Single | Auto | Capped | Four-level | Drops, Auto → four-level |
|---|---:|---:|---:|---:|---:|
| 250/s | 2,530 | 2,557 | 2,557 | 2,557 | 0 → 0 |
| 800/s | 2,530 | 2,499 | 2,372 | 2,530 | 0 → 0 |
| 900/s | 2,115 | 2,466 | 2,372 | 2,480 | 40 → 0 |
| 950/s | 1,690 | 1,973 | 2,372 | 2,372 | 669 → 0 |
| 50-photo bursts at 250 and 950/s | 2,113 | 2,276 | 2,469 | 2,469 | 334 → 0 |
| Random, 500/s mean | 2,009 | 2,189 | 2,412 | 2,429 | 415 → 40 |

At 800/s the four-level policy takes **2.134 ms** on average from arrival to answer, up from
1.861 ms. At 950/s, accuracy among answered photos falls from **80.63% to 76.12%**. The gain
of 399 correct answers comes from processing more inputs. The [CSV](traffic_replay.csv) includes
both denominators, drop counts, exit counts, mean latency and 95th percentile latency.

In 100 paired reshuffles each of the burst and random schedules, four-level beat Auto on
correct answers in all 200. It tied Capped on every burst shuffle. On random arrivals it beat
Capped 96 times, tied once and lost three times. Shuffling reuses the same photos.

## Reproduce

Run from the repository root. The replay needs NumPy. Pin tests also use Pillow and Icarus Verilog.
The included photos suffice.

```bash
python twin/test_traffic.py
python twin/check_traffic.py > build/traffic_replay.csv
python twin/check_traffic.py --shuffles 100 > build/traffic_shuffles.csv
python sim/check_governor.py
```

Run 0 uses the original order and verifies the saved Auto, Fast and Accuracy counts for every
workload. Later runs shuffle photo order and resample the random schedule. The SPI check exercises
nine pairs at four rates, comparing every emitted class, exit, cycle count, margin and head logit
with the integer model. These are directed pin simulations. Full 3,116-image verification of the
candidate in Verilator, a new Vivado run and physical measurements remain separate.
