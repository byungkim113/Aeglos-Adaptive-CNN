# What the four-level controller buys

**The controller earns its cost when the best depth changes during a stream.** With the candidate weights and 555 held-out field photos, six layers once matched it at 800/s. The congestion cap matched it at 950/s. When the load alternated between those rates, four-level averaged **29.82 more correct answers per 555 than the cap**, with zero drops for both across 100 reshuffles.

These are [timing-model replays](../../train/governor_study.py) at 125 MHz with 25 MHz SPI, two input banks and frozen integer scores. They reuse the [field sample](../README.md) and have no organizer photos or board measurements. We explored the 800↔950 test after observing the 250↔950 tie. The photos and policies stay fixed. The reshuffles test order sensitivity and do not provide 100 independent accuracy evaluations.

## Same photos and arrivals

The [complete table](policies.csv) has 198 rows covering two weight sets, nine policies and eleven schedules. The entries below give **correct answers out of all 555 offers** with the candidate. Drops count against this measure. The final columns give the four-level drop count and 95th percentile latency among answered photos, from scheduled arrival through queuing, SPI upload and the core. Host image processing, status reads and operating system overhead are excluded. The alternating workload uses 50-photo blocks.

| Offers/s | Six once | Fast | Auto | Capped | Four-level | Drops | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 250 | 368 | 355 | 378 | 378 | 378 | 0 | 3.245 |
| 800 | 368 | 355 | 355 | 311 | 368 | 0 | 2.133 |
| 900 | 308 | 339 | 341 | 311 | 346 | 0 | 2.172 |
| 950 | 244 | 272 | 276 | 311 | 311 | 0 | 1.834 |
| 250↔950 | 320 | 318 | 339 | 349 | 349 | 0 | 3.245 |
| Random, mean 500 | 293 | 296 | 300 | 329 | 337 | 10 | 4.158 |

Fast uses confidence exits with mirroring off. Auto allows early answers under load. Capped forces a decision by layer 4 under load. Four-level uses how soon the next transfer begins to decide whether to allow confidence exits or force the layer 4 cap. Steady only suppresses the mirror pass under load. Streaming uses the center view throughout, without host zoom.

At 950/s, Auto returned 276 correct among 412 answers (67.0%) and dropped 143. Four-level got 311 right among 555 (56.0%) and dropped none. That buys 35 more correct answers while sacrificing accuracy among answers. Both weight sets got 311 correct here because the first 554 frames used the unchanged early classifiers and the last frame's correctness was unchanged. At 800/s the candidate got 368 versus 348 for the release.

The cost of early exits differs by class. Comparing 800/s and 950/s for the same candidate, correct horse answers fell from 97 to 59 of 131, cats from 90 to 68 of 146, dogs from 76 to 62 of 122. Deer improved from 105 to 122 of 156. All four classes had zero drops at both rates. Further work on the early classifiers needs an independent test set.

## Sensitivity to photo order

[Paired replays](replays.csv) use 100 fixed seeds per scenario. Each run offers all 555 photos once to each policy in identical order. Random gaps are exponential with a mean of 2 ms and are independent of order. The two alternating schedules use 50-photo blocks. Wins, ties and losses compare counts of correct answers. Mean drops are shown for four-level and capped in that order.

| Offers/s | Mean correct, four-level | vs Auto W/T/L | vs capped W/T/L | Mean gain vs capped | Mean drops |
|---|---:|---:|---:|---:|---:|
| 250↔950 | 346.17 | 99/0/1 | 0/100/0 | 0.00 | 0 / 0 |
| 800↔950 | 340.92 | 99/0/1 | 100/0/0 | +29.82 | 0 / 0 |
| Random, mean 500 | 336.49 | 100/0/0 | 90/4/6 | +6.97 | 8.74 / 5.73 |

Under random arrivals, the cap dropped fewer photos on average. Four-level still produced more correct answers on average. For a short demonstration, use **Traffic → Bursts · 800 ↔ 950 / s** in [zoom.html](../../docs/zoom.html). That example deliberately uses eight-photo blocks and 20 curated photos for visibility. Its totals differ from the table.

## Individual photos

Selective **mirror** with the candidate got 379/555 at 1.796 ms mean core time. Always mirroring got 378/555 at 2.261 ms. The selective policy saved 20.55% of core time. The single extra correct answer is too small to claim an accuracy advantage. Selective **zoom** is a separate host operation requiring a larger source. It got 400/555 at 3.609 ms by requesting another mirrored crop for 331 photos. The [study](../README.md) reports per-class effects, contributor uncertainty and regressions on older inputs.

## How much additional hardware

[Matched Yosys mappings](yosys.json) keep the SPI interface, CNN, early heads, mirrored datapath, ROMs and thresholds. The Auto control ties `four_level` low. Fixed also ties `gov` low, retaining the fixed presets. This isolates the load controls within the same architecture. Counts are sums of LUT1–LUT6 and FD primitives. Two RAMB18 cells count as one tile.

| Candidate, unconstrained xc7 | LUT primitives | Registers | DSP48E1 | BRAM equivalents |
|---|---:|---:|---:|---:|
| Fixed presets | 15,088 | 13,398 | 73 | 39 |
| Auto | 15,095 | 13,399 | 73 | 39 |
| Four-level | 15,114 | 13,401 | 73 | 39 |

Relative to fixed, the increase is **26 LUT primitives (0.17%) and three registers**. Relative to Auto it is 19 LUTs and two registers. Neither comparison adds multipliers or block RAM in this flow.

The Yosys counts exceed the device's nominal 14,600 LUTs. Treat them as a preliminary relative comparison. The [released design](released-yosys.json) also maps to 15,110 here and used 11,160 slice LUTs in the [archived Vivado route](../../vivado/out_po16_four/impl_utilization.rpt). The tools use different mapping and packing, and the RTL has Yosys-specific code. No scaling factor or candidate timing follows from the earlier route. See the [matched Vivado builds](../verified-a60dd4b/comparison/results.json) for fit and timing.

## SPI simulation and power

The [Icarus SPI run](pins.json) drove the top-level interface with the same four [CC0 images and expected answers](../power/vectors.json) in four modes. All 16 returned sequence numbers, classifications, exit codes, core cycle counts and margins matched the integer model. The test also checked the done pin and overflow flag. The four subjects are horse, cat, dog and deer in order. Agreement here means the implementation reproduced the predicted answer, including classification errors.

| Mode | Returned path for each photo | Time for four, ms |
|---|---|---:|
| Six once | 6, 6, 6, 6 | 8.710 |
| Selective mirror | 6, mirror, mirror, mirror | 12.057 |
| Always mirror | mirror, mirror, mirror, mirror | 13.173 |
| Four-level at 950/s | 3, 4, 4, mirror | 6.451 |

These intervals begin after configuration and include 25 MHz SPI writes, 5 MHz reads, waits and drain. The first three modes wait for each result. The last overlaps transfers with inference, so the intervals measure different workloads. Four frames cannot establish sustained board throughput. The [post-route XSim study](../verified-a60dd4b/STUDIES.md#post-route-power-study) verified all 16 responses and matched switching activity to 61% of design nets. Physical power requires instruments.

## Reproduce offline

From the repository root, the first two checks need NumPy and Pillow. The NPZ files contain class labels and integer predictions. No images need to be downloaded. The traffic study checks the archived score order, frozen early heads, 22 original four-level runs and both CSVs. It writes comparisons under `build/revision/analysis`. For fresh scores use `--scores build/revision` after running `train/field.py score` with the cached field photos.

```sh
python candidate/audit.py
python candidate/traffic_study.py
python candidate/test_traffic_study.py
```

The following checks use Icarus Verilog and Yosys respectively. Choose new directories for the first two commands. The last command maps the released weights from the normal checkout.

```sh
python candidate/activity.py build/pin-check
python candidate/compare.py build/local-cost --yosys
yosys -p 'read_verilog -Irtl/gen rtl/spi_slave.v rtl/cnn_core.v rtl/zero7_top.v; synth_xilinx -family xc7 -top zero7_top; tee -o build/released-map.json stat -json'
```

To regenerate the input vectors from the frozen photo cache, run `python candidate/make_vectors.py` and compare `build/revision/power` with `candidate/power`. See [the handoff](../DEPLOY.md) for the independent routed comparisons and activity estimates.
