# New weights and selective zoom for unfamiliar photos

**[Download the verified candidate and see its benchmark results](verified-a60dd4b/).** The verified four-level FPGA, original weights, bitstream and synthesis reports are unchanged. See [Richard's build instructions](DEPLOY.md), the [standalone build kit](Aeglos-Richard-Vivado-v2.zip) and the [interactive zoom and traffic demo](../docs/zoom.html).

## What changed

We refit the last two convolutional layers and the final classifier with quantization-aware training. The first four layers, two early classifiers, thresholds, bank logic and SPI interface stay fixed. The [new parameters](params.json), [three ROMs and configuration header](gen/) and [staged build hashes](SHA256SUMS) belong together. Building from the checkout's existing `rtl/gen` still selects the released version.

For one photo at a time, the host can ask for a second crop. In Accuracy mode the core adds scores from a normal and a horizontally mirrored pass. The score margin is the difference between the highest and second-highest sums. If the margin is below 152,606 and both original dimensions are at least 64 pixels, the Pi sends the middle half of the center square, reduced to 32×32. The larger margin wins and ties keep the first answer. A margin does not establish that the answer is correct. The cutoff doubles the existing single-view Selective threshold and was fixed before testing.

**Zoom needs access to the original photo.** The four-level streaming preset never requests zoom. A 32×32 source cannot provide extra detail. With either bitstream, run `python3 host/zero7_cnn.py --images photos --zoom` on a connected Pi to use the new option.

## Paired comparison on 555 held-out photos

Each row includes mirrored inference. Times are mean core estimates at 125 MHz. They exclude image processing, SPI and host scheduling.

| Configuration | Correct | Accuracy | Zoom retries | Core ms |
|---|---:|---:|---:|---:|
| Released | 348 | 62.70% | 0 | 2.261 |
| Released with selective zoom | 362 | 65.23% | 225 | 3.178 |
| Candidate | 378 | 68.11% | 0 | 2.261 |
| Candidate with selective zoom | 400 | 72.07% | 331 | 3.609 |
| Candidate comparing both crops every time | 403 | 72.61% | 555 | 4.522 |

The weights alone corrected 68 errors and introduced 38. Adding selective zoom to those weights corrected another 53 and introduced 31. Relative to the release without zoom, the combined system corrected 87 errors and introduced 35. The net gain was 9.37 percentage points. A paired bootstrap over 454 contributors gave a 95% interval of +5.46 to +13.33 points in this sample. It does not account for dataset selection, labeling errors or a different camera distribution.

| True subject | Photos | Released | Candidate alone | Candidate with zoom |
|---|---:|---:|---:|---:|
| Cat | 146 | 83 | 89 | 99 |
| Dog | 122 | 71 | 82 | 80 |
| Deer | 156 | 123 | 112 | 121 |
| Horse | 131 | 71 | 95 | 100 |

The released model called 53 horses deer. The combined system reduced that to 18. Across all classes, false deer calls fell from 103 to 46, while missed deer increased from 33 to 35. Cat/dog swaps went from 49 to 55 with the weights alone and back to 49 with zoom. These patterns identify where the errors moved. They do not isolate a cause such as background or animal size.

[Per-photo classes and margins](predictions.csv) · [All confusion matrices and traffic counts](results.json) · [Offline audit script](audit.py)

## Checks for regressions

The older [JPEG thumbnail replay](jpeg.json) lost 13 mirrored answers, from 2,380 to 2,367 of 3,116. Cat/dog swaps increased from 216 to 268, even as false deer calls fell from 283 to 122. These decoded pixels differ from the clean filtered STL-10 benchmark used in the report. On [64 lossless inputs](replay.json) from the previously used STL-10 demo, mirrored results fell from 51 to 48 correct. That small set is unfiltered. The [follow-up study](verified-a60dd4b/STUDIES.md) used both clean datasets and the original overlap masks.

With [four-level traffic](results.json) and no zoom, the timing model gave 348 → 368 correct at 800/s and 325 → 349 during alternating 250/s and 950/s bursts. At 950/s both models answered all 555 and got 311 right. The first 554 exited at layer 3 or 4, where the weights did not change. The new weights cannot improve those early exits.

The [expanded analysis](analysis/README.md) compares nine policies, 300 paired reshuffles, tail latency and errors by class. It also includes 16 SPI answers checked against the candidate ROMs and a preliminary controller cost comparison. The [Vivado handoff](DEPLOY.md) includes matched controller builds and an XSim activity estimate to run after routing.

## Robustness and framing

All rows use the same 555 images with mirrored inference and no zoom. The first four conditions modify the 32×32 input. The last two change the framing before downsampling. These are [synthetic sensitivity checks](stress.json), so the counts are correlated with the main study.

| Input | Released correct | Candidate correct |
|---|---:|---:|
| Five-pixel horizontal blur | 285 | 324 |
| JPEG quality 20 | 261 | 284 |
| 55% brightness | 355 | 370 |
| Shift right by four pixels | 342 | 377 |
| Right-align the source on a 1.5× wider canvas, then center crop | 296 | 321 |
| Fit the entire source with gray padding | 302 | 319 |

The new weights improved each comparison. Center cropping the undistorted image still outperformed padding, 378 versus 319. Darkening actually helped the released model on this particular collection. These results cannot establish a general benefit from dimming.

## How the study was run

- We screened 760 new CC0 iNaturalist observations for likely visible animals before scoring. The 555 selected test photos came from 454 contributors. The fit used 285 other photos plus 91 from the prior development split, 376 in total from 198 contributors. No test contributor appears in the fit or earlier rehearsal collection. See [photo manifest](photos.csv). The group numbers identify contributors within this study.
- We excluded exact matches and close matches by 16×16 normalized grayscale thumbnail correlation above 0.90, including horizontal reflections. We could not audit every file from the original model's training corpus. Visibility judgments are subjective, and community labels may contain errors. The sample covers domestic cats, domestic dogs, white-tailed deer and horses. It contains no organizer-supplied photos.
- Three contributor-grouped validation folds kept transformed copies of each image together. Training used class balancing, mirrored pairs, crop variations, horizontal blur and JPEG compression. Clean examples carried four times the weight of any one variation. Correct counts on clean validation images were 221 for the released weights, 231 after changing just the last classifier, and 238 for layers 5 and 6 plus that classifier.
- Git commit `b769738` fixed the split and host policy. Commit `d3ef403` fixed the [chosen fit](fit.json), integer parameters, ROMs and scoring code before test evaluation. The 555 photos are now used evaluation data. Further tuning calls for a new holdout.

## Reproduce the checks

From the checkout root, first run the offline audit. It applies the actual host decision function to all 1,110 model/photo pairs and compares the resulting counts against the frozen report. It uses NumPy, Pillow and the archived decisions. The build helper itself needs only Python 3.

```sh
python candidate/audit.py
python host/test_zoom.py
python twin/test_zoom_demo.py
python candidate/test_stage.py
python candidate/test_compare.py
python candidate/test_activity.py
python candidate/test_traffic_study.py
python candidate/traffic_study.py
python candidate/check_replay.py
python candidate/check_jpeg.py
python candidate/pack.py build/Aeglos-Richard-Vivado.zip
```

To rerun inference from pixels, the following explicit fetch command downloads the selected CC0 photos only and verifies their hashes. Availability of public photos may change. All new outputs go to `build/revision/`, except the Icarus core runs in `build/rehearsal/`. A fresh fit writes new parameters under `build/revision`. The scoring and audit commands deliberately read the frozen `candidate/params.json`. Compare the new fit's digest with [fit.json](fit.json) before treating it as a reproduction. Only training and the model arithmetic unit test need PyTorch.

```sh
python train/field.py fetch
python train/test_field.py
python train/field.py fit
python train/field.py score
python candidate/audit.py --export
python candidate/stress.py
python candidate/check_rtl.py
python candidate/check_spi.py
```

The Icarus core check matched all head scores, classes, exits, margins and 282,620 cycles for the original and zoom crops of four subjects. See the [eight core results](rtl.txt). An additional SPI pin simulation used four pairs of existing replay images. The first image exited at 4, 3, 1 and 2 under 250, 800, 900 and 950 arrivals/s respectively. The second image exited at 4 in every pair. All scores, margins, classes, exit and cycle counts matched. These are spot checks. The [completed verification](verified-a60dd4b/) includes the full clean benchmarks, both rebuilt simulators and the candidate Vivado results. We have no board measurements.

### Demo

Download and open [zoom.html](../docs/zoom.html) offline. In **Photo zoom**, the 20 CC0 examples illustrate both successful and harmful retries. **Traffic** shows the center input, layer path and model latency for each answer, with six policies using the same photos. Try **Bursts · 800 ↔ 950 / s**, then select **Next exit change**. The HTML replays precomputed integer predictions and modeled arrivals. The SPI simulations and compiled Verilator twin are separate checks.

A physical demonstration runs a bitstream on the board and exchanges real traffic with the Pi. Only that setup can validate the electrical interface and real host scheduling. A separate measurement setup is needed for physical power.

Use `python twin/zoom_demo.py --images photos --out build/my-zoom.html` to generate a local comparison on a different folder. Optional subfolder names `cat`, `dog`, `deer` and `horse` supply labels. The generated HTML embeds photo previews. Keep it private when using personal photos. The separate [traffic demo](../docs/contest.html) uses the released build. With Playwright and Chrome, run `node twin/test_zoom.cjs` to check the curated demo offline.

## Before changing the competition entry

Use the original environment containing CIFAR-10, STL-10 and `build/audit`. Compare both weights with the original overlap exclusions, then recheck overlap against the new training photos where possible. Inspect class recall and cat/dog swaps as well as total accuracy.

```sh
python train/eval_clean.py build/params.json candidate/params.json
```

Run the full RTL regressions in a separate checkout because the scripts below write to the standard model, ROM and report paths. In Git Bash on Richard's existing Windows setup, create the checkout from this branch and make the same `data` and `build/audit` directories available there. The Open Images check additionally needs the original training pool and `data/openimages/fresh.npz`.

```sh
git worktree add --detach ../aeglos-check HEAD
cd ../aeglos-check
# Provide the original datasets and audit files in this worktree before continuing.
cp candidate/params.json build/params.json
python train/gen_rtl.py --params build/params.json --outdir rtl/gen --po 16
python vivado/check_manifest.py candidate/SHA256SUMS
bash twin/build.sh
bash twin/build_spi.sh
python twin/verify_modes.py --workers 6
python twin/verify_governor.py --four --workers 6
python twin/verify_spi.py --four
python train/eval_fresh.py
python twin/verify_fresh.py --workers 6
```

Compare those results with the released evidence in the original checkout. Keep the candidate's new bitstream, matching reports, updated metrics and source revision together. A change of weights invalidates the prior routing evidence for that candidate.
