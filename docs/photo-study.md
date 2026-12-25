# How the classifier handles unfamiliar photos

**Keep the routed weights and center crop for the entry.** Refitting the final classifier improved
the number of correct answers on a small rehearsal, including the blurred and compressed versions.
It lost two previously correct answers on clean photos and increased cat/dog swaps by one.
The experimental weights have a small RTL check and no synthesis or routing results.

## Rehearsal design

We used 256 CC0 photos from [iNaturalist](https://www.inaturalist.org/), covering domestic cats,
domestic dogs, white-tailed deer and horses. Each year supplies 32 observations per class. We took one
photo per contributor across both years, rejected exact duplicates and excluded pairs with centered
16×16 grayscale thumbnail correlation above 0.90. This check covers the new collection. We cannot
rule out matches with every photo from the original training corpus.

The [manifest](rehearsal_photos.csv) fixes the observation and photo IDs, labels, year, image URL,
community grade, digest and visibility flag. A manual review of thumbnails identified likely visible
animals, including small or obscured subjects. Other records can show tracks or remains. Labels come
from observation records and may be wrong. The visibility screen is subjective.

- **Development, 2024.** We used the 91 visible animals from 128 observations to refit the last layer.
- **Rehearsal, 2025.** Of 128 observations, 107 passed the visibility screen. We fixed both lists,
  the flags and the selection method before evaluating the rehearsal set. The software demo received
  neutral file names in manifest order with no class folders. We joined labels after inference. The
  thumbnail review had access to the images.

The [study record](photo_study.json) stores both denominators, confusion matrices with true classes
on rows, the model and input hashes, selected penalty, alternative parameters and traffic counts.
These images are now used evaluation data. A further model selection round needs another holdout.

## Which changes helped?

Each classifier sums scores for the original and horizontally mirrored view. These counts use
the 107 visible animals. We applied each distortion separately **after** reducing the input to
32×32. A fix changes a wrong answer to a correct one. A regression does the reverse.

| Input | Routed weights | Experimental head | Fixed | Regressed | Cat/dog swaps, original → experimental |
|---|---:|---:|---:|---:|---:|
| Center crop | 55 | 60 | 7 | 2 | 9 → 10 |
| Five-pixel horizontal blur | 34 | 43 | 11 | 2 | 12 → 9 |
| JPEG quality 20 | 39 | 46 | 9 | 2 | 14 → 14 |
| Same blur with its known kernel inverted | 58 | 62 | 6 | 2 | 6 → 6 |

Counting all 128 observations, the clean totals were 57 and 65. With the visible subset, cats
went from 15 to 14 correct out of 29, dogs from 15 to 17 out of 24, deer stayed at 13 out of 25
and horses improved from 12 to 16 out of 29. Most of the net gain came from horses.

We held all six convolutional layers and both early classifiers fixed. A class-balanced softmax
fit with an L2 penalty changed only the final 4×64 weights and four biases. We rounded back to
signed 8-bit weights and integer biases. Four stratified folds kept every version of each animal
in the same fold. Among penalties 0.5, 0.1, 0.03 and 0.01, the best total across the three inputs
was at 0.5. Out-of-fold counts rose from 49 to 52 clean, 31 to 33 blurred and 36 to 39 compressed.

Two other software experiments have narrower uses.

- Raising Selective's retry threshold to 120,000 for a first-pass cat or dog prediction left
  the clean score at 55/107 while increasing retries from 48 to 56. We kept the standard 76,303.
- The regularized inverse assumes exactly the synthetic five-pixel horizontal average with
  replicated edges. It is optional and unsuitable as a default for unknown camera shake.

### Larger check on previously used photos

We decoded the JPEG contact sheet in [slider.html](slider.html). Its pixels differ from the
original STL-10 benchmark and reuse the same photos. Each row has 3,116 inputs.

| Input | Routed weights | Experimental head | Fixed | Regressed | Cat/dog swaps |
|---|---:|---:|---:|---:|---:|
| Decoded JPEG tiles | 2,380 | 2,452 | 119 | 47 | 216 → 187 |
| Same tiles plus horizontal blur | 1,785 | 1,883 | 124 | 26 | 506 → 455 |

### Timing replay with labels withheld

We scored the demo's open-loop integer and timing models using the original weights on all
128 observations. The two policies saw identical frames. The burst schedule alternated every eight
photos between 250 and 950/s. A dropped image earns zero credit.

| Arrival rate | Auto correct | Four-level correct | Auto drops | Four-level drops |
|---|---:|---:|---:|---:|
| 250/s | 57 | 57 | 0 | 0 |
| 800/s | 58 | 57 | 0 | 0 |
| 900/s | 54 | 57 | 6 | 0 |
| 950/s | 39 | 57 | 31 | 0 |
| Short bursts | 46 | 54 | 13 | 0 |

The four-level policy can lose a correct answer at moderate load. Capped tied it on these
short streams. The [full RTL study](four-level.md) uses a different dataset and longer bursts.

## What changes if the camera compresses before resizing?

We applied the existing [robustness tests](../twin/robustness.py) to the public source photos
**before** reduction to 32×32 and scored with the routed weights in mirrored mode.
This tests the order of operations a real image pipeline might use. Each row uses the same
107 visible animals. The [complete CSV](photo_scenes.csv) includes both years.

| Source image | Center correct | Pad correct | Center cat/dog swaps | Pad cat/dog swaps |
|---|---:|---:|---:|---:|
| Original | 55 | 49 | 9 | 10 |
| 55% brightness | 53 | 50 | 8 | 12 |
| Horizontal motion blur | 45 | 37 | 9 | 14 |
| JPEG quality 20 | 55 | 49 | 10 | 10 |
| Shift right by one eighth of the width | 52 | 48 | 9 | 11 |
| Center on a canvas 50% wider | 53 | 46 | 11 | 14 |
| Align right on the wider canvas | 52 | 48 | 12 | 17 |

JPEG before resizing fixed five photos and lost five. Recompressing the 32×32 inputs instead
reduced correct answers from 55 to 39. Keep the reduced pixels lossless. The blur applied to
a full scene scales with its shorter dimension, so it differs from the exact five-pixel exposure.

## Reproduce and compare

Run these commands at the repository root. The offline path uses Python, NumPy, Pillow and
the archived study. Replace `DIR` with an image folder. Use a flat folder for unlabeled photos
or put labeled images in subfolders named `cat`, `dog`, `deer` and `horse`.

```sh
python3 train/test_rehearse.py
python3 train/rehearse.py compare --images DIR > build/comparison.csv
python3 twin/contest.py --images DIR --out build/contest.html
python3 train/rehearse.py jpeg
```

The CSV compares both heads in mirrored mode. The demo uses only the released parameters.
Append `--deblur` to the compare command only for the specific known exposure described above.
Keep pages and predictions containing private photos local.

The following commands reconstruct the study. Only `fetch` accesses the network. It retrieves
CC0 JPEG data from the manifest, verifies each hash and reuses matching cached files. No source
photos are included in Git. Changes at the provider can make a fresh download fail verification.

```sh
python3 train/rehearse.py fetch
python3 train/rehearse.py fit
python3 train/rehearse.py score
python3 train/rehearse.py scenes > build/rehearsal/scenes.csv
python3 sim/check_rehearsal.py
```

The fit and selection hashes, new model, results and simulation logs stay in `build/rehearsal/`.
The final command uses Icarus Verilog. We regenerated ROMs in separate directories for both heads
and checked the first visible photo per class in manifest order. All eight cases matched the
integer reference at every head, including the result, exit, score margin and 282,620 cycles.
This checks a small mirrored sample. Adopting new ROMs would require rechecking thresholds,
the full RTL and SPI tests, and a new synthesis and implementation run.
