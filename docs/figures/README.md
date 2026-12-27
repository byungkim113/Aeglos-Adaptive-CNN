# How to read the figures

![Four individual decisions in the simulated 900 photos/s stream](inference.png)

The [animation](inference.gif) follows four images in the [20-photo offline demo](../zoom.html) using the released weights. Each frame replays the same sequence at a different rate. Green marks the last computation used for the answer. Orange marks a class error. The second column shows the actual 32×32 input.

## Photo sources

These CC0 photographs come from the [field study](../../candidate/photos.csv). The numbers are their positions in the demo, starting at 1. Select **Traffic** and **Released weights**, then choose the rate and image number. The table lists the exit layer, with M for a mirrored second pass.

| Label and iNaturalist observation | Image | 250/s | 800/s | 900/s | 950/s |
|---|---:|---:|---:|---:|---:|
| [Cat](https://www.inaturalist.org/observations/347800273) | 11 | 6 + M | 6 | 6 | 4 |
| [Dog](https://www.inaturalist.org/observations/150579446) | 18 | 6 + M | 6 | 3 | 3 |
| [Deer](https://www.inaturalist.org/observations/155684917) | 8 | 6 + M | 6 | 4 | 4 |
| [Horse](https://www.inaturalist.org/observations/98041745) | 5 | 6 + M | 6 | 4 | 4 |

The [demo](../../twin/zoom.html) chooses the largest of the four class scores at the selected exit. Core times divide 67,838, 106,322, 143,685 or 282,620 cycles by 125,000 cycles/ms. They exclude SPI transfer, waiting and host processing.

## Stream outcomes

![Correct, misclassified and dropped images in the two RTL simulations](outcomes.svg)

The [Verilator results](../../build/verified_four.json) cover a separate pool of 3,116 filtered STL-10 images. Each segment shows a count out of all offers. Misclassified images equal the offered count minus correct answers and dropped images. The [engineering guide](../engineering.md#accuracy-under-load) lists the other schedules.

The [header illustration](aeglos.svg) depicts the chip conceptually. See the [architecture diagram](../engineering.md#architecture) for the actual data path.
