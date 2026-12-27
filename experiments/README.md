# Alternating image arrival rates

The [replay](replay.py) compares four controllers on the same 3,116 images from STL-10.
It reads the saved predictions from [the traffic demo](../docs/slider.html) and checks them against
[44 Verilator runs](../build/verified_four.json). It then alternates between 800 and 950 images
per second every 50 images, using the same photo order for all controllers in each trial.

From the repository root, run these commands with Python and NumPy.

```sh
python3 experiments/replay.py > build/alternating.csv
cmp experiments/alternating.csv build/alternating.csv
```

A successful comparison produces no output. The [saved results](alternating.csv) cover
100 shuffles of the same photos. They show how image order affects the simulated results.
The [engineering guide](../docs/engineering.md#alternating-traffic) explains the controller comparison.
