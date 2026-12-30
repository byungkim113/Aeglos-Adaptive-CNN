# Aeglos

Aeglos identifies cats, dogs, deer and horses in 32 × 32 color photos. It runs a six-layer convolutional neural network (CNN) on an AMD Spartan-7 FPGA.

The FPGA uses the arrival time of the next photo to decide how much work to spend on the current one. Its controller has four options. It can check a mirrored copy after running all six layers, run all six layers once, answer early when confident, or require a decision by layer 4 to keep up with heavy traffic.

## Try the demo

Download [zoom.html](docs/zoom.html) using **Download raw file** and open it in a browser. The simulation runs offline with 20 sample photos. No FPGA or software installation is required.

1. Select **Traffic** and **Released weights**.
2. Choose **800 / s** and click the fifth button in the photo strip. The network uses all six layers and correctly identifies a horse.
3. Switch to **950 / s**. The network stops at layer 4 and predicts deer. Compare correct answers, dropped photos and response times in the table.

## Classify your own photos

From the repository root, run the following commands in a Python environment.

```sh
python3 -m pip install numpy pillow
python3 twin/contest.py --images /path/to/photos --out build/contest.html
```

Replace `/path/to/photos` with your folder. Open `build/contest.html` to inspect the 32 × 32 inputs, predictions and simulated response times. To measure accuracy, put labeled photos in `cat/`, `dog/`, `deer/` and `horse/` subfolders.

## Results

We [replayed 3,116 photos 100 times](experiments/), alternating between 800 and 950 photos per second. A simpler controller stopped by layer 4 whenever another photo was arriving. Both controllers processed every photo. Aeglos averaged **80 more correct answers per replay** and took 0.20 ms longer per answer.

Vivado confirmed that the design fits the XC7S25CSGA225-1 and meets timing at 125 MHz after routing. We have not tested it on a physical board.

## Project files

- [Vivado synthesis reports](vivado/out_po16_four/) for the 2027 LSI Design Contest, Class 1, Level 3
- [Engineering guide](docs/engineering.md) for training, simulation and Raspberry Pi setup
- [Verilog design](rtl/) and [FPGA build](vivado/out_po16_four/)

Team Aeglos · Byung Kim and Yucheng Wang · [Original project](https://github.com/Richard-Y-W/LSI_Design_Contest)
