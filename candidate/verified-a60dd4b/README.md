# Selective-zoom FPGA build

Vivado 2025.2 routed [these sources](https://github.com/byungkim113/Aeglos-Adaptive-CNN/tree/0ec20b75f71e1cdd7a59f9ccb042bb9587f57aff) (archive ID `a60dd4b`) for the Spartan-7 XC7S25CSGA225-1 at **125 MHz**. The candidate changes the weights in layers 5 and 6 and the final classifier. Selective zoom runs on the Pi. The [original four-level release](../../vivado/out_po16_four/) remains unchanged.

- [FPGA package](Aeglos-a60dd4b-fpga.zip) includes the candidate bitstream, Pi driver, manifests, build log and six Vivado reports.
- [Full verification package](Aeglos-a60dd4b-full.zip) also includes the build kit, regenerated demo, benchmarks, comparison reports, XSim results and test logs.
- [Bitstream](fpga/zero7_cnn.bit) · [Routed timing](fpga/impl_timing.rpt) · [Utilization](fpga/impl_utilization.rpt) · [Build instructions](../DEPLOY.md) · [Detailed results](STUDIES.md)

## What passed

The design uses 11,028 LUTs, 11,076 registers, 73 DSPs and 39 block RAM tiles. Setup, hold and pulse-width margins were +0.556 ns, +0.018 ns and +3.020 ns. Bitstream DRC reported no errors.

All 66 Python tests passed. The rebuilt RTL matched the reference across [44 traffic runs and 405 arrival offsets](benchmarks/verified_four.json). At 950 offers/s, four-level dropped 0 of 3,116 images and Auto dropped 669. The [SPI pin simulation](benchmarks/verified_spi_four.json) reached 956 photos/s.

## Which weights to use

| Evaluation | Released | Candidate |
|---|---:|---:|
| Held-out field photos, 555 | 62.70% | 68.11% |
| Same photos with host zoom | 65.23% | 72.07% |
| Filtered CIFAR, 3,662 | 89.57% | 85.28% |
| Filtered STL, 3,116 | 82.06% | 77.70% |
| Whole Open Images, 1,000 | 86.80% | 78.60% |

All rows use mirrored inference. Only the second row allows a second crop from the original image. The [zoom simulation](benchmarks/zoom-spi.json) reproduced 400 correct answers with 331 retries. Zoom is disabled for streaming and for sources smaller than 64 pixels on either side. The [filtered benchmarks](benchmarks/verified_modes.json) and [Open Images](benchmarks/fresh_photos.json) favor the released model. See the [supplementary overlap screen](benchmarks/overlap.json) and [per-class results](STUDIES.md#mirrored-accuracy-without-host-zoom).

All three [controller implementations](comparison/results.json) met timing. The [post-route power study](activity/power.json) verified 16 responses. Vivado matched switching activity to 61% of nets. The estimates use different schedules and exclude the Pi and board losses. No physical board was tested.

## Verify the download

Run these commands from this directory with Git Bash or another shell with GNU coreutils.

```sh
sha256sum -c SHA256SUMS
(cd fpga && sha256sum -c OUTPUTS.sha256)
```

Each ZIP also contains a file-by-file checksum list. The [source manifest](fpga/MANIFEST.sha256) uses paths relative to the staged build with LF-normalized source files. The Windows benchmark reports hash the same parameters with CRLF line endings.
