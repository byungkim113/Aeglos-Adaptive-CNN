# ZERO7 adaptive-exit CNN: LSI Design Contest 2027, Class 1 Level 3

A bit-exact int8 CNN accelerator for cat / dog / deer / horse (32×32) on the Spartan-7 XC7S25 (ZERO7 HAT on a
Raspberry Pi 5), with confidence-gated early exits after layers 3, 4 and 6 (spatial-bin heads) and a mirrored retry for images
that are still uncertain at the end (exit 4).

```
train/   qcnn.py (model + QAT + integer export), train.py, golden.py (bit-exact reference), gen_rtl.py
rtl/     cnn_core.v (engine, buffers, heads, sequencer), spi_slave.v, zero7_top.v; gen/ = generated ROMs + layer table
sim/     tb_core.v (core), tb_top.v (full system via SPI), run_core.py (runs Icarus, compares with golden)
constraints/zero7_cnn.xdc   vivado/build.tcl   host/zero7_cnn.py (Raspberry Pi side)
ref/     organiser files (sample xdc/verilog/python, ZERO7 guides)
```

## Flow
```bash
# 1. train (CPU is enough: ~10-15 s/epoch on 20 cores)
.venv/Scripts/python train/teacher.py --out build/teacher2          # ResNet-18 teacher logits (held-out calib split)
.venv/Scripts/python train/train.py --epochs 60 --qat-epochs 15 --extra cinic,stl --kd build/teacher2/logits.npz --out build/v3/params.json
.venv/Scripts/python train/attach_heads.py --params build/v3b/params.json --exits 2:4,3:2,5:1     --kd build/teacher2/logits.npz --out build/params.json             # exit heads on the frozen integer trunk
.venv/Scripts/python train/calib_retry.py                            # mirrored-retry threshold (held-out split)
.venv/Scripts/python train/eval_robust.py                            # CIFAR-4 + STL-10 (benchmark only) accuracy
.venv/Scripts/python train/gen_rtl.py                                # ROMs + layer table -> rtl/gen
# 2. generate ROMs + layer table, then check RTL against golden (Icarus from OSS CAD Suite in ~/tools)
.venv/Scripts/python sim/run_core.py --n 8                 # core, bit-exact check
.venv/Scripts/python sim/run_core.py --n 2 --top --stress  # full system via SPI + malformed/oversize/streaming tests
# 3. Vivado 2025.2 (synthesis report = mandatory deliverable)
bash vivado/run_all.sh                                     # 8- and 16-lane builds -> vivado/out_po*/
# 4. on the Pi 5 (SPI enabled):
python3 host/zero7_cnn.py --images /media/sd/val   |   --camera   |   --bench 1000
```

## No board? Digital twin (the exact RTL, cycle-accurate, on your PC)
```bash
bash twin/build.sh                                  # Verilator + MinGW g++ -> build/twin/cnn_twin.dll
.venv/Scripts/python twin/verify_all.py             # RTL == golden on all 4000 test images + latency stats
.venv/Scripts/python twin/demo.py --camera          # webcam live demo with overlay
.venv/Scripts/python twin/demo.py --images DIR      # e.g. the organisers' validation images (cat/ dog/ ... => accuracy)
```

## Installing Vivado (needed for the mandatory XC7S25 synthesis report)
1. Create a free AMD account, then download the **Vivado 2025.2 Unified Web Installer (Windows)** from AMD's
   Downloads page.
2. In the installer pick **Vivado → Vivado ML Standard** (free) and under devices tick **only 7 Series → Spartan-7**
   (keeps the install around 30 GB instead of 100+). Default path `C:\AMDDesignTools\2025.2\Vivado`.
3. Then from the repo root in a terminal: `C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat -mode batch -source vivado/build.tcl`
