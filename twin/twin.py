"""Python wrapper for the Verilator digital twin (build/twin/cnn_twin.dll = the exact cnn_core RTL)."""
import ctypes
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "host"))
from modes import CORE_MHZ, DISABLED, MODES, thresholds  # noqa: E402


def default_thr():
    """Per-exit thresholds baked into rtl/gen/cnn_cfg.vh (THR_DEFAULT, head 0 last in the concatenation)."""
    with open(os.path.join(ROOT, "rtl", "gen", "cnn_cfg.vh")) as cfg:
        for line in cfg:
            if "THR_DEFAULT" in line:
                vals = [int(v.split("'d")[1]) for v in line.split("{")[1].split("}")[0].split(",")]
                return [v - (1 << 32) if v >= 1 << 31 else v for v in reversed(vals)]
    raise ValueError("missing THR_DEFAULT in cnn_cfg.vh")


def num_heads():
    """NH from rtl/gen/cnn_cfg.vh (exit NH+1 = retried on the mirrored image, not an extra head)"""
    with open(os.path.join(ROOT, "rtl", "gen", "cnn_cfg.vh")) as cfg:
        for line in cfg:
            if line.startswith("localparam NH"):
                return int(line.split("=")[1].strip().rstrip(";"))
    raise ValueError("missing NH in cnn_cfg.vh")


def mode_thr(mode):
    return thresholds(mode, default_thr()[:num_heads()])


class Twin:
    def __init__(self, dll=os.path.join(ROOT, "build", "twin", "cnn_twin.dll")):
        self.lib = ctypes.CDLL(dll)
        self.lib.twin_classify.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32),
                                           ctypes.POINTER(ctypes.c_int32)]
        self.lib.twin_total_cycles.restype = ctypes.c_uint64
        self.lib.twin_init()
        self.out = (ctypes.c_int32 * 20)()
        self.nh = num_heads()

    def classify(self, rgb32, thr=None):
        """rgb32: uint8 [32,32,3]; thr: list of per-exit thresholds (None = every head runs).
        Returns dict(cls, exit (1-based; NH+1 = retried mirrored), cycles, margin, z = logits of each head evaluated;
        after a retry the final entry holds the summed logits)."""
        t = list(thr or []) + [DISABLED] * 4
        tarr = (ctypes.c_int32 * 4)(*t[:4])
        buf = np.ascontiguousarray(rgb32, dtype=np.uint8).tobytes()
        if self.lib.twin_classify(buf, tarr, self.out) != 0:
            raise RuntimeError("twin timeout")
        o = list(self.out)
        z = [o[4 + 4 * h: 8 + 4 * h] for h in range(min(o[1], self.nh))]
        return dict(cls=o[0], exit=o[1], cycles=o[2], margin=o[3], z=z)
