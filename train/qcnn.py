"""Quantization-aware early-exit CNN for the LSI Design Contest 2027 (cat/dog/deer/horse, 32x32).

The integer semantics here must match golden.py and the RTL exactly:
  acc  = sum(a_u8 * w_s8) + b_s32
  y_u8 = clamp((sat25(acc) * M + 2^(S-1)) >> S, 0, 255)        (M: uint16 per out-channel, S per layer)
  pool = 2x2 max over y_u8 (fused)
  head: g = sum_{h,w} y_u8 ; logit = sum(g * w_s8) + b_s32   (argmax / margin on int logits)
"""
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# (cin, cout, pool_after)
LAYERS = [(3, 16, False), (16, 32, True), (32, 32, False), (32, 64, True), (64, 64, False), (64, 64, True)]
EXITS = [1, 3, 5]        # layer indices after which a classifier head is attached; the last = final exit
# experiment override, e.g. QCNN_LAYERS='[[3,16,0],[16,16,1],[16,32,0],[32,64,1],[64,64,0],[64,64,1]]'
if os.environ.get("QCNN_LAYERS"):
    LAYERS = [(a, b, bool(c)) for a, b, c in json.loads(os.environ["QCNN_LAYERS"])]
if os.environ.get("QCNN_EXITS"):
    EXITS = json.loads(os.environ["QCNN_EXITS"])
EXIT_LOSS_W = [0.3, 0.5, 1.0]
EXIT_BINS = [1, 1, 1]     # spatial bins per side for each head's pooling (1 = global sum, 2 = 2x2, 4 = 4x4)
if os.environ.get("QCNN_EXIT_W"):
    EXIT_LOSS_W = json.loads(os.environ["QCNN_EXIT_W"])
if os.environ.get("QCNN_BINS"):
    EXIT_BINS = json.loads(os.environ["QCNN_BINS"])
assert len(EXIT_LOSS_W) == len(EXITS) and len(EXIT_BINS) == len(EXITS)
PO = 16                  # output-channel lanes of the RTL MAC array (cycle model)
NUM_CLASSES = 4
CLASS_NAMES = ["cat", "dog", "deer", "horse"]


class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def fq_weight_per_channel(w, bits=8):
    qmax = 2 ** (bits - 1) - 1
    dims = tuple(range(1, w.dim()))
    s = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-8) / qmax
    return RoundSTE.apply(w / s).clamp(-qmax, qmax) * s, s


def fq_weight_per_tensor(w, bits=8):
    qmax = 2 ** (bits - 1) - 1
    s = w.detach().abs().max().clamp(min=1e-8) / qmax
    return RoundSTE.apply(w / s).clamp(-qmax, qmax) * s, s


class PACT(nn.Module):
    """ReLU clipped at learnable alpha, fake-quantized to uint8 when quant=True."""

    def __init__(self, alpha=6.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))

    def forward(self, x, quant):
        a = self.alpha.abs() + 1e-3
        y = torch.minimum(F.relu(x), a)  # gradient flows to alpha where clipped
        if quant:
            s = a / 255.0
            y = RoundSTE.apply(y / s) * s
        return y


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(ci, co, 3, padding=1, bias=False) for ci, co, _ in LAYERS])
        self.bns = nn.ModuleList([nn.BatchNorm2d(co) for _, co, _ in LAYERS])
        self.acts = nn.ModuleList([PACT() for _ in LAYERS])
        assert EXITS[-1] == len(LAYERS) - 1
        self.heads = nn.ModuleList([nn.Linear(LAYERS[e][1] * b * b, NUM_CLASSES) for e, b in zip(EXITS, EXIT_BINS)])
        self.folded = False
        self.quant = False

    # ---- BN folding: after this, convs carry bias and BN is gone
    @torch.no_grad()
    def fold_bn(self):
        new = nn.ModuleList()
        for conv, bn in zip(self.convs, self.bns):
            std = torch.sqrt(bn.running_var + bn.eps)
            g = bn.weight / std
            c = nn.Conv2d(conv.in_channels, conv.out_channels, 3, padding=1, bias=True)
            c.weight.copy_(conv.weight * g.view(-1, 1, 1, 1))
            c.bias.copy_(bn.bias - bn.running_mean * g)
            new.append(c)
        self.convs = new
        self.bns = nn.ModuleList()
        self.folded = True

    def _conv(self, i, x):
        conv = self.convs[i]
        if not self.folded:
            return self.bns[i](conv(x))
        if self.quant:
            wq, _ = fq_weight_per_channel(conv.weight)
            return F.conv2d(x, wq, conv.bias, padding=1)  # bias quant error is negligible (int32)
        return conv(x)

    def _head(self, head, x, bins=1):
        # bin-major feature order: index = (by*bins + bx)*C + c  (same as golden.py / RTL)
        g = F.adaptive_avg_pool2d(x, bins).permute(0, 2, 3, 1).reshape(x.shape[0], -1)
        if self.quant:
            wq, _ = fq_weight_per_tensor(head.weight)
            return F.linear(g, wq, head.bias)
        return head(g)

    def forward(self, x):
        """x: float in [0,1] (= pixel/255). Returns a list of logits, one per exit (EXITS order)."""
        if self.quant:
            x = RoundSTE.apply(x * 255.0) / 255.0
        outs = []
        for i, (_, _, pool) in enumerate(LAYERS):
            x = self.acts[i](self._conv(i, x), self.quant)
            if pool:
                x = F.max_pool2d(x, 2)
            if i in EXITS:
                h = EXITS.index(i)
                outs.append(self._head(self.heads[h], x, EXIT_BINS[h]))
        return outs


def layer_cycles():
    """Engine MAC cycles per layer (8x8 array, one 3x3 tap per cycle) and cumulative cycles at each exit."""
    hw, cyc = 32, []
    for ci, co, pool in LAYERS:
        cyc.append(hw * hw * (co // PO) * max(1, -(-ci // 8)) * 9)
        hw = hw // 2 if pool else hw
    cum = [sum(cyc[: e + 1]) for e in EXITS]
    return cyc, cum


# ------------------------------------------------------------------ integer export
def _requant_params(ratio, mbits=16):
    """Pick S so that max(M) < 2^mbits, M = round(ratio * 2^S)."""
    rmax = float(ratio.max())
    S = 0
    while rmax * 2 ** (S + 1) < (2 ** mbits - 1) and S < 40:
        S += 1
    M = torch.round(ratio * 2 ** S).clamp(0, 2 ** mbits - 1).to(torch.int64)
    return M, S


@torch.no_grad()
def export_int(model: Net):
    """Return dict of integer parameters (python ints / lists) consumed by golden.py and the RTL generator."""
    assert model.folded
    s_in = 1.0 / 255.0
    layers = []
    s_exit = []
    for i, (ci, co, pool) in enumerate(LAYERS):
        conv = model.convs[i]
        _, s_w = fq_weight_per_channel(conv.weight)
        s_w = s_w.view(-1)
        wq = torch.round(conv.weight / s_w.view(-1, 1, 1, 1)).clamp(-127, 127).to(torch.int64)
        bq = torch.round(conv.bias / (s_in * s_w)).to(torch.int64)
        s_out = (model.acts[i].alpha.abs() + 1e-3) / 255.0
        M, S = _requant_params(s_in * s_w / s_out)
        layers.append(dict(cin=ci, cout=co, pool=pool, w=wq.tolist(), b=bq.tolist(), M=M.tolist(), S=S,
                           s_out=float(s_out)))
        s_in = float(s_out)
        if i in EXITS:
            s_exit.append(s_in)
    heads = []
    for head, s_a, li, nb in zip(model.heads, s_exit, EXITS, EXIT_BINS):
        hw = (32 // 2 ** sum(p for _, _, p in LAYERS[: li + 1])) ** 2 // (nb * nb)   # pixels per bin
        _, s_w = fq_weight_per_tensor(head.weight)
        wq = torch.round(head.weight / s_w).clamp(-127, 127).to(torch.int64)
        lsb = float(s_w) * s_a / hw            # float value of one integer logit unit
        bq = torch.round(head.bias / lsb).to(torch.int64)
        heads.append(dict(layer=li, w=wq.tolist(), b=bq.tolist(), lsb=lsb, hw=hw, bins=nb))
    return dict(layers=layers, heads=heads, classes=CLASS_NAMES, exits=EXITS, exit_cycles=layer_cycles()[1])
