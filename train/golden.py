"""Bit-exact integer reference model. This is the contract between training and the RTL.

Loop order mirrors the hardware engine so intermediate dumps can be compared word for word.
"""
import json
import numpy as np

ACC_SAT = 2 ** 24  # acc is saturated to signed 25 bits before the requant multiply (DSP48 A port)


def load(path):
    with open(path) as f:
        return load_dict(json.load(f))


def load_dict(p):
    """Integer-array view of an exported params dict (the input is left untouched)."""
    import copy
    p = copy.deepcopy(p)
    for L in p["layers"]:
        L["w"] = np.array(L["w"], dtype=np.int64)
        L["b"] = np.array(L["b"], dtype=np.int64)
        L["M"] = np.array(L["M"], dtype=np.int64)
    for H in p["heads"]:
        H["w"] = np.array(H["w"], dtype=np.int64)
        H["b"] = np.array(H["b"], dtype=np.int64)
    return p


def conv_layer(x, L):
    """x: uint8-valued int64 array [C,H,W]. Returns uint8-valued [Cout,H',W']."""
    C, H, W = x.shape
    xp = np.zeros((C, H + 2, W + 2), dtype=np.int64)
    xp[:, 1:-1, 1:-1] = x
    w = L["w"]  # [Co,Ci,3,3]
    acc = np.zeros((w.shape[0], H, W), dtype=np.int64)
    for ky in range(3):
        for kx in range(3):
            patch = xp[:, ky:ky + H, kx:kx + W]                  # [Ci,H,W]
            acc += np.einsum("oc,chw->ohw", w[:, :, ky, kx], patch)
    acc += L["b"][:, None, None]
    acc = np.clip(acc, -ACC_SAT, ACC_SAT - 1)
    S = L["S"]
    rnd = (1 << (S - 1)) if S > 0 else 0
    y = (acc * L["M"][:, None, None] + rnd) >> S
    y = np.clip(y, 0, 255)
    if L["pool"]:
        y = y.reshape(y.shape[0], H // 2, 2, W // 2, 2).max(axis=(2, 4))
    return y


def pool_feat(x, b):
    """x [..., C, H, W] -> bin sums, bin-major: [..., b*b*C] with index (by*b + bx)*C + c"""
    *lead, c, h, w = x.shape
    g = x.reshape(*lead, c, b, h // b, b, w // b).sum(axis=(-3, -1))      # [..., C, b, b]
    return np.moveaxis(g, -3, -1).reshape(*lead, b * b * c)


def head(x, Hd):
    g = pool_feat(x, Hd.get("bins", 1))     # [b*b*C]
    return Hd["w"] @ g + Hd["b"]            # [4]


def margin(z):
    s = np.sort(z)
    return int(s[-1] - s[-2])


def exits(p):
    return p.get("exits", [p.get("exit1_after", 3), len(p["layers"]) - 1])


DISABLED = 0x7FFFFFFF        # a threshold of this value turns that decision off (early exit, or the final retry)


def infer(p, img_u8, thr=None):
    """img_u8: [32,32,3] or [3,32,32] uint8. thr: integer margin thresholds, one per head (None = never exit early).
    thr[h] for an early head: exit there if margin >= thr[h]. thr[last] (optional): if the final head's margin is below
    it, run the whole network again on the left-right mirrored image and add the final logits ("retry", exit NH+1).
    Returns dict(cls, exit (1-based), z = logits of every head evaluated, heads = [(head index, z), ...])."""
    x = np.asarray(img_u8, dtype=np.int64)
    if x.shape[-1] == 3:
        x = x.transpose(2, 0, 1)
    ex = exits(p)
    nh = len(ex)
    zs, heads = [], []
    x0 = x
    for i, L in enumerate(p["layers"]):
        x = conv_layer(x, L)
        if i in ex:
            h = ex.index(i)
            z = head(x, p["heads"][h])
            zs.append(z); heads.append((h, z))
            if h < nh - 1 and thr is not None and h < len(thr) and margin(z) >= thr[h]:
                return dict(cls=int(np.argmax(z)), exit=h + 1, z=zs, heads=heads)
    rt = retry_thr(thr, nh)
    if rt is not None and margin(z) < rt:
        xf = x0[:, :, ::-1]                          # mirror left-right; the hardware reads layer-1 input mirrored
        for L in p["layers"]:
            xf = conv_layer(xf, L)
        z = z + head(xf, p["heads"][-1])             # the head unit starts from the saved logits
        heads.append((nh - 1, z))
        return dict(cls=int(np.argmax(z)), exit=nh + 1, z=zs, heads=heads)
    return dict(cls=int(np.argmax(z)), exit=nh, z=zs, heads=heads)


def retry_thr(thr, nh):
    """the final head's slot holds the retry threshold; DISABLED (or absent) = no retry"""
    if thr is None or len(thr) < nh or thr[nh - 1] == DISABLED:
        return None
    return thr[nh - 1]


# ---------------------------------------------------------------- batched (same arithmetic, for fast evaluation)
def conv_layer_batch(x, L):
    """x: int64 [N,C,H,W] -> [N,Cout,H',W'] with exactly conv_layer's arithmetic."""
    N, C, H, W = x.shape
    xp = np.zeros((N, C, H + 2, W + 2), dtype=np.int64)
    xp[:, :, 1:-1, 1:-1] = x
    w = L["w"]
    acc = np.zeros((N, w.shape[0], H, W), dtype=np.int64)
    for ky in range(3):
        for kx in range(3):
            acc += np.einsum("oc,nchw->nohw", w[:, :, ky, kx], xp[:, :, ky:ky + H, kx:kx + W], optimize=True)
    acc += L["b"][None, :, None, None]
    acc = np.clip(acc, -ACC_SAT, ACC_SAT - 1)
    S = L["S"]
    y = (acc * L["M"][None, :, None, None] + ((1 << (S - 1)) if S > 0 else 0)) >> S
    y = np.clip(y, 0, 255)
    if L["pool"]:
        y = y.reshape(N, y.shape[1], H // 2, 2, W // 2, 2).max(axis=(3, 5))
    return y


def logits_batch(p, imgs_nhwc, bs=256):
    """Returns a list (one per exit) of int64 logits [N,4] for uint8 images [N,32,32,3]."""
    ex = exits(p)
    out = [[] for _ in ex]
    for k in range(0, len(imgs_nhwc), bs):
        x = np.asarray(imgs_nhwc[k:k + bs], dtype=np.int64).transpose(0, 3, 1, 2)
        for i, L in enumerate(p["layers"]):
            x = conv_layer_batch(x, L)
            if i in ex:
                h = ex.index(i)
                Hd = p["heads"][h]
                out[h].append(np.einsum("kc,nc->nk", Hd["w"], pool_feat(x, Hd.get("bins", 1))) + Hd["b"])
    return [np.concatenate(o) for o in out]


def logits_flip_final(p, imgs_nhwc, bs=256):
    """final-head logits of the left-right mirrored images (the retry pass), int64 [N,4]"""
    return logits_batch(p, np.asarray(imgs_nhwc)[:, :, ::-1, :], bs)[-1]


def cascade_retry(zs, zflip, thr, rt):
    """cascade() plus the mirrored retry: images reaching the final head with margin < rt use zs[-1] + zflip.
    exit index 0-based; len(zs) = retried."""
    pred, ex = cascade(zs, thr)
    if rt is None:
        return pred, ex
    s = np.sort(zs[-1], 1)
    r = (ex == len(zs) - 1) & ((s[:, -1] - s[:, -2]) < rt)
    pred = pred.copy(); ex = ex.copy()
    pred[r] = (zs[-1] + zflip)[r].argmax(1)
    ex[r] = len(zs)
    return pred, ex


def cascade(zs, thr):
    """Vectorised cascade decision. zs: list of [N,4] logits per exit; thr: list per early exit.
    Returns (pred [N], exit_index [N] 0-based)."""
    n = len(zs[0])
    pred = np.full(n, -1)
    ex = np.full(n, len(zs) - 1)
    for h, z in enumerate(zs):
        s = np.sort(z, 1)
        take = (pred < 0) & ((h == len(zs) - 1) | ((s[:, -1] - s[:, -2]) >= (thr[h] if h < len(thr) else 0)))
        pred[take] = z[take].argmax(1)
        ex[take] = h
    return pred, ex
