"""Runtime threshold presets for the ZERO7 classifier."""

CORE_MHZ = 125
DISABLED = (1 << 31) - 1
MODES = ("adaptive", "selective", "accuracy")
AUTO = "auto"  # load governor: the FPGA picks the depth per frame from what is arriving on the link
SELECTIVE_RETRY = 76303  # 25th percentile of v3e held-out margins, train/calib_selective.py


def thresholds(mode, adaptive):
    """Use the highest enabled retry threshold to run both views of every image."""
    if mode == "adaptive":
        return list(adaptive)
    if mode == "selective":
        return [DISABLED] * (len(adaptive) - 1) + [SELECTIVE_RETRY]
    if mode == "accuracy":
        # The final slot is special. INT_MAX disables retry altogether.
        return [DISABLED] * (len(adaptive) - 1) + [DISABLED - 1]
    if mode == "single":
        return [DISABLED] * len(adaptive)
    if mode == "capped":
        return [adaptive[0], 0, DISABLED - 1, 0]
    if mode == "steady":
        return [DISABLED, DISABLED, DISABLED - 1, 0]
    if mode in (AUTO, "four"):
        # Word 4 requires the four-level RTL. Older builds interpret it as Auto.
        return list(adaptive[:-1]) + [DISABLED - 1, 4 if mode == "four" else 0]
    raise ValueError(f"unknown inference mode {mode}")
