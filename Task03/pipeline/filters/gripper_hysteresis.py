"""Defensive transform: Task 1 measured 0/50 episodes with gripper chatter on this dataset (max
observed crossing rate 0.23 Hz vs. a >5 Hz debounce concern), so this should be a near-no-op
here. Shipped anyway because a curation pipeline that only works on data it has already seen is
not a pipeline -- Step 8's synthetic-corruption harness injects real chatter to prove this
actually declutters when it needs to.

First implementation replaced each Schmitt-trigger run with its median, which was wrong: on this
dataset the "closed" state is not a flat plateau (the gripper cycles through several distinct
real positions -- e.g. 0.85 -> 0.55 -> 0.82 -> 0.41 -- while staying above the open/closed
midpoint), so a whole-run median destroyed real signal on ~76% of frames, the opposite of a
defensive no-op. Caught by checking the reported change-fraction against the "should be near
zero" claim instead of trusting the code because it ran without error.
"""
import numpy as np

from pipeline.registry import register

LEFT_GRIPPER, RIGHT_GRIPPER = 6, 13


def _declutter_channel(g, band, min_chatter_run=5):
    """Schmitt-trigger the channel into open/closed runs. Runs SHORTER than min_chatter_run
    frames are chatter candidates. ADJACENT short runs are merged into one chatter block first
    (sustained chatter is a sequence of many short runs, not one) and the whole merged block is
    linearly interpolated from the last genuinely stable value before it to the first genuinely
    stable value after it -- interpolating from the raw neighbor of each individual short run
    was the bug in the first version of this fix: when runs are 1 frame long and adjacent, a
    run's "neighbor" is itself inside the chatter, so anchoring to it just reproduces the
    oscillation instead of removing it. Runs at or above min_chatter_run length are left
    completely untouched, including whatever real continuous motion they contain -- this is
    what makes the transform a true no-op on a channel with no short spurious runs."""
    g_norm = (g - g.min()) / (np.ptp(g) + 1e-9)
    closed = np.zeros(len(g_norm), dtype=bool)
    s = False
    for i, v in enumerate(g_norm):
        if not s and v > 0.5 + band:
            s = True
        elif s and v < 0.5 - band:
            s = False
        closed[i] = s

    runs = []
    run_start = 0
    for i in range(1, len(closed) + 1):
        if i == len(closed) or closed[i] != closed[run_start]:
            runs.append((run_start, i))
            run_start = i

    # merge adjacent short runs into contiguous chatter blocks
    blocks = []
    cur_start = None
    for start, end in runs:
        is_short = (end - start) < min_chatter_run
        if is_short:
            if cur_start is None:
                cur_start = start
            cur_end = end
        else:
            if cur_start is not None:
                blocks.append((cur_start, cur_end))
                cur_start = None
    if cur_start is not None:
        blocks.append((cur_start, cur_end))

    out = g.copy()
    for start, end in blocks:
        lo = g[start - 1] if start > 0 else (g[end] if end < len(g) else g[start])
        hi = g[end] if end < len(g) else lo
        out[start:end] = np.linspace(lo, hi, end - start + 2)[1:-1]
    return out


@register("gripper_hysteresis")
def gripper_hysteresis(ep, band=0.15, min_chatter_run=5):
    changed_frames = 0
    for gcol in (LEFT_GRIPPER, RIGHT_GRIPPER):
        raw = ep["state"][:, gcol]
        cleaned = _declutter_channel(raw, band, min_chatter_run)
        changed_frames += int(np.sum(np.abs(cleaned - raw) > 1e-6))
        ep["state"][:, gcol] = cleaned
    return ep, {"gripper_frames_decluttered": changed_frames}
