"""Task 2 measured video lagging state by ~5 frames (three independent computations agreed,
none at lag 0). This is a resample, not a metadata note: video frame i actually shows what the
state stream experienced i+shift frames earlier, so aligning them means dropping frames from
both ends, not just relabeling them.

Must run before dwell_trim: the trim boundary is defined in state-frame indices, and video must
already be on state's timebase for that boundary to mean the same moment in both streams.
"""

from pipeline.registry import register


@register("lag_correct")
def lag_correct(ep, shift_frames=-5):
    """video[i] shows what state experienced at i - shift (shift is negative, so i + |shift|).
    Re-index video onto state's timebase: drop the first k video frames (so new video[i] = old
    video[i+k], which pairs correctly with unchanged state[i]), and drop the last k state/action/
    effort/timestamp frames (they have no video partner after the shift). Costs k frames/episode."""
    k = abs(shift_frames)
    n_state = len(ep["state"])
    n_video = len(ep["video_orig_idx"])
    if k == 0 or n_state <= k or n_video <= k:
        return ep, {"frames_lost_to_lag": 0}

    ep["state"] = ep["state"][:-k]
    ep["action"] = ep["action"][:-k]
    ep["effort"] = ep["effort"][:-k]
    ep["timestamp"] = ep["timestamp"][:-k]
    ep["video_orig_idx"] = ep["video_orig_idx"][k:]

    # after the shift, state and video arrays must be the same length (rows now pair 1:1)
    n = min(len(ep["state"]), len(ep["video_orig_idx"]))
    for key in ("state", "action", "effort", "timestamp"):
        ep[key] = ep[key][:n]
    ep["video_orig_idx"] = ep["video_orig_idx"][:n]

    return ep, {"frames_lost_to_lag": k}
