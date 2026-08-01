"""Gates drop whole episodes; they never edit frames (that's what transforms are for). All four
fire on 0/50 episodes of this dataset -- Task 1 already established it's clean on every axis
these check. Shipped anyway: a gate that has never fired is unproven, not unnecessary. Step 8's
synthetic-corruption harness is what turns "fires on 0/50" from an anticlimax into evidence these
actually work.

Signature: gate_fn(ep, params) -> (keep: bool, report: dict). Gates run AFTER transforms
(including dwell_trim), since trimming is exactly what can push an episode under min_length.
"""
import numpy as np

from pipeline.registry import register


@register("no_nan")
def no_nan(ep, **kwargs):
    bad = (~np.isfinite(ep["state"]).all()) or (~np.isfinite(ep["action"]).all()) or (~np.isfinite(ep["effort"]).all())
    return (not bad), {"nan_or_inf_found": bool(bad)}


@register("timestamp_gaps")
def timestamp_gaps(ep, tolerance_s=0.03, **kwargs):
    t = ep["timestamp"]
    if len(t) < 2:
        return True, {"n_gaps": 0, "non_monotonic": False}
    diffs = np.diff(t)
    non_monotonic = bool((diffs <= 0).any())
    n_gaps = int((diffs > tolerance_s).sum())
    keep = (not non_monotonic) and n_gaps == 0
    return keep, {"n_gaps": n_gaps, "non_monotonic": non_monotonic}


@register("min_length")
def min_length(ep, frames=100, **kwargs):
    n = len(ep["state"])
    return (n >= frames), {"length": int(n), "threshold": frames}


@register("blur_frac_gate")
def blur_frac_gate(ep, cam="cam_left_wrist", blur_frac_threshold=0.1152, **kwargs):
    """AGGRESSIVE ONLY -- not in the conservative recipe. Drops episodes whose fraction of
    below-p10-blur frames exceeds a fixed threshold (Task 1's population p75, ~0.115,
    precomputed from audit_episodes.csv so this gate doesn't need a two-pass architecture).

    Ships with its bias stated, not hidden: Task 1 measured blur correlating with joint speed
    at r = -0.367, so this gate is a slow-episode selector wearing a video-quality costume. It
    exists to demonstrate that shipping a risky filter WITH its cost quantified (see the
    aggressive-vs-conservative action-histogram KS statistic in the curation report) is better
    than not shipping it, not because it's recommended."""
    if cam not in ep.get("quality_full", {}):
        return True, {"blur_frac": None, "note": "camera not scored, gate is a no-op"}
    idx = ep["video_orig_idx"]
    lap = ep["quality_full"][cam]["lap_var"][idx]
    thr = ep["quality_thresholds"][cam]["blur_p10"]
    blur_frac = float(np.mean(lap < thr)) if len(lap) else 0.0
    keep = blur_frac <= blur_frac_threshold
    return keep, {"blur_frac": blur_frac, "threshold": blur_frac_threshold}
