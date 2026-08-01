"""Single-frame sensor spikes (encoder glitches) removed with a small median filter. State
only, never action or effort: action is the policy's training target and must stay exactly what
the teleoperator commanded, and effort is Task 1/2's contact-detection signal -- median-filtering
it would smooth out exactly the transients that make it useful.

DEFAULT OFF -- registered and available, but not in any shipped recipe. Auditing what it
actually did was the reason: it rewrote **6.5% of all state values** (mean across 50 episodes),
and Task 1 found *no* defect for it to be correcting -- 0 NaN/Inf, 0 frozen joints, and the
acceleration-spike detector was itself shown to be a percentile tautology. So this was silently
modifying 1-in-15 state values with no identified defect to point at, which is the same argument
that keeps Savitzky-Golay smoothing disabled: do not modify the data a policy trains on unless
you can name the thing you are fixing. Enable it explicitly (`- {name: spike_median, kernel: 3}`)
on a dataset where encoder glitches are actually demonstrated.
"""
from scipy.signal import medfilt

from pipeline.registry import register


@register("spike_median")
def spike_median(ep, kernel=3):
    import numpy as np
    before = ep["state"].copy()
    cleaned = np.zeros_like(ep["state"])
    for j in range(ep["state"].shape[1]):
        cleaned[:, j] = medfilt(ep["state"][:, j], kernel_size=kernel)
    ep["state"] = cleaned
    changed_frac = float(np.mean(np.abs(cleaned - before) > 1e-6))
    return ep, {"state_frac_changed": changed_frac}
