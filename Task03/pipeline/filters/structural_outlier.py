"""Episode-level structural outlier detection from Task 2's weak-label phase segments.

Why this exists: every other detector in this pipeline asks "is this signal corrupt?" (NaN,
timestamp gap, blur, torque spike). This one asks a categorically different question -- "was this
demonstration *performed* differently from the others?" -- and it is the only stage that can
catch a human problem (hesitation, a fumbled approach, a re-grasp) rather than a sensor or
encoding one.

It is also the only consumer of Task 2's output. Before this filter, Task 2 produced weak-label
segments for all 50 episodes and the curation pipeline used none of them, which left three
supposedly-chained tasks with a dead link in the middle.

Disposition is ANNOTATE, never DROP, for the same reason Task 1 gives for blur: "unusual" is not
"bad" (a longer transport may be a *more careful* demonstration), the threshold has no natural
gap to cut at, and dropping episodes for atypicality narrows behavioural diversity. It emits a
review-queue column and the name of the deviating feature, so a human knows what to look for
before opening the video.
"""
import json
from pathlib import Path

import numpy as np

from pipeline.registry import register

TASK2_WEAK_LABELS = Path("/home/asurite.ad.asu.edu/akaush39/OpenArm/Task02/reports/weak_labels.json")

# Feature selection is deliberate, not "z-score everything". Auditing all 20 extractable
# phase features found three failure modes that a naive implementation walks straight into:
#   * CONSTANT features -- l_grasp_dur / r_grasp_dur / r_place_release_dur are all exactly 10
#     frames, std 0.0. That is not signal, it is GRASP_RELEASE_WINDOW=5 (+/-5) baked into the
#     weak labeler. Dividing by their spread is a divide-by-zero.
#   * COLLINEAR features -- l_reach_dur is identical to l_grasp_start (reach ends where grasp
#     begins); l_transport_start = l_grasp_start + 10; handover_gap = r_grasp_start -
#     l_grasp_start. Including all of them counts one deviation three or four times and
#     silently inflates an episode's score.
#   * TRIVIAL features -- l_reach_start / r_reach_start are ~0 in every episode.
# What remains is this set: independent, non-degenerate, and behaviourally interpretable.
FEATURES = (
    "l_grasp_start",     # when the left arm engages the pod
    "r_grasp_start",     # when the right arm engages the basket
    "r_transport_dur",   # how long the basket is carried
    "r_retreat_dur",     # how long the withdrawal takes
    "l_nseg",            # motion fragmentation (hesitation proxy)
    "r_nseg",
    "n_torque",          # contact events flagged by Task 1's detector
)

_CACHE = {}


def _episode_features(v):
    by = {}
    for track in ("left_arm", "right_arm"):
        for s in v[track]:
            by.setdefault((track[0], s["phase"]), []).append(s)

    def start(t, p):
        return by[(t, p)][0]["start_frame"] if (t, p) in by else np.nan

    def dur(t, p):
        return sum(x["end_frame"] - x["start_frame"] + 1 for x in by[(t, p)]) if (t, p) in by else np.nan

    return {
        "l_grasp_start": start("l", "grasp"),
        "r_grasp_start": start("r", "grasp"),
        "r_transport_dur": dur("r", "transport"),
        "r_retreat_dur": dur("r", "retreat"),
        "l_nseg": len(v["left_arm"]),
        "r_nseg": len(v["right_arm"]),
        "n_torque": len(v["candidate_failure_frames"]),
    }


def _population_stats(path):
    """Median + MAD, not mean + std: a plain z-score divides by a standard deviation that is
    itself inflated by the outlier it is trying to find. Cached -- the population scale must be
    computed once over all episodes, not per-episode."""
    key = str(path)
    if key in _CACHE:
        return _CACHE[key]
    w = json.loads(Path(path).read_text())
    feats = {int(e): _episode_features(v) for e, v in w["episodes"].items()}
    X = np.array([[feats[e][k] for k in FEATURES] for e in sorted(feats)], dtype=float)
    med = np.nanmedian(X, axis=0)
    mad = np.nanmedian(np.abs(X - med), axis=0) * 1.4826
    mad[mad == 0] = np.nan          # a zero-spread feature carries no information; exclude it
    _CACHE[key] = (feats, med, mad)
    return _CACHE[key]


@register("structural_outlier")
def structural_outlier(ep, weak_labels_path=None, z_threshold=3.5, **kwargs):
    """Emit review.structural_z (robust MAD z-score) + the dominant deviating feature name.

    z_threshold defaults to 3.5. Reported honestly as a judgement call, not a discovery: on this
    dataset the flag count runs 9 / 5 / 4 / 0 at thresholds 3.0 / 3.5 / 4.0 / 5.0, with no
    natural gap to cut at -- which is what a clean dataset with no dramatic outliers looks like.
    """
    path = weak_labels_path or TASK2_WEAK_LABELS
    if not Path(path).exists():
        return ep, {"available": False, "reason": f"Task 2 weak labels not found at {path}"}

    feats, med, mad = _population_stats(path)
    ei = ep["episode_index"]
    if ei not in feats:
        return ep, {"available": False, "reason": f"episode {ei} absent from weak labels"}

    x = np.array([feats[ei][k] for k in FEATURES], dtype=float)
    z = np.abs((x - med) / mad)                      # NaN for excluded/degenerate features
    if np.all(np.isnan(z)):
        return ep, {"available": False, "reason": "no usable features"}

    top = int(np.nanargmax(z))
    z_max = float(z[top])
    is_outlier = bool(z_max > z_threshold)

    n = len(ep["state"])
    ep["review.structural_z"] = np.full(n, z_max, dtype="float32")

    return ep, {
        "available": True,
        "structural_z": z_max,
        "dominant_feature": FEATURES[top],
        "feature_value": float(x[top]),
        "population_median": float(med[top]),
        "flagged": is_outlier,
        "z_threshold": z_threshold,
    }
