"""Video defects become per-frame columns, never deletions. Deleting a frame from one camera
breaks the parquet<->mp4 index correspondence and desynchronizes that camera from the other
three and from state -- this is the core answer to "how do you maintain temporal alignment."

Reuses Task 1's precomputed per-frame lap_var/luma scores (reports/frame_scores_*.parquet) --
no video is redecoded for scoring, only for the final re-encode in the write stage. Scores are
looked up through ep["video_orig_idx"], so they stay correctly aligned through lag_correct and
dwell_trim without ever being sliced themselves.
"""
import numpy as np

from pipeline.registry import register


@register("video_quality")
def video_quality(ep, cameras=("cam_left_wrist", "cam_right_wrist"), blur_pct=10, flicker_std_pct=90):
    """Per-camera, per-dataset percentile thresholds -- Laplacian variance is content-dependent
    (wrist p10 = 19.8 vs third-person p10 = 147.3 in Task 1), so a shared threshold across
    cameras would be meaningless. Soft weight (ramp), not a binary mask: a hard cutoff makes the
    retained/discarded boundary arbitrary, a ramp degrades gracefully and lets the training loss
    decide how much to trust a frame instead of the curation stage deciding for it."""
    report = {}
    idx = ep["video_orig_idx"]
    for cam in cameras:
        if cam not in ep["quality_full"]:
            continue
        q = ep["quality_full"][cam]
        thr = ep["quality_thresholds"][cam]["blur_p10"]
        lap = q["lap_var"][idx]
        # soft ramp: 0 at lap_var=0, 1 at lap_var>=thr, linear between. Frames far above the
        # threshold are fully trusted; frames at/near it are partially down-weighted, never zeroed
        # outright (occlusion by the gripper is often the contact moment, not a defect -- Task 1).
        weight = np.clip(lap / max(thr, 1e-6), 0, 1)
        ep[f"quality.{cam}.blur_weight"] = weight.astype("float32")

        luma = q["luma"][idx]
        dluma = np.abs(np.diff(luma, prepend=luma[0] if len(luma) else 0))
        flicker_thr = ep["quality_thresholds"][cam].get("flicker_p90")
        flicker_flag = dluma > flicker_thr if flicker_thr is not None else np.zeros(len(idx), dtype=bool)
        # named _candidate, not _mask: Task 1 confirmed the AE-hunting explanation dominates
        # (motion explains only r^2~0.07 of frame-to-frame luma variance) but a motion confound
        # is not fully ruled out per-frame, so this is not shipped as a confident binary defect.
        ep[f"quality.{cam}.flicker_candidate"] = flicker_flag.astype(bool)

        overexp = (q["clip_hi"][idx] > 0.02) if "clip_hi" in q else np.zeros(len(idx), dtype=bool)
        ep[f"quality.{cam}.overexposed"] = overexp.astype(bool)  # no-ops on this dataset (0% measured, Task 1) -- shipped anyway

        report[cam] = {
            "blur_p10_threshold": float(thr),
            "mean_blur_weight": float(weight.mean()) if len(weight) else None,
            "frac_flicker_candidate": float(flicker_flag.mean()) if len(flicker_flag) else None,
            "frac_overexposed": float(overexp.mean()) if len(overexp) else None,
        }
    return ep, report


@register("torque_review")
def torque_review(ep, **kwargs):
    """Reuse of Task 1 issue #3 / Task 2's weak-label detector: torque-rate spikes unexplained
    by a co-occurring acceleration spike. A review-queue column, not a filter -- there is no
    torque-limit spec to threshold a drop decision against (same caveat as the joint-limit
    proxy), so this flags candidate contact/failure moments for a human, it does not remove
    anything."""
    n = len(ep["state"])
    flags = ep["torque_candidate_full"][:n]
    ep["review.torque_candidate"] = flags.astype(bool)
    return ep, {"candidate_failure_frames": int(flags.sum())}
