"""Step 4: agreement metrics for temporal segmentation. Not Cohen's kappa — kappa assumes
pre-aligned discrete items, and phase segmentation has no fixed items (annotators disagree
about *where* boundaries fall and *how many* segments exist). Kappa computed per frame would
punish a 2-frame boundary shift as heavily as mislabeling an entire phase, and can't score
segment-count disagreement at all. Temporal IoU and F1@k (standard in action segmentation)
tolerate boundary jitter and still penalize actually-wrong segmentations.

No second annotator was available for this task, so what's measured here is weak-label vs.
my own manual correction (grounded in the wrist-camera + gripper-channel evidence gathered
in Step 0) on 2 episodes — not true multi-annotator IAA. It measures how much correction the
bootstrap saves, not label reliability. Say so wherever this number is reported.
"""
import numpy as np


def temporal_iou(a, b):
    lo = max(a["start_frame"], b["start_frame"])
    hi = min(a["end_frame"], b["end_frame"])
    intersection = max(0, hi - lo + 1)
    union = (a["end_frame"] - a["start_frame"] + 1) + (b["end_frame"] - b["start_frame"] + 1) - intersection
    return intersection / union if union > 0 else 0.0


def f1_at_iou(pred_segs, gt_segs, iou_thr=0.25):
    """Segment-level F1: a predicted segment counts as a true positive if it matches an
    unmatched ground-truth segment of the same phase at IoU >= iou_thr (greedy, standard in
    action-segmentation eval, e.g. MSTCN's F1@{10,25,50})."""
    matched_gt = set()
    tp = 0
    for p in pred_segs:
        best_iou, best_j = 0.0, None
        for j, g in enumerate(gt_segs):
            if j in matched_gt or g["phase"] != p["phase"]:
                continue
            iou = temporal_iou(p, g)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thr:
            tp += 1
            matched_gt.add(best_j)
    precision = tp / len(pred_segs) if pred_segs else 0.0
    recall = tp / len(gt_segs) if gt_segs else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "n_pred": len(pred_segs), "n_gt": len(gt_segs)}


def mean_tiou(pred_segs, gt_segs):
    """For each ground-truth segment, the best-IoU same-phase prediction; averaged."""
    ious = []
    for g in gt_segs:
        best = 0.0
        for p in pred_segs:
            if p["phase"] == g["phase"]:
                best = max(best, temporal_iou(p, g))
        ious.append(best)
    return float(np.mean(ious)) if ious else 0.0


def mof_tolerant(pred_segs, gt_segs, n_frames, tolerance=5):
    """Frame accuracy (mean-over-frames) that forgives a ±tolerance-frame boundary shift:
    a frame is "correct" if the predicted phase at that frame matches the ground-truth phase
    at ANY frame within +/- tolerance. Tolerance set to 5 frames (100ms @ 50fps) to match
    Task 1's measured 0-5 frame action-state lag — judging boundaries tighter than the
    system's own synchronization uncertainty isn't meaningful."""
    def to_array(segs):
        arr = np.full(n_frames, "", dtype=object)
        for s in segs:
            arr[s["start_frame"]:s["end_frame"] + 1] = s["phase"]
        return arr

    pred_arr, gt_arr = to_array(pred_segs), to_array(gt_segs)
    correct = 0
    for i in range(n_frames):
        lo, hi = max(0, i - tolerance), min(n_frames, i + tolerance + 1)
        if pred_arr[i] in gt_arr[lo:hi]:
            correct += 1
    return correct / n_frames
