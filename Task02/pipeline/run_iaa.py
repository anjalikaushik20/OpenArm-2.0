"""Step 4: compute weak-label-vs-manual-correction agreement on episodes 0 and 25.

The "manual correction" segments below are my own relabeling, grounded in the same evidence
gathered in Step 0 (cam_high + both wrist-camera contact sheets, plus the raw gripper-channel
trace) — not a second independent annotator. See pipeline/iaa.py's module docstring for why
this number is reported as "correction effort saved," not true IAA.

Key correction the weak labeler systematically misses (confirmed in both episodes' raw
gripper traces): the left gripper's release-into-machine settles at a partial value (~0.41-0.46
normalized) that never crosses back below the Schmitt-trigger's "open" threshold, so the weak
labeler folds place/release/retreat into one long "transport" segment for the whole back half
of the episode. The manual correction below splits that block using the same visual evidence
from Step 0 (a torque/gripper-value shift around frame 560/480-520 matches the moment the pod
visibly leaves the wrist camera's view).
"""
import json
from pathlib import Path

from iaa import f1_at_iou, mean_tiou, mof_tolerant

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

MANUAL_CORRECTIONS = {
    0: {
        "left_arm": [
            {"start_frame": 0, "end_frame": 73, "phase": "reach"},
            {"start_frame": 74, "end_frame": 89, "phase": "grasp"},
            {"start_frame": 90, "end_frame": 559, "phase": "transport"},
            {"start_frame": 560, "end_frame": 649, "phase": "place_release"},
            {"start_frame": 650, "end_frame": 1099, "phase": "retreat"},
        ],
        "right_arm": [
            {"start_frame": 0, "end_frame": 570, "phase": "idle"},
            {"start_frame": 571, "end_frame": 761, "phase": "reach"},
            {"start_frame": 762, "end_frame": 779, "phase": "grasp"},
            {"start_frame": 780, "end_frame": 823, "phase": "transport"},
            {"start_frame": 824, "end_frame": 839, "phase": "place_release"},
            {"start_frame": 840, "end_frame": 1099, "phase": "retreat"},
        ],
    },
    25: {
        "left_arm": [
            {"start_frame": 0, "end_frame": 59, "phase": "reach"},
            {"start_frame": 60, "end_frame": 74, "phase": "grasp"},
            {"start_frame": 75, "end_frame": 459, "phase": "transport"},
            {"start_frame": 460, "end_frame": 559, "phase": "place_release"},
            {"start_frame": 560, "end_frame": 1099, "phase": "retreat"},
        ],
        "right_arm": [
            {"start_frame": 0, "end_frame": 491, "phase": "idle"},
            {"start_frame": 492, "end_frame": 686, "phase": "reach"},
            {"start_frame": 687, "end_frame": 699, "phase": "grasp"},
            {"start_frame": 700, "end_frame": 757, "phase": "transport"},
            {"start_frame": 758, "end_frame": 774, "phase": "place_release"},
            {"start_frame": 775, "end_frame": 1099, "phase": "retreat"},
        ],
    },
}

if __name__ == "__main__":
    weak = json.loads((REPORTS / "weak_labels.json").read_text())
    results = {}
    for ep, correction in MANUAL_CORRECTIONS.items():
        ep_result = {}
        for arm in ["left_arm", "right_arm"]:
            pred = weak["episodes"][str(ep)][arm]
            gt = correction[arm]
            ep_result[arm] = {
                "tiou": mean_tiou(pred, gt),
                "f1_at_0.25": f1_at_iou(pred, gt, iou_thr=0.25)["f1"],
                "f1_at_0.25_detail": f1_at_iou(pred, gt, iou_thr=0.25),
                "mof_tolerant_5frames": mof_tolerant(pred, gt, n_frames=1100, tolerance=5),
                "n_weak_segments": len(pred),
                "n_manual_segments": len(gt),
            }
        results[ep] = ep_result

    all_tious = [v["tiou"] for ep in results.values() for v in ep.values()]
    all_f1s = [v["f1_at_0.25"] for ep in results.values() for v in ep.values()]
    all_mof = [v["mof_tolerant_5frames"] for ep in results.values() for v in ep.values()]

    out = {
        "note": "weak-label vs. manual correction on 2 episodes (0, 25) x 2 arms — NOT true "
                "multi-annotator IAA (no second annotator available). Measures correction "
                "effort saved by the bootstrap, not label reliability.",
        "boundary_tolerance_frames": 5,
        "boundary_tolerance_rationale": "matches Task 1's measured 0-5 frame action-state lag",
        "per_episode": results,
        "aggregate": {
            "mean_tiou": sum(all_tious) / len(all_tious),
            "mean_f1_at_0.25": sum(all_f1s) / len(all_f1s),
            "mean_mof_tolerant_5frames": sum(all_mof) / len(all_mof),
        },
    }
    (REPORTS / "iaa.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["aggregate"], indent=2))
    for ep, r in results.items():
        for arm, v in r.items():
            print(f"ep{ep} {arm}: tIoU={v['tiou']:.3f} F1@0.25={v['f1_at_0.25']:.3f} MoF(±5f)={v['mof_tolerant_5frames']:.3f} (weak={v['n_weak_segments']} segs, manual={v['n_manual_segments']} segs)")
    print(f"wrote {REPORTS / 'iaa.json'}")
