"""Task 4 — a MILESTONE-BASED success criterion, replacing pooled action MAE.

Why this exists. Action MAE measures single-step next-action prediction error. It is beaten 26x by
"repeat the previous frame's action" (measured, Task 5), because at 50 fps consecutive actions
barely differ -- so it rewards temporal smoothness, not task competence. It also has no
relationship to whether the task was accomplished.

This scores the thing that actually matters: **did the four task milestones occur, in order?**

The four come from Task 2's phase investigation of what this task actually is (two arms, two
objects, staggered -- NOT a handoff, which was the wrong first read):

    M1  left  gripper CLOSES   -> coffee pod grasped
    M2  left  gripper OPENS    -> pod placed / inserted into the machine
    M3  right gripper CLOSES   -> dripper basket grasped
    M4  right gripper OPENS    -> basket seated

Detection reuses Task 2's weak labeler verbatim (`gripper_events` for closes, plus
`gripper_release_events` for opens -- the relative-drop detector, because the operator never fully
re-opens the left gripper so a threshold crossing finds it in only 15/50 episodes).

Properties that make this better than MAE:
  * **Task-level, not per-frame.** Answers "did it work", not "was frame 812 close".
  * **Not gameable by persistence.** Repeating the last action forever produces ZERO gripper
    transitions, so the trivial baseline that beats MAE 26x scores 0/4 here.
  * **Staged.** 3/4 (grasped the basket but never seated it) is a different failure from 0/4
    (never grasped anything), and a single scalar cannot say which.
  * **Ordered.** Milestones out of sequence are not a success even if all four fire.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TASK2 = Path("/home/asurite.ad.asu.edu/akaush39/OpenArm/Task02")
TASK3 = Path("/home/asurite.ad.asu.edu/akaush39/OpenArm/Task03")

# Task 2 and Task 3 both ship a package literally named `pipeline`, so putting both on sys.path
# makes one silently shadow the other. Load Task 2's weak labeler by file path instead -- this is
# the SAME detector Task 2 validated, imported rather than reimplemented, so the milestone
# definitions cannot drift from the labeling task's.
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("t2_weak_labels", TASK2 / "pipeline" / "weak_labels.py")
_wl = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_wl)
LEFT_GRIPPER, RIGHT_GRIPPER = _wl.LEFT_GRIPPER, _wl.RIGHT_GRIPPER
gripper_events, gripper_release_events = _wl.gripper_events, _wl.gripper_release_events

sys.path.insert(0, str(TASK3))   # for pipeline.compat (LeRobotDataset shim)

REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

MILESTONES = ["M1_pod_grasped", "M2_pod_placed", "M3_basket_grasped", "M4_basket_seated"]


# A gripper must actually traverse a meaningful fraction of its normal range for its transitions
# to be real. Dataset-wide reference spans, measured on all 50 episodes.
REF_SPAN = {LEFT_GRIPPER: 0.86, RIGHT_GRIPPER: 0.58}
MIN_SPAN_FRAC = 0.25      # channel must move >=25% of its usual span to be trusted
# 0.5 s at 50 fps. Chosen from the data, not rounded to a nice number: the fastest real basket
# transport in 50 episodes is 50 frames, and the drop failure this must catch is 6 frames. A gate
# of 50 would sit exactly on the real minimum and reject the next episode one frame quicker, so it
# is placed at 25 -- 2x below the fastest genuine transport, 4x above the failure.
MIN_HOLD_FRAMES = 25


def _channel_moved(state, gidx):
    """Guard against the normalisation trap. `gripper_events` scales by THIS array's min/max, so a
    channel that never actually moves gets its sensor NOISE stretched to full scale and invents
    transitions. Measured: truncating an episode before the right arm acts left that channel with
    a range of 0.022 (vs 0.577 when it really moves) -- and the detector duly reported a grasp at
    frame 2. Requiring a real excursion first removes the whole failure mode."""
    return float(np.ptp(state[:, gidx])) >= MIN_SPAN_FRAC * REF_SPAN[gidx]


def extract_milestones(state):
    """state: (T, 14) joint targets. Returns {milestone: frame or None}."""
    out = {}

    left_ok, right_ok = _channel_moved(state, LEFT_GRIPPER), _channel_moved(state, RIGHT_GRIPPER)
    l_close, l_open_thr = gripper_events(state, LEFT_GRIPPER) if left_ok else ([], [])
    r_close, r_open_thr = gripper_events(state, RIGHT_GRIPPER) if right_ok else ([], [])
    l_open_drop = gripper_release_events(state, LEFT_GRIPPER) if left_ok else []
    r_open_drop = gripper_release_events(state, RIGHT_GRIPPER) if right_ok else []

    def first_after(arr, after):
        arr = np.asarray(arr)
        if arr.size == 0:
            return None
        if after is None:
            return int(arr[0])
        later = arr[arr > after]
        return int(later[0]) if later.size else None

    out["M1_pod_grasped"] = int(l_close[0]) if len(l_close) else None
    # release: prefer the threshold crossing where it exists (exact frame), else the relative-drop
    # detector -- the same fallback order Task 2 measured as strictly better.
    m2 = first_after(l_open_thr, out["M1_pod_grasped"])
    if m2 is None:
        m2 = first_after(l_open_drop, out["M1_pod_grasped"])
    out["M2_pod_placed"] = m2

    out["M3_basket_grasped"] = int(r_close[0]) if len(r_close) else None
    m4 = first_after(r_open_thr, out["M3_basket_grasped"])
    if m4 is None:
        m4 = first_after(r_open_drop, out["M3_basket_grasped"])
    out["M4_basket_seated"] = m4
    return out


def score(milestones):
    """Staged score + ordering check. Success = all four present AND correctly ordered."""
    present = [milestones[m] is not None for m in MILESTONES]
    n_hit = int(sum(present))

    frames = [milestones[m] for m in MILESTONES]
    order_ok = True
    reasons = []
    # An object held for a handful of frames was not transported -- it was dropped. Without this
    # a synthetic "releases 5 frames after grasping" episode scored a full 4/4 pass.
    if present[0] and present[1] and (frames[1] - frames[0]) < MIN_HOLD_FRAMES:
        order_ok = False
        reasons.append(f"pod held only {frames[1]-frames[0]} frames (<{MIN_HOLD_FRAMES}) -- dropped, not transported")
    if present[2] and present[3] and (frames[3] - frames[2]) < MIN_HOLD_FRAMES:
        order_ok = False
        reasons.append(f"basket held only {frames[3]-frames[2]} frames (<{MIN_HOLD_FRAMES}) -- dropped, not seated")
    if present[0] and present[1] and not (frames[0] < frames[1]):
        order_ok = False; reasons.append("pod released before grasped")
    if present[2] and present[3] and not (frames[2] < frames[3]):
        order_ok = False; reasons.append("basket released before grasped")
    # Task 2 measured left leading right in 50/50 episodes (600+ frame gap); a run where the
    # right arm acts first is not this task being performed correctly.
    if present[0] and present[2] and not (frames[0] < frames[2]):
        order_ok = False; reasons.append("right arm acted before left")

    return {
        "milestones": milestones,
        "n_milestones_hit": n_hit,
        "staged_score": f"{n_hit}/4",
        "order_ok": order_ok,
        "order_violations": reasons,
        "success": bool(n_hit == 4 and order_ok),
    }


def corrupt(state, mode):
    """Deliberate failures. A criterion that has only ever seen successes is unvalidated -- the
    same argument as Task 3's synthetic-corruption harness for gates that fire on 0/50."""
    s = state.copy()
    if mode == "truncate_before_basket":       # stops after the pod, never does the basket
        return s[:700]
    if mode == "never_grasps":                 # gripper frozen open the whole episode
        s[:, LEFT_GRIPPER] = s[0, LEFT_GRIPPER]
        s[:, RIGHT_GRIPPER] = s[0, RIGHT_GRIPPER]
        return s
    if mode == "drops_pod_immediately":        # left gripper opens right after closing
        lc, _ = gripper_events(s, LEFT_GRIPPER)
        if len(lc):
            s[lc[0] + 5:, LEFT_GRIPPER] = s[0, LEFT_GRIPPER]
        return s
    if mode == "frozen_action":                # what "repeat the previous action" produces
        return np.repeat(s[:1], len(s), axis=0)
    raise ValueError(mode)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="lerobot/aloha_static_coffee")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from pipeline.compat import LeRobotDataset
    ds = LeRobotDataset(args.repo)
    cols = [c for c in ds.hf_dataset.column_names if c.startswith("observation.images")]
    df = ds.hf_dataset.remove_columns(cols).to_pandas()
    S = np.stack(df["observation.state"].to_numpy()).astype(float)
    ep = df["episode_index"].to_numpy()

    print("=== (1) REAL episodes: the criterion must fire on demonstrations that succeeded ===")
    per_ep, hits = {}, []
    for e in np.unique(ep):
        r = score(extract_milestones(S[ep == e]))
        per_ep[int(e)] = r
        hits.append(r["n_milestones_hit"])
    n_succ = sum(r["success"] for r in per_ep.values())
    print(f"  success (4/4 + ordered): {n_succ}/50")
    from collections import Counter
    print(f"  staged distribution    : {dict(sorted(Counter(hits).items()))}")
    bad = {e: r for e, r in per_ep.items() if not r["success"]}
    for e, r in list(bad.items())[:5]:
        miss = [m for m in MILESTONES if r["milestones"][m] is None]
        print(f"    ep{e}: {r['staged_score']} missing={miss} order_ok={r['order_ok']} {r['order_violations']}")

    print()
    print("=== (2) SYNTHETIC failures: the criterion must REJECT these ===")
    controls = {}
    base = S[ep == 0]
    for mode in ("truncate_before_basket", "never_grasps", "drops_pod_immediately", "frozen_action"):
        r = score(extract_milestones(corrupt(base, mode)))
        controls[mode] = r
        flag = "REJECTED ok" if not r["success"] else "*** WRONGLY PASSED ***"
        print(f"  {mode:26s} {r['staged_score']}  {flag}")

    out = {
        "criterion": "all 4 task milestones present and correctly ordered",
        "milestones": {
            "M1_pod_grasped": "left gripper closes",
            "M2_pod_placed": "left gripper opens (relative-drop detector; threshold finds only 15/50)",
            "M3_basket_grasped": "right gripper closes",
            "M4_basket_seated": "right gripper opens",
        },
        "why_better_than_mae": "MAE scores single-step prediction error and is beaten 26x by "
                               "repeat-previous-action. This is task-level, staged, ordered, and "
                               "the persistence baseline scores 0/4 on it because a frozen action "
                               "sequence contains no gripper transitions at all.",
        "real_episodes": {"n": int(len(per_ep)), "n_success": int(n_succ),
                          "staged_distribution": {str(k): v for k, v in sorted(Counter(hits).items())},
                          "per_episode": {str(k): v for k, v in per_ep.items()}},
        "synthetic_failure_controls": controls,
        "limitation": "Milestones are detected from the GRIPPER CHANNEL, so this verifies the "
                      "gripper opened and closed in the right order at plausible times -- not that "
                      "an object was truly acquired or correctly seated. Confirming that needs the "
                      "wrist camera (see success_detector.py) or a simulator. It is a necessary "
                      "condition for success, not a sufficient one.",
    }
    dest = Path(args.out) if args.out else REPORTS / "milestone_success.json"
    dest.write_text(json.dumps(out, indent=2, default=str))
    print(f"\n[done] wrote {dest}")
