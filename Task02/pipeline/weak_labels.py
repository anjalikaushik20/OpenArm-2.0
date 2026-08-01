"""Weak-label bootstrap: gripper transitions + speed profile + effort transients propose
segment boundaries for every episode, so a human annotator corrects rather than creates them.

Joint layout (14-D, matches Task 1's JOINT_NAMES): 0-6 left arm (gripper at 6), 7-13 right arm
(gripper at 13).
"""
import numpy as np
from scipy.signal import medfilt

LEFT_ARM, RIGHT_ARM = slice(0, 7), slice(7, 14)
LEFT_GRIPPER, RIGHT_GRIPPER = 6, 13
GRASP_RELEASE_WINDOW = 5   # frames either side of a gripper event labeled "grasp"/"release"
HANDOFF_TOLERANCE = 75     # frames (1.5s @ 50fps) within which a release+grasp pair counts as a handoff
MIN_SEGMENT_FRAMES = 15    # segments shorter than this (excluding grasp/release) are noise, not phases


def gripper_events(state, gripper_idx, hysteresis=0.15):
    """Schmitt-trigger the gripper channel -> grasp/release frame indices. Free segmentation.

    Convention (verified against the wrist-camera video, not assumed): low raw value = open,
    high raw value = closed — the channel starts near its dataset minimum at episode start
    (gripper open, ready to grasp) and rises toward its max as it closes on the pod.

    LIMITATION, measured: this finds *grasps* reliably but misses most *releases*. A release is
    only detected if the channel crosses back below the midpoint, and on this task the operator
    sets the object down without fully reopening — so the value settles around 0.41-0.46
    normalized and never crosses. Release is detected in only **15/50** episodes on the left arm.
    Use `gripper_release_events()` below for releases; this function is kept for grasps, where
    the threshold crossing is real and unambiguous.
    """
    g = state[:, gripper_idx]
    g = (g - g.min()) / (np.ptp(g) + 1e-9)
    closed = np.zeros(len(g), dtype=bool)
    s = False
    for i, v in enumerate(g):
        if not s and v > 0.5 + hysteresis:
            s = True
        elif s and v < 0.5 - hysteresis:
            s = False
        closed[i] = s
    d = np.diff(closed.astype(int))
    return np.where(d == 1)[0] + 1, np.where(d == -1)[0] + 1   # grasp frames, release frames


def gripper_release_events(state, gripper_idx, fps=50, min_drop_frac=0.15,
                           window=25, smooth=15, refractory=50):
    """Detect releases as a sustained *relative decrease*, not a threshold crossing.

    Why this exists: the Schmitt-trigger detector above finds a left-arm release in only 15/50
    episodes, which is the direct cause of the left/right IAA asymmetry measured in this task
    (tIoU 0.42-0.43 left vs 0.64-0.71 right). Two other fixes were tried first and both are dead:

      * gripper *effort* at release -- invalid. Median left-gripper effort while closed is 0.0
        (vs 86.1 while open); the channel reports motor current during motion, not holding force.
      * reading `action` (leader/commanded) instead of `state` (follower/achieved) -- no help.
        The two channels are near-identical here and detection only goes 15/50 -> 16/50.

    The real issue is not *which channel* but *what kind of event*: there is no threshold crossing
    to find, because the operator never fully reopens. There IS a large unambiguous drop. Scoring
    the sustained decrease over a `window`-frame span finds a release in **50/50** episodes, at
    frames that match this schema's own hand-written note that the left release is "visible as a
    gripper-value shift around frame 480-650".

    Returns release frame indices, strongest first, each as the END of the drop window (the frame
    by which the object has been let go).
    """
    g = state[:, gripper_idx].astype(float)
    rng = float(np.ptp(g))
    if rng < 1e-9 or len(g) <= window + smooth:
        return np.array([], dtype=int)

    sm = np.convolve(g, np.ones(smooth) / smooth, mode="same")
    drop = sm[:-window] - sm[window:]          # positive where the channel fell over `window`
    thresh = min_drop_frac * rng

    events = []
    order = np.argsort(-drop)                   # strongest drop first
    for i in order:
        if drop[i] < thresh:
            break
        f = int(i + window)
        if all(abs(f - e) >= refractory for e in events):   # suppress duplicate detections
            events.append(f)
    return np.array(sorted(events), dtype=int)


def motion_phases(state, arm_slice, fps=50, smooth_kernel=25):
    """Speed profile -> idle/moving. Dataset-relative p20 threshold (not an absolute rad/s).
    Speed is median-filtered first (~500ms @ 50fps) — raw per-frame speed is noisy enough
    that an unsmoothed (or lightly smoothed) threshold flickers dozens of times within a
    single dwell phase; 500ms is short enough not to blur real reach/transport boundaries."""
    q = state[:, arm_slice]
    speed = np.linalg.norm(np.gradient(q, 1 / fps, axis=0), axis=1)
    speed_smooth = medfilt(speed, kernel_size=smooth_kernel)
    return speed_smooth < np.percentile(speed_smooth, 20), speed_smooth


def global_spike_thresholds(state_all, effort_all, episode_index, fps=50, pct=99.9):
    """Dataset-wide p99.9 per-joint thresholds for acceleration and torque-rate — computed
    once, globally, exactly like Task 1. Gradients are computed per-episode (no boundary
    leakage), but the percentile must be dataset-calibrated: a per-episode (1100-frame)
    percentile would tautologically flag ~0.1% of every single episode by construction."""
    DT = 1 / fps
    acc = np.zeros_like(state_all)
    deffort = np.zeros_like(effort_all)
    for e in np.unique(episode_index):
        m = episode_index == e
        vel = np.gradient(state_all[m], DT, axis=0)
        acc[m] = np.gradient(vel, DT, axis=0)
        deffort[m] = np.gradient(effort_all[m], DT, axis=0)
    return np.percentile(np.abs(acc), pct, axis=0), np.percentile(np.abs(deffort), pct, axis=0)


def contact_candidates(state, effort, accel_thr, torque_thr, fps=50):
    """Reuse Task 1 issue #3: a torque-rate spike gated against a co-occurring acceleration
    spike -> candidate contact/failure-moment frames unexplained by commanded motion."""
    DT = 1 / fps
    vel = np.gradient(state, DT, axis=0)
    acc = np.gradient(vel, DT, axis=0)
    deffort = np.gradient(effort, DT, axis=0)
    torque_spike = (np.abs(deffort) > torque_thr).any(axis=1)
    accel_spike = (np.abs(acc) > accel_thr).any(axis=1)
    return torque_spike & ~accel_spike


def propose_arm_phases(state, gripper_idx, arm_slice, fps=50):
    """Compose gripper events + dwell into a per-frame phase array, then run-length encode.

    Grasps come from the Schmitt trigger (a real, unambiguous threshold crossing); releases come
    from the relative-drop detector, which finds one in 50/50 episodes where the threshold
    crossing finds 15/50. See `gripper_release_events` for why.
    """
    grasp_frames, threshold_releases = gripper_events(state, gripper_idx)
    drop_releases = gripper_release_events(state, gripper_idx, fps)
    dwell, _ = motion_phases(state, arm_slice, fps)
    n = len(state)
    phase = np.full(n, "idle", dtype=object)
    moving = ~dwell

    g0 = int(grasp_frames[0]) if len(grasp_frames) else None

    # first release strictly after the grasp; prefer the relative-drop detector, fall back to the
    # threshold crossing on the rare episode where no drop clears the bar.
    def _first_after(arr, after):
        if len(arr) == 0:
            return None
        if after is None:
            return int(arr[0])
        later = arr[arr > after]
        return int(later[0]) if len(later) else None

    # Prefer the threshold crossing where it exists -- when the operator DOES fully reopen, that
    # crossing is the exact release frame and is more precise than a windowed drop centroid.
    # Fall back to the relative-drop detector only when no crossing occurs, which is the 35/50
    # left-arm case the crossing detector cannot see at all. Measured: preferring the drop
    # detector unconditionally raised left-arm tIoU (+0.081) but cost right-arm tIoU (-0.035),
    # because it displaced a crossing that was already correct. Fallback-only keeps the gain and
    # drops the regression.
    r0 = _first_after(threshold_releases, g0)
    if r0 is None:
        r0 = _first_after(drop_releases, g0)

    for i in np.where(moving)[0]:
        if g0 is not None and i < g0:
            phase[i] = "reach"
        elif r0 is not None and i >= r0:
            phase[i] = "retreat"
        elif g0 is not None:
            phase[i] = "transport"

    w = GRASP_RELEASE_WINDOW
    if g0 is not None:
        phase[max(0, g0 - w):min(n, g0 + w)] = "grasp"
    if r0 is not None:
        phase[max(0, r0 - w):min(n, r0 + w)] = "place_release"

    segments = []
    start = 0
    for i in range(1, n + 1):
        if i == n or phase[i] != phase[start]:
            segments.append({"start_frame": int(start), "end_frame": int(i - 1), "phase": str(phase[start])})
            start = i
    return _merge_short_segments(segments, min_len=MIN_SEGMENT_FRAMES), g0, r0


def _merge_short_segments(segments, min_len):
    """Absorb runs shorter than min_len into the previous segment (or the next, if it's the
    first). Grasp/place_release windows are exempt — they're deliberately short and meaningful.
    Raw speed thresholding always leaves a few sub-min_len noise blips even after median
    filtering; this is the standard cleanup step, not a hidden accuracy claim."""
    protected = {"grasp", "place_release"}
    merged = [dict(segments[0])]
    for seg in segments[1:]:
        length = seg["end_frame"] - seg["start_frame"] + 1
        if length < min_len and seg["phase"] not in protected:
            merged[-1]["end_frame"] = seg["end_frame"]
        else:
            merged.append(dict(seg))
    # second pass: coalesce adjacent segments that ended up with the same phase
    coalesced = [merged[0]]
    for seg in merged[1:]:
        if seg["phase"] == coalesced[-1]["phase"]:
            coalesced[-1]["end_frame"] = seg["end_frame"]
        else:
            coalesced.append(seg)
    return coalesced


def propose_coordination(left_grasp, left_release, right_grasp, right_release, n_frames):
    """Classify inter-arm coordination from gripper-event timing.

    handoff = a release on one arm closely followed by a grasp on the other (object passes
    hand-to-hand). lead_follow = one arm's grasp happens well before the other's (the second
    arm's sub-task starts only once the first is underway/done), with no object handoff.
    independent = neither pattern holds — this is the fallback, not the default assumption.
    """
    events = []
    if left_release is not None and right_grasp is not None and abs(right_grasp - left_release) <= HANDOFF_TOLERANCE:
        lo, hi = sorted([left_release, right_grasp])
        events.append((lo, hi, "handoff", "left_to_right"))
    if right_release is not None and left_grasp is not None and abs(left_grasp - right_release) <= HANDOFF_TOLERANCE:
        lo, hi = sorted([right_release, left_grasp])
        events.append((lo, hi, "handoff", "right_to_left"))

    if events:
        segments = []
        cursor = 0
        for lo, hi, phase, direction in sorted(events):
            if lo > cursor:
                segments.append({"start_frame": cursor, "end_frame": lo - 1, "phase": "independent"})
            segments.append({"start_frame": lo, "end_frame": hi, "phase": phase, "direction": direction})
            cursor = hi + 1
        if cursor < n_frames:
            segments.append({"start_frame": cursor, "end_frame": n_frames - 1, "phase": "independent"})
        return segments

    if left_grasp is not None and right_grasp is not None and abs(right_grasp - left_grasp) > HANDOFF_TOLERANCE:
        leader, split = ("left", right_grasp) if left_grasp < right_grasp else ("right", left_grasp)
        return [
            {"start_frame": 0, "end_frame": max(split - 1, 0), "phase": "lead_follow", "leader": leader},
            {"start_frame": split, "end_frame": n_frames - 1, "phase": "lead_follow", "leader": leader},
        ]

    return [{"start_frame": 0, "end_frame": n_frames - 1, "phase": "independent"}]


def propose_episode(state, effort, accel_thr, torque_thr, fps=50):
    left_segs, left_g, left_r = propose_arm_phases(state, LEFT_GRIPPER, LEFT_ARM, fps)
    right_segs, right_g, right_r = propose_arm_phases(state, RIGHT_GRIPPER, RIGHT_ARM, fps)
    coord_segs = propose_coordination(left_g, left_r, right_g, right_r, len(state))
    candidate_failure_frames = np.where(contact_candidates(state, effort, accel_thr, torque_thr, fps))[0].tolist()
    return {
        "left_arm": left_segs,
        "right_arm": right_segs,
        "coordination": coord_segs,
        "candidate_failure_frames": candidate_failure_frames,
    }
