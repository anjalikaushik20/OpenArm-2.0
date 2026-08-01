"""Closes Task 1's [PENDING] item: episode length is constant (1100 frames) because recording
ran a fixed duration, not because the task took that long. Task 2 found the true completion
point is well before frame 1100 in every episode inspected, and the tail is retreat motion, not
idle dwell -- which is why Task 1's idle-padding speed threshold never caught it (only 7/50
episodes showed any padding at all). completion_frame is the fix: an actual labeled boundary,
not a threshold guess.

Two fallbacks are implemented for the 47/50 episodes with no hand label, and the difference
between them is itself a finding, not a footnote -- see gripper_release_knee's docstring.
"""
import numpy as np

from pipeline.registry import register

RIGHT_GRIPPER = 13


def speed_knee(state, fps=50, window=25, quantile=0.15):
    """The plan's originally specified fallback. Last frame at which motion is still above a
    low-activity floor. MEASURED AND REJECTED as the default: validated against the 3 hand-
    labeled episodes, this gives a mean absolute error of 227 frames, because every episode
    contains a large, fast "reset to home" motion burst around frame 900-1050 (peak speed
    1.8-2.1, well above any idle floor) that happens AFTER task completion. speed_knee finds
    the end of that burst, not the end of the task. Kept implemented (not deleted) so the
    comparison in reports/trim_validation.json is reproducible, not just asserted."""
    speed = np.linalg.norm(np.gradient(state, 1 / fps, axis=0), axis=1)
    smooth = np.convolve(speed, np.ones(window) / window, mode="same")
    floor = np.quantile(smooth, quantile)
    active = np.where(smooth > floor)[0]
    return int(active[-1]) if len(active) else len(state) - 1


def _gripper_events(g, hysteresis=0.15):
    g_norm = (g - g.min()) / (np.ptp(g) + 1e-9)
    closed = np.zeros(len(g_norm), dtype=bool)
    s = False
    for i, v in enumerate(g_norm):
        if not s and v > 0.5 + hysteresis:
            s = True
        elif s and v < 0.5 - hysteresis:
            s = False
        closed[i] = s
    d = np.diff(closed.astype(int))
    return np.where(d == 1)[0] + 1, np.where(d == -1)[0] + 1


def gripper_release_knee(state, gripper_idx=RIGHT_GRIPPER, hysteresis=0.15):
    """DEFAULT fallback, replacing speed_knee after measurement showed it failing badly (see
    above). Task 2 established this task's structure: the right arm's grasp-transport-release
    of the dripper basket IS task completion. This finds the first grasp->release cycle on the
    right gripper channel and returns the release frame -- validated at MAE = 1.0 frame against
    the 3 hand labels (reports/trim_validation.json), a ~227x improvement over speed_knee.

    Deliberately the FIRST release after the FIRST grasp, not the last release: 48/50 episodes
    show a second, spurious grasp/release blip during the post-completion reset-to-home motion
    (the fast arm movement jostles the gripper open/closed again), so "last release" would
    silently reintroduce most of speed_knee's error from the other direction.
    """
    grasp, release = _gripper_events(state[:, gripper_idx], hysteresis)
    if len(grasp) == 0 or len(release) == 0:
        return None  # no clean cycle found -- caller falls back to speed_knee
    after_first_grasp = release[release > grasp[0]]
    return int(after_first_grasp[0]) if len(after_first_grasp) else int(release[0])


@register("dwell_trim")
def dwell_trim(ep, source="completion_frame", fallback="gripper_release_knee", pad_frames=25,
               completion_frames=None):
    """Trim every state/video array to completion_frame + pad. completion_frames is an
    {episode_index: frame} dict of hand-verified labels (reports/completion_frames.json, n=3);
    episodes not in it fall back to gripper_release_knee, with speed_knee as a last-resort
    safety net if no clean gripper cycle exists on that episode."""
    completion_frames = completion_frames or {}
    n = len(ep["state"])
    ei = ep["episode_index"]

    # Fail loudly on an unrecognised fallback name. The first version of this function silently
    # treated any name that wasn't "gripper_release_knee" as "use speed_knee", which meant a
    # stale `fallback: speed_knee` left in the shipped configs routed all 47 unlabeled episodes
    # through the detector this task had MEASURED AND REJECTED (MAE 227 frames) while the
    # write-up claimed the adopted one (MAE 1.0) was in use. A silent degrade-to-worse path is
    # strictly worse than a crash.
    if fallback not in ("gripper_release_knee", "speed_knee"):
        raise ValueError(
            f"dwell_trim: unknown fallback {fallback!r}. "
            "Expected 'gripper_release_knee' (default, MAE 1.0 frame) or 'speed_knee' "
            "(measured at MAE 227 frames and rejected -- only select it deliberately)."
        )

    if ei in completion_frames:
        boundary = completion_frames[ei]
        boundary_source = "labeled"
    elif fallback == "speed_knee":
        boundary = speed_knee(ep["state"])
        boundary_source = "speed_knee_explicitly_requested"
    else:
        boundary = gripper_release_knee(ep["state"])
        boundary_source = "gripper_release_knee"
        if boundary is None:  # no clean grasp/release cycle on this episode
            boundary = speed_knee(ep["state"])
            boundary_source = "speed_knee_safety_net"

    cut = min(n, boundary + pad_frames)
    frames_trimmed = n - cut

    for key in ("state", "action", "effort", "timestamp", "video_orig_idx"):
        ep[key] = ep[key][:cut]

    return ep, {
        "boundary_frame": int(boundary),
        "boundary_source": boundary_source,
        "cut_at_frame": int(cut),
        "frames_trimmed": int(frames_trimmed),
    }
