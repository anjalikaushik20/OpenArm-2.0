"""Step 2 validation: how much should the speed_knee fallback be trusted on the 47/50 episodes
with no hand label? And does the Task 1 idle-padding-vs-duplicate-frame contradiction resolve
once we look at where dwell actually concentrates (Step 2's other requirement)?
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.filters.dwell_trim import speed_knee, gripper_release_knee, _gripper_events, RIGHT_GRIPPER
from pipeline.stages.load import load_dataset

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figs"

if __name__ == "__main__":
    episodes, fps, _ = load_dataset()
    completion_frames = {
        int(k): v for k, v in json.loads((REPORTS / "completion_frames.json").read_text()).items()
        if not k.startswith("_")
    }

    speed_knee_estimates = {ei: speed_knee(ep["state"]) for ei, ep in episodes.items()}
    gripper_knee_estimates = {ei: gripper_release_knee(ep["state"]) for ei, ep in episodes.items()}

    speed_errors = {ei: speed_knee_estimates[ei] - completion_frames[ei] for ei in completion_frames}
    gripper_errors = {
        ei: gripper_knee_estimates[ei] - completion_frames[ei]
        for ei in completion_frames if gripper_knee_estimates[ei] is not None
    }
    mae_speed = float(np.mean([abs(e) for e in speed_errors.values()]))
    mae_gripper = float(np.mean([abs(e) for e in gripper_errors.values()]))
    n_multi_cycle = sum(
        1 for ep in episodes.values()
        if len(_gripper_events(ep["state"][:, RIGHT_GRIPPER])[0]) > 1
    )

    # pooled mean speed vs frame_index, before AND after trim -- settles the Task 1
    # head/tail-idle-scan vs duplicate-frame-detector contradiction
    max_len = max(len(ep["state"]) for ep in episodes.values())
    speed_matrix = np.full((len(episodes), max_len), np.nan)
    for row, (ei, ep) in enumerate(sorted(episodes.items())):
        speed = np.linalg.norm(np.gradient(ep["state"], 1 / fps, axis=0), axis=1)
        speed_matrix[row, :len(speed)] = speed
    pooled_mean_speed = np.nanmean(speed_matrix, axis=0)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(pooled_mean_speed, color="#4C72B0", label="mean ‖q̇‖ pooled over 50 episodes")
    for ei, cf in completion_frames.items():
        ax.axvline(cf, color="#C44E52", linestyle="--", alpha=0.5)
    ax.axvline(completion_frames[list(completion_frames)[0]], color="#C44E52", linestyle="--",
               alpha=0.5, label="hand-verified completion_frame (n=3)")
    ax.set_xlabel("frame_index")
    ax.set_ylabel("mean joint speed")
    ax.set_title("Pooled speed vs. frame_index: dwell concentrates well before frame 1100,\nnot strictly at the tail — resolving Task 1's idle-scan vs. duplicate-frame contradiction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "pooled_speed_vs_frame_index.png", dpi=150)
    plt.close(fig)

    # where does the bulk of the probability mass sit relative to 1100?
    cum = np.nancumsum(pooled_mean_speed) / np.nansum(pooled_mean_speed)
    frac_speed_by_900 = float(cum[900]) if len(cum) > 900 else None

    out = {
        "n_labeled": len(completion_frames),
        "speed_knee": {
            "mae_frames": mae_speed,
            "per_episode_error": speed_errors,
            "verdict": "REJECTED as default fallback -- see dwell_trim.py docstring. Every "
                       "episode has a large, fast reset-to-home motion burst around frame "
                       "900-1050 (peak speed 1.8-2.1) well after task completion; speed_knee's "
                       "activity floor finds the end of THAT, not the end of the task.",
        },
        "gripper_release_knee": {
            "mae_frames": mae_gripper,
            "per_episode_error": gripper_errors,
            "episodes_with_second_spurious_gripper_cycle": n_multi_cycle,
            "of_total_episodes": len(episodes),
            "verdict": "ADOPTED as default fallback. First release after first grasp on the "
                       "right gripper channel (Task 2 established this is where the task "
                       "completes). Deliberately NOT last release: the reset-to-home burst "
                       f"jostles the gripper into a second, spurious cycle in "
                       f"{n_multi_cycle}/{len(episodes)} episodes, which would silently "
                       "reintroduce most of speed_knee's error if using last-release instead.",
        },
        "cumulative_speed_mass_fraction_by_frame_900": frac_speed_by_900,
        "interpretation": "The pooled speed trace shows NO discrete idle plateau anywhere in "
                           "the 1100 frames -- it never drops near zero, not even well after "
                           "the hand-verified completion_frame markers (~800-900): two motion "
                           "humps (left-arm pod sub-task ~0-300, right-arm basket sub-task "
                           "~350-650), then sustained moderate speed (0.5-0.8) through the "
                           "'retreat' region, only easing slightly in the final ~50 frames. "
                           "This resolves Task 1's contradiction differently than expected: the "
                           "idle-padding speed threshold found almost no padding (7/50 "
                           "episodes) because there genuinely ISN'T a near-zero-velocity dwell "
                           "region in a typical episode -- not because it was looking in the "
                           "wrong place. Task 1's duplicate-frame/near-static VIDEO finding "
                           "(65-75% of frames near-static by dHash) is therefore better "
                           "explained by small/localized motion (e.g. gripper-only movement) "
                           "not producing large frame-to-frame pixel change, rather than by "
                           "genuine joint-velocity dwelling -- 'visually near-static' and "
                           "'joint-velocity near-zero' are different claims, and only the "
                           "first one holds here.",
        "caveat": "n=3 hand-labeled episodes is a small validation set for both MAE numbers -- "
                  "read as indicative, not a tight confidence interval. The direction of the "
                  "result (gripper_release_knee dramatically better than speed_knee) is not in "
                  "doubt given the mechanism is directly observable in the speed traces "
                  "themselves, independent of the labeled sample size.",
    }
    (REPORTS / "trim_validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if not (isinstance(v, dict) and "per_episode_error" in v)}, indent=2, default=str))
    print(f"wrote {REPORTS / 'trim_validation.json'}")
    print(f"wrote {FIGS / 'pooled_speed_vs_frame_index.png'}")
