"""Load stage: builds the per-episode dict every filter operates on, pulling video-quality
scores from Task 1's precomputed parquet and torque candidates from Task 1 issue #3 / Task 2's
detector, rather than redeciding anything. Video pixels are NOT decoded here -- only in the
write stage, and only for episodes actually being re-encoded.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from pipeline.compat import LeRobotDataset

TASK1_REPORTS = Path("/home/asurite.ad.asu.edu/akaush39/OpenArm/Task01/reports")

JOINT_NAMES = [
    f"{side}_{j}"
    for side in ("left", "right")
    for j in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper")
]


def global_spike_thresholds(state_all, effort_all, episode_index, fps=50, pct=99.9):
    """Same methodology as Task 1/2: gradients per-episode (no boundary leakage), percentile
    global (a per-episode percentile would tautologically flag ~0.1% of every episode)."""
    DT = 1 / fps
    acc = np.zeros_like(state_all)
    deffort = np.zeros_like(effort_all)
    for e in np.unique(episode_index):
        m = episode_index == e
        vel = np.gradient(state_all[m], DT, axis=0)
        acc[m] = np.gradient(vel, DT, axis=0)
        deffort[m] = np.gradient(effort_all[m], DT, axis=0)
    return acc, deffort, np.percentile(np.abs(acc), pct, axis=0), np.percentile(np.abs(deffort), pct, axis=0)


def torque_candidates(state_all, effort_all, episode_index, fps=50):
    acc, deffort, accel_thr, torque_thr = global_spike_thresholds(state_all, effort_all, episode_index, fps)
    torque_spike = (np.abs(deffort) > torque_thr).any(axis=1)
    accel_spike = (np.abs(acc) > accel_thr).any(axis=1)
    return torque_spike & ~accel_spike


def load_dataset(repo_id="lerobot/aloha_static_coffee", cameras=("cam_left_wrist",)):
    # Scoped to cam_left_wrist: Task 1 only ran per-frame blur/flicker scoring on cam_left_wrist
    # (egocentric) and cam_high (third-person reference); cam_right_wrist was never scored.
    # Reusing precomputed scores rather than redeciding video for a camera Task 1 didn't cover.
    ds = LeRobotDataset(repo_id)
    fps = ds.fps
    cols_to_drop = [c for c in ds.hf_dataset.column_names if c.startswith("observation.images")]
    df = ds.hf_dataset.remove_columns(cols_to_drop).to_pandas()
    S = np.stack(df["observation.state"].to_numpy()).astype("float32")
    A = np.stack(df["action"].to_numpy()).astype("float32")
    E = np.stack(df["observation.effort"].to_numpy()).astype("float32")
    T = df["timestamp"].to_numpy().astype("float32")
    ep_idx = df["episode_index"].to_numpy()

    task_names = ds.meta.tasks if hasattr(ds.meta, "tasks") else None

    torque_flags = torque_candidates(S, E, ep_idx, fps)

    quality_full = {}
    quality_thresholds = {}
    for cam in cameras:
        fs = pd.read_parquet(TASK1_REPORTS / f"frame_scores_{cam}.parquet").sort_values(
            ["episode_index", "frame_index"]
        )
        quality_full[cam] = fs  # keep as DataFrame, sliced per-episode below
        blur_p10 = float(np.percentile(fs["lap_var"], 10))
        dluma = fs.groupby("episode_index")["luma"].apply(lambda s: s.diff().abs())
        flicker_p90 = float(np.nanpercentile(dluma.to_numpy(), 90))
        quality_thresholds[cam] = {"blur_p10": blur_p10, "flicker_p90": flicker_p90}

    episodes = {}
    for e in sorted(np.unique(ep_idx)):
        m = ep_idx == e
        n = int(m.sum())
        video_orig_idx = np.arange(n)
        q_full = {}
        for cam in cameras:
            g = quality_full[cam][quality_full[cam]["episode_index"] == e].sort_values("frame_index")
            q_full[cam] = {
                "lap_var": g["lap_var"].to_numpy(),
                "luma": g["luma"].to_numpy(),
                "clip_hi": g["clip_hi"].to_numpy(),
            }
        lang = None
        if task_names is not None:
            try:
                task_idx = int(df.loc[m, "task_index"].iloc[0]) if "task_index" in df.columns else 0
                lang = task_names[task_idx] if hasattr(task_names, "__getitem__") else None
            except Exception:
                lang = None

        episodes[int(e)] = {
            "episode_index": int(e),
            "state": S[m].copy(),
            "action": A[m].copy(),
            "effort": E[m].copy(),
            "timestamp": T[m].copy(),
            "video_orig_idx": video_orig_idx,
            "quality_full": q_full,
            "quality_thresholds": quality_thresholds,
            "torque_candidate_full": torque_flags[m].copy(),
            "language_instruction": lang or "pick up the coffee pod and attach the dripper basket",
        }
    return episodes, fps, quality_thresholds
