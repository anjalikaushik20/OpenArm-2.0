"""Steps 2-5: tidy frame-level DataFrame, episode profiling, joint anomaly
detection, and timing integrity — all on the state/action (parquet) side only.
No video decode happens here.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import correlate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.compat import LeRobotDataset

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

REPO = "lerobot/aloha_static_coffee"

JOINT_NAMES = [
    f"{side}_{j}"
    for side in ("left", "right")
    for j in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper")
]
GRIPPER_COLS = [6, 13]  # left_gripper, right_gripper


def load_state_frame(ds):
    # Step 2 — flatten to a tidy frame-level DataFrame. Never iterate ds[i]
    # for the full dataset: that decodes video. Read parquet columns directly.
    cols_to_drop = [c for c in ds.hf_dataset.column_names if c.startswith("observation.images")]
    df = ds.hf_dataset.remove_columns(cols_to_drop).to_pandas()
    S = np.stack(df["observation.state"].to_numpy())
    A = np.stack(df["action"].to_numpy())
    E = np.stack(df["observation.effort"].to_numpy()) if "observation.effort" in df.columns else None
    return df, S, A, E


def step4b_effort_anomalies(df, S, E, vel, acc, fps):
    """observation.effort (torque, 14-D, same joint layout as state) was
    downloaded but never analyzed in the original pass. Two detectors, both
    calibrated on this dataset's own distribution (no torque-limit spec
    available, same caveat as the joint-limit proxy):

    1. Torque-rate spikes: abrupt d(effort)/dt, thresholded at p99.9 per
       joint (same methodology as the position-jerk detector). Corroborated
       against the existing acceleration-spike detector (Step 4): a torque
       spike that co-occurs with a commanded acceleration spike is explained
       by inertial loading from fast motion, not contact. A torque spike
       with NO corresponding acceleration spike has no motion-side
       explanation, which is the physical signature of unexpected contact
       (collision, unmodeled object resistance).
    2. Stalled/resisted motion: high |effort| (> p99 per joint) co-occurring
       with near-zero joint velocity (< median |velocity|) — torque being
       spent without producing motion, i.e. the arm is pushing against
       something (could be intentional holding during a grasp, or a stall).
    """
    DT = 1.0 / fps
    ep = df["episode_index"].to_numpy()
    n_frames = len(E)

    bad_nan = ~np.isfinite(E).all(axis=1)

    deffort = np.zeros_like(E)
    for e in np.unique(ep):
        mask = ep == e
        if mask.sum() < 2:
            continue
        deffort[mask] = np.gradient(E[mask], DT, axis=0)

    torque_rate_p999 = np.percentile(np.abs(deffort), 99.9, axis=0)
    torque_spike = np.abs(deffort) > torque_rate_p999

    accel_p999 = np.percentile(np.abs(acc), 99.9, axis=0)
    accel_spike = np.abs(acc) > accel_p999

    torque_spike_any = torque_spike.any(axis=1)
    accel_spike_any = accel_spike.any(axis=1)
    torque_explained_by_accel = torque_spike_any & accel_spike_any
    torque_unexplained = torque_spike_any & ~accel_spike_any

    effort_p99 = np.percentile(np.abs(E), 99, axis=0)
    vel_median = np.median(np.abs(vel), axis=0)
    stall = (np.abs(E) > effort_p99) & (np.abs(vel) < vel_median)
    stall_any = stall.any(axis=1)

    torque_spike_eps = sorted(int(e) for e in np.unique(ep[torque_spike_any]))
    torque_unexplained_eps = sorted(int(e) for e in np.unique(ep[torque_unexplained]))
    stall_eps = sorted(int(e) for e in np.unique(ep[stall_any]))

    per_episode = {}
    for e in np.unique(ep):
        mask = ep == e
        per_episode[int(e)] = {
            "torque_spike_frames": int(torque_spike_any[mask].sum()),
            "torque_spike_unexplained_frames": int(torque_unexplained[mask].sum()),
            "stall_frames": int(stall_any[mask].sum()),
        }

    return {
        "n_frames": int(n_frames),
        "nan_inf_frames": int(bad_nan.sum()),
        "torque_rate_p999_per_joint": {JOINT_NAMES[i]: float(torque_rate_p999[i]) for i in range(14)},
        "torque_spike_frames_total": int(torque_spike_any.sum()),
        "torque_spike_episodes_count": len(torque_spike_eps),
        "torque_spike_explained_by_accel_frac": float(torque_explained_by_accel.sum() / max(torque_spike_any.sum(), 1)),
        "torque_spike_unexplained_frames_total": int(torque_unexplained.sum()),
        "torque_spike_unexplained_episodes": torque_unexplained_eps,
        "torque_spike_unexplained_episodes_count": len(torque_unexplained_eps),
        "effort_p99_per_joint": {JOINT_NAMES[i]: float(effort_p99[i]) for i in range(14)},
        "stall_frames_total": int(stall_any.sum()),
        "stall_episodes_count": len(stall_eps),
        "per_episode": per_episode,
    }, torque_spike_any, accel_spike_any, torque_unexplained


def step3_episode_profiling(df, S, fps):
    lengths = df.groupby("episode_index").size()
    duration_s = lengths / fps

    stats = {
        "episode_count": int(df.episode_index.nunique()),
        "length": {
            "mean": float(lengths.mean()),
            "median": float(lengths.median()),
            "std": float(lengths.std()),
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "p5": float(lengths.quantile(0.05)),
            "p95": float(lengths.quantile(0.95)),
        },
        "duration_s": {
            "mean": float(duration_s.mean()),
            "min": float(duration_s.min()),
            "max": float(duration_s.max()),
        },
    }

    p5, p95 = stats["length"]["p5"], stats["length"]["p95"]
    short_eps = lengths[lengths < p5].index.tolist()
    long_eps = lengths[lengths > p95].index.tolist()
    stats["tail_episodes"] = {"short": short_eps, "long": long_eps}

    # per-joint range vs empirical bounds (no URDF available -> state assumption)
    joint_lo = S.min(0)
    joint_hi = S.max(0)
    stats["joint_range"] = {
        JOINT_NAMES[i]: {"min": float(joint_lo[i]), "max": float(joint_hi[i])} for i in range(14)
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(lengths, bins=20, color="#4C72B0", edgecolor="white")
    ax.axvline(p5, color="orange", linestyle="--", label=f"p5={p5:.0f}")
    ax.axvline(p95, color="red", linestyle="--", label=f"p95={p95:.0f}")
    ax.set_xlabel("episode length (frames)")
    ax.set_ylabel("count")
    ax.set_title(f"{REPO}: episode length distribution (n={len(lengths)})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "episode_length_hist.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(range(14), joint_hi - joint_lo, color="#55A868")
    ax.set_xticks(range(14))
    ax.set_xticklabels(JOINT_NAMES, rotation=60, ha="right")
    ax.set_ylabel("empirical range (rad, gripper in native units)")
    ax.set_title(f"{REPO}: per-joint empirical range (no URDF limits available — proxy)")
    fig.tight_layout()
    fig.savefig(FIGS / "joint_ranges.png", dpi=150)
    plt.close(fig)

    return stats, lengths


def step4_joint_anomalies(df, S, A, fps):
    DT = 1.0 / fps
    ep = df["episode_index"].to_numpy()
    n_frames = len(S)

    # 1. NaN / inf
    bad_nan = ~np.isfinite(S).all(axis=1)

    # 2. Joint-limit violation: no URDF handy -> empirical p0.1/p99.9 proxy per joint,
    #    stated explicitly as an assumption (per plan's fallback guidance).
    lo_proxy = np.percentile(S, 0.1, axis=0)
    hi_proxy = np.percentile(S, 99.9, axis=0)
    viol = (S < lo_proxy) | (S > hi_proxy)

    # 3. Velocity / acceleration / jerk, computed per-episode (gradient must not
    #    bleed across episode boundaries).
    vel = np.zeros_like(S)
    acc = np.zeros_like(S)
    jerk = np.zeros_like(S)
    for e in np.unique(ep):
        mask = ep == e
        seg = S[mask]
        if len(seg) < 2:
            continue
        v = np.gradient(seg, DT, axis=0)
        a = np.gradient(v, DT, axis=0)
        j = np.gradient(a, DT, axis=0)
        vel[mask], acc[mask], jerk[mask] = v, a, j

    acc_p999 = np.percentile(np.abs(acc), 99.9, axis=0)
    spike = np.abs(acc) > acc_p999

    # 4. Frozen / stuck joint: near-zero variance over a whole episode
    frozen_eps = {}
    for e in np.unique(ep):
        seg = S[ep == e]
        var = seg.var(0)
        frozen_joints = np.where(var < 1e-6)[0].tolist()
        if frozen_joints:
            frozen_eps[int(e)] = [JOINT_NAMES[i] for i in frozen_joints]

    # 5. Gripper chatter: threshold crossings per second, per episode
    chatter = {}
    for e in np.unique(ep):
        seg = S[ep == e][:, GRIPPER_COLS]
        if len(seg) < 2:
            continue
        crossings = np.abs(np.diff((seg > seg.mean(0)).astype(int), axis=0)).sum(0)
        duration = len(seg) * DT
        chatter[int(e)] = (crossings / duration).tolist()

    # Idle padding at episode boundaries (dataset-calibrated threshold)
    speed = np.linalg.norm(vel, axis=1)
    EPS = float(np.percentile(speed, 5))
    idle_padding = {}
    for e in np.unique(ep):
        mask = ep == e
        seg_speed = speed[mask]
        lead = 0
        for v in seg_speed:
            if v < EPS:
                lead += 1
            else:
                break
        trail = 0
        for v in seg_speed[::-1]:
            if v < EPS:
                trail += 1
            else:
                break
        idle_padding[int(e)] = {"lead_frames": lead, "trail_frames": trail, "ep_len": int(mask.sum())}

    # Action <-> state lag, one joint (waist=0) per episode, cross-correlation
    lags = {}
    for e in np.unique(ep):
        mask = ep == e
        a = A[mask, 0].astype(float)
        s = S[mask, 0].astype(float)
        if len(a) < 3:
            continue
        a0, s0 = a - a.mean(), s - s.mean()
        c = correlate(s0, a0, mode="full")
        lag = int(c.argmax() - (len(a0) - 1))
        lags[int(e)] = lag

    # Absolute vs delta action check: compare action[t] to state[t+1] (if action
    # were a delta, action - state[t] would look small & state[t]+action ~ state[t+1])
    abs_resid = []
    delta_resid = []
    for e in np.unique(ep):
        mask = ep == e
        a = A[mask]
        s = S[mask]
        if len(a) < 2:
            continue
        abs_resid.append(np.abs(a[:-1] - s[1:]).mean())
        delta_resid.append(np.abs((s[:-1] + a[:-1]) - s[1:]).mean())
    action_is_absolute = float(np.mean(abs_resid)) < float(np.mean(delta_resid))

    result = {
        "n_frames": int(n_frames),
        "nan_inf_frames": int(bad_nan.sum()),
        "joint_limit_proxy": {
            "method": "empirical p0.1/p99.9 per joint (no URDF available)",
            "violations_total": int(viol.sum()),
            "violations_per_joint": {JOINT_NAMES[i]: int(viol[:, i].sum()) for i in range(14)},
        },
        "accel_spike_threshold_p999_per_joint": {JOINT_NAMES[i]: float(acc_p999[i]) for i in range(14)},
        "accel_spike_frames_total": int(spike.any(axis=1).sum()),
        "frozen_joint_episodes": frozen_eps,
        "gripper_chatter_hz_per_episode": chatter,
        "idle_speed_threshold_p5": EPS,
        "idle_padding_per_episode": idle_padding,
        "action_state_lag_frames_per_episode": lags,
        "action_is_absolute_not_delta": bool(action_is_absolute),
        "abs_residual_mean": float(np.mean(abs_resid)),
        "delta_residual_mean": float(np.mean(delta_resid)),
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(speed, bins=60, color="#8172B2")
    axes[0].axvline(EPS, color="red", linestyle="--", label=f"p5={EPS:.4f}")
    axes[0].set_title("‖state velocity‖ distribution")
    axes[0].legend()
    axes[1].hist(np.abs(acc).flatten(), bins=60, color="#C44E52")
    axes[1].set_title("|acceleration| distribution (all joints)")
    fig.suptitle(f"{REPO}: velocity / acceleration")
    fig.tight_layout()
    fig.savefig(FIGS / "velocity_accel_dist.png", dpi=150)
    plt.close(fig)

    return result, vel, speed, acc


def step5_timing_integrity(df, fps):
    DT = 1.0 / fps
    per_ep = {}
    total_gaps = 0
    non_monotonic_eps = []
    for e, g in df.groupby("episode_index"):
        t = g["timestamp"].to_numpy()
        monotonic = bool((np.diff(t) > 0).all())
        if not monotonic:
            non_monotonic_eps.append(int(e))
        gaps = np.diff(t)
        n_gaps = int((gaps > 1.5 * DT).sum())
        total_gaps += n_gaps
        jitter = float(gaps.std()) if len(gaps) else 0.0
        max_gap = float(gaps.max()) if len(gaps) else 0.0
        expected_len = round((t[-1] - t[0]) * fps) + 1 if len(t) > 1 else len(t)
        per_ep[int(e)] = {
            "monotonic": monotonic,
            "n_gaps": n_gaps,
            "max_gap_s": max_gap,
            "jitter_s": jitter,
            "actual_len": int(len(g)),
            "expected_len_from_timestamps": int(expected_len),
            "len_mismatch": int(len(g)) != int(expected_len),
        }

    jitters = [v["jitter_s"] for v in per_ep.values()]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(list(per_ep.keys()), jitters, color="#4C72B0")
    ax.set_xlabel("episode_index")
    ax.set_ylabel("timestamp jitter (s, std of Δt)")
    ax.set_title(f"{REPO}: per-episode timestamp jitter")
    fig.tight_layout()
    fig.savefig(FIGS / "timestamp_jitter.png", dpi=150)
    plt.close(fig)

    return {
        "dt_expected_s": DT,
        "tolerance_s": 1.5 * DT,
        "non_monotonic_episodes": non_monotonic_eps,
        "total_gap_events": total_gaps,
        "len_mismatch_episodes": [e for e, v in per_ep.items() if v["len_mismatch"]],
        "per_episode": per_ep,
    }


if __name__ == "__main__":
    ds = LeRobotDataset(REPO)
    fps = ds.fps
    df, S, A, E = load_state_frame(ds)
    print(f"loaded {len(df)} frames, {df.episode_index.nunique()} episodes, fps={fps}")

    stats3, lengths = step3_episode_profiling(df, S, fps)
    print("Step 3 done")

    stats4, vel, speed, acc = step4_joint_anomalies(df, S, A, fps)
    print("Step 4 done")

    stats5 = step5_timing_integrity(df, fps)
    print("Step 5 done")

    if E is not None:
        stats4b, torque_spike_any, accel_spike_any, torque_unexplained = step4b_effort_anomalies(df, S, E, vel, acc, fps)
        print("Step 4b (effort) done")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 4))
        explained = int((torque_spike_any & accel_spike_any).sum())
        unexplained = int(torque_unexplained.sum())
        ax.bar(["explained by\naccel spike", "unexplained\n(candidate contact)"], [explained, unexplained],
               color=["#55A868", "#C44E52"])
        ax.set_ylabel("frames")
        ax.set_title("Torque-rate spikes: motion-explained vs. unexplained")
        fig.tight_layout()
        fig.savefig(FIGS / "torque_spike_vs_accel.png", dpi=150)
        plt.close(fig)
    else:
        stats4b = None
        print("Step 4b skipped: no observation.effort field")

    # persist tidy state frame for downstream steps (per-frame speed for Step 7 merge)
    state_frame_df = df[["episode_index", "frame_index", "timestamp"]].copy()
    state_frame_df["speed"] = speed
    state_frame_df.to_parquet(REPORTS / "state_frame.parquet")

    audit_summary = {
        "repo": REPO,
        "fps": fps,
        "step3_episode_profiling": stats3,
        "step4_joint_anomalies": stats4,
        "step4b_effort_anomalies": stats4b,
        "step5_timing_integrity": stats5,
    }
    (REPORTS / "audit_summary_state.json").write_text(json.dumps(audit_summary, indent=2, default=str))
    print(f"wrote {REPORTS / 'audit_summary_state.json'}")
    print(f"wrote {REPORTS / 'state_frame.parquet'}")
