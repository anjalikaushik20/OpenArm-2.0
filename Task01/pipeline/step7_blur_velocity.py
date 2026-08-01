"""Step 7 — the differentiator: blur <-> joint velocity.

No URDF/forward-kinematics is set up for this audit, so end-effector speed
is proxied by the norm of joint-space velocity (see Step 4's `speed` array,
persisted in reports/state_frame.parquet). This is stated explicitly as an
assumption in the README; it is directionally correct for the correlation
question (does the arm moving fast correlate with blur?) even though it is
not literally Cartesian EE speed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figs"

CAMERA = "cam_left_wrist"  # egocentric camera under study


if __name__ == "__main__":
    state = pd.read_parquet(REPORTS / "state_frame.parquet")
    frame_scores = pd.read_parquet(REPORTS / f"frame_scores_{CAMERA}.parquet")

    merged = frame_scores.merge(
        state[["episode_index", "frame_index", "speed"]],
        on=["episode_index", "frame_index"],
        how="inner",
    )
    print(f"merged {len(merged)} rows (frame_scores={len(frame_scores)}, state={len(state)})")

    r = float(np.corrcoef(merged["lap_var"], merged["speed"])[0, 1])
    print(f"Pearson r(lap_var, joint-speed proxy) = {r:.4f}")

    merged["speed_decile"] = pd.qcut(merged["speed"], 10, labels=False, duplicates="drop")
    decile_means = merged.groupby("speed_decile")["lap_var"].mean()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sample = merged.sample(min(20000, len(merged)), random_state=0)
    axes[0].scatter(sample["speed"], sample["lap_var"], s=2, alpha=0.15, color="#4C72B0")
    axes[0].set_xlabel("joint-space speed proxy (rad/s, ‖q̇‖)")
    axes[0].set_ylabel("lap_var (blur proxy)")
    axes[0].set_title(f"r = {r:.3f} (n={len(merged)})")

    axes[1].plot(decile_means.index, decile_means.values, marker="o", color="#C44E52")
    axes[1].set_xlabel("speed decile (0=slowest, 9=fastest)")
    axes[1].set_ylabel("mean lap_var")
    axes[1].set_title("Per-decile mean blur vs speed decile")

    fig.suptitle(f"{CAMERA}: blur vs joint velocity")
    fig.tight_layout()
    fig.savefig(FIGS / "blur_vs_velocity.png", dpi=150)
    plt.close(fig)

    out = {
        "camera": CAMERA,
        "note": "speed is joint-space ||qdot|| proxy for EE speed (no URDF/FK available)",
        "pearson_r_lapvar_speed": r,
        "n_frames_merged": int(len(merged)),
        "decile_means_lap_var": {int(k): float(v) for k, v in decile_means.items()},
    }
    (REPORTS / "blur_velocity_correlation.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {REPORTS / 'blur_velocity_correlation.json'}")
    print(f"wrote {FIGS / 'blur_vs_velocity.png'}")
