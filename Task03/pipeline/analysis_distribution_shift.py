"""Step 10, the single most important plot in the task: does filtering change what the policy
would learn? Every filter reports retention AND distribution shift, because a filter that
changes the action distribution has changed the training target, whether or not it deleted any
episodes outright.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.run import run_pipeline

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figs"

JOINT_NAMES = [
    f"{side}_{j}"
    for side in ("left", "right")
    for j in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper")
]

if __name__ == "__main__":
    configs = {name: yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
               for name in ["audit_only", "conservative", "aggressive"]}

    actions = {}
    speeds = {}
    for name, cfg in configs.items():
        curated, report = run_pipeline(cfg)
        actions[name] = np.concatenate([ep["action"] for ep in curated.values()], axis=0)
        speeds[name] = {
            ei: np.linalg.norm(np.gradient(ep["state"], 1 / report["fps"], axis=0), axis=1)
            for ei, ep in curated.items()
        }
        print(f"{name}: {len(curated)} episodes, {sum(len(e['action']) for e in curated.values())} frames")

    baseline = actions["audit_only"]
    ks_results = {}
    for name in ["conservative", "aggressive"]:
        per_dim = {}
        for j in range(14):
            stat, pval = ks_2samp(baseline[:, j], actions[name][:, j])
            per_dim[JOINT_NAMES[j]] = {"ks_statistic": float(stat), "p_value": float(pval)}
        ks_results[name] = per_dim

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # money plot: action histogram before/after, for the two joints most likely to shift
    # (grippers -- most affected by trimming near grasp/release) and one arm joint
    dims_to_plot = [6, 13, 1]  # left_gripper, right_gripper, left_shoulder
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, j in zip(axes, dims_to_plot):
        ax.hist(baseline[:, j], bins=60, alpha=0.5, density=True, label="audit_only (no transforms)", color="#4C72B0")
        ax.hist(actions["conservative"][:, j], bins=60, alpha=0.5, density=True, label="conservative", color="#55A868")
        ax.hist(actions["aggressive"][:, j], bins=60, alpha=0.5, density=True, label="aggressive", color="#C44E52")
        ks_c = ks_results["conservative"][JOINT_NAMES[j]]["ks_statistic"]
        ks_a = ks_results["aggressive"][JOINT_NAMES[j]]["ks_statistic"]
        ax.set_title(f"{JOINT_NAMES[j]}\nKS(conservative)={ks_c:.3f} KS(aggressive)={ks_a:.3f}", fontsize=9)
    axes[0].legend(fontsize=7)
    fig.suptitle("Action distribution before vs. after curation (the proof filtering didn't silently change the training target)")
    fig.tight_layout()
    fig.savefig(FIGS / "action_histogram_before_after.png", dpi=150)
    plt.close(fig)

    # retention waterfall
    fig, ax = plt.subplots(figsize=(7, 4))
    names = ["audit_only\n(100%)", "conservative", "aggressive"]
    frames = [len(baseline), len(actions["conservative"]), len(actions["aggressive"])]
    colors = ["#4C72B0", "#55A868", "#C44E52"]
    ax.bar(names, frames, color=colors)
    for i, f in enumerate(frames):
        ax.text(i, f + 500, f"{f}\n({f/len(baseline)*100:.1f}%)", ha="center", fontsize=9)
    ax.set_ylabel("frames retained")
    ax.set_title("Retention by recipe")
    fig.tight_layout()
    fig.savefig(FIGS / "retention_waterfall.png", dpi=150)
    plt.close(fig)

    mean_ks_conservative = float(np.mean([v["ks_statistic"] for v in ks_results["conservative"].values()]))
    mean_ks_aggressive = float(np.mean([v["ks_statistic"] for v in ks_results["aggressive"].values()]))

    out = {
        "frames": {name: int(len(a)) for name, a in actions.items()},
        "ks_statistics_per_dim": ks_results,
        "mean_ks_statistic": {"conservative": mean_ks_conservative, "aggressive": mean_ks_aggressive},
        "interpretation": (
            "conservative's shift is NOT negligible and should not be reported as such: trimming "
            "post-completion content removes ~20% of frames, and that content is real robot "
            "motion (the reset-to-home sweep) with real action values, so removing it genuinely "
            "removes a mode from the action distribution. That is the INTENDED effect -- a policy "
            "should not learn 'after releasing, execute a large sweep back to home' as part of "
            "the task -- but it is a deliberate, reported distribution change, not a free lunch. "
            "aggressive shifts further still: on top of the same trim it drops the "
            "blurriest-quartile episodes, and blur correlates with joint speed at r=-0.367 "
            "(Task 1), so it additionally biases against fast-motion episodes. The gap between "
            "the two is the cost attributable to blur-filtering specifically."
        ),
    }
    (REPORTS / "distribution_shift.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "ks_statistics_per_dim"}, indent=2))
    print(f"wrote {REPORTS / 'distribution_shift.json'}")
    print(f"wrote {FIGS / 'action_histogram_before_after.png'}")
    print(f"wrote {FIGS / 'retention_waterfall.png'}")
