"""One figure per filtering criterion — what each of Task 3's two data-removing filters actually did.

The pipeline reports retention as a single percentage. That hides the two things a reviewer should
be able to check: whether the correction worked, and whether it fired consistently across episodes
rather than on a handful. These two figures show that per episode.

  filter_lag_correct.png   Task 1 finding #2 -- the -5 frame video<->state resample
  filter_dwell_trim.png    Task 1 finding #1 -- trim to completion_frame + 25

`--live` re-measures the post-correction residual lag by running load -> lag_correct -> best_lag,
which is exactly what `tests/test_alignment.py::test_lag_correction_zeroed_the_measured_lag`
asserts. Without it the panel is drawn from the cached value, so the figure stays reproducible on a
machine without the dataset.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "reports" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
TASK1 = ROOT.parent / "Task01" / "reports"

KEEP, CUT, LABELED = "#55A868", "#C44E52", "#4C72B0"


def fig_lag_correct(live=False):
    d = json.load(open(TASK1 / "alignment_lag.json"))
    g = d["robustness_three_speed_estimators"]["gradient"]
    per_ep = {int(k): v for k, v in g["per_episode"].items()}
    eps = sorted(per_ep)
    before = np.array([per_ep[e] for e in eps])

    after, after_src = None, "cached"
    if live:
        import sys
        sys.path.insert(0, str(ROOT))
        from pipeline.filters.lag_correct import lag_correct
        from pipeline.stages.load import load_dataset
        sys.path.insert(0, str(ROOT / "tests"))
        from test_alignment import _best_lag
        episodes, fps, _ = load_dataset()
        res = []
        for ep in episodes.values():
            ep = dict(ep)
            ep, _ = lag_correct(ep, shift_frames=-5)
            speed = np.linalg.norm(np.gradient(ep["state"], 1 / fps, axis=0), axis=1)
            lap = ep["quality_full"]["cam_left_wrist"]["lap_var"][ep["video_orig_idx"]]
            res.append(_best_lag(lap, speed))
        after, after_src = np.array(res), "measured live"

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), gridspec_kw={"wspace": 0.26})

    # --- before ---
    ax = axes[0]
    ax.stem(eps, before, basefmt=" ", linefmt="C3-", markerfmt="C3o")
    ax.axhline(0, color="0.3", ls=":", lw=1.4)
    ax.axhline(before.mean(), color="C3", ls="--", lw=1.4)
    tf = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(0.97, before.mean() + 0.35, f"mean {before.mean():.2f}", transform=tf,
            ha="right", va="bottom", fontsize=9, color="C3")
    ax.set_xlabel("episode"); ax.set_ylabel("measured video lag (frames)")
    ax.set_ylim(-1.5, 9.5)
    ax.set_title(f"Before  —  {(before == 0).sum()}/50 episodes aligned",
                 fontsize=11, fontweight="bold")

    # --- after ---
    ax = axes[1]
    if after is not None:
        ax.stem(eps, after, basefmt=" ", linefmt="C2-", markerfmt="C2o")
        ax.axhline(np.abs(after).mean(), color="C2", ls="--", lw=1.4)
        tf = blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(0.97, np.abs(after).mean() + 0.35, f"mean |residual| {np.abs(after).mean():.2f}",
                transform=tf, ha="right", va="bottom", fontsize=9, color="C2")
        ttl = f"After the −5 frame resample  —  {(np.abs(after) <= 2).sum()}/50 within ±2"
    else:
        ax.text(0.5, 0.5, "run with --live to measure", ha="center", va="center",
                transform=ax.transAxes, fontsize=10, color="0.4")
        ttl = "After the −5 frame resample"
    ax.axhspan(-2, 2, color="C2", alpha=0.12)
    ax.axhline(0, color="0.3", ls=":", lw=1.4)
    ax.set_xlabel("episode"); ax.set_ylabel("residual lag (frames)")
    ax.set_ylim(-1.5, 9.5)
    ax.set_title(ttl, fontsize=10.5, fontweight="bold")
    ax.text(1, 2.15, "±2 frame pass band", fontsize=8.5, color="#2a6a3a")

    fig.suptitle("Filter-1: Video–State Lag Correction", fontsize=14, fontweight="bold", y=1.02)
    out = FIGS / "filter_lag_correct.png"
    fig.savefig(out, dpi=145, bbox_inches="tight", facecolor="white")
    print(f"[done] {out}")
    if after is not None:
        print(f"  before: mean {before.mean():.2f}  |  after: mean |residual| {np.abs(after).mean():.2f}")


def fig_dwell_trim():
    rep = json.load(open(ROOT / "reports" / "curation_report_conservative.json"))
    tv = json.load(open(ROOT / "reports" / "trim_validation.json"))
    eps = sorted(rep["episodes"], key=int)
    rows = [rep["episodes"][e]["transforms"]["dwell_trim"] for e in eps]
    boundary = np.array([r["boundary_frame"] for r in rows])
    cut = np.array([r["cut_at_frame"] for r in rows])
    trimmed = np.array([r["frames_trimmed"] for r in rows])
    labeled = np.array([r["boundary_source"] == "labeled" for r in rows])
    L = cut + trimmed                                     # post-lag-correct episode length

    fig, ax = plt.subplots(figsize=(9.4, 6.6))
    for i, e in enumerate(eps):
        ax.barh(i, cut[i], color=KEEP, height=0.82)
        ax.barh(i, trimmed[i], left=cut[i], color=CUT, height=0.82, alpha=0.75)
        ax.plot(boundary[i], i, marker="|", ms=9, color="0.15", mew=1.6)
        if labeled[i]:
            ax.plot(-26, i, marker="o", ms=5.5, color=LABELED)
    ax.set_xlim(-45, L.max() + 10); ax.set_ylim(-1, len(eps))
    ax.set_xlabel("frame"); ax.set_ylabel("episode")
    ax.set_title(f"{trimmed.sum():,} frames removed ({trimmed.sum()/L.sum()*100:.1f}%)  ·  "
                 f"every episode trimmed, by {trimmed.min()}–{trimmed.max()} frames",
                 fontsize=11, fontweight="bold")
    ax.legend(handles=[mpatches.Patch(color=KEEP, label="kept"),
                       mpatches.Patch(color=CUT, alpha=0.75, label="trimmed (post-completion)"),
                       plt.Line2D([], [], color="0.15", marker="|", ls="", ms=9,
                                  label="completion boundary"),
                       plt.Line2D([], [], color=LABELED, marker="o", ls="", ms=5.5,
                                  label="hand-verified (3/50)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
              fontsize=8.5, frameon=False)

    fig.suptitle("Filter-2: Post Completion Task Trim", fontsize=14, fontweight="bold", y=0.97)
    out = FIGS / "filter_dwell_trim.png"
    fig.savefig(out, dpi=145, bbox_inches="tight", facecolor="white")
    print(f"[done] {out}")
    print(f"  trimmed {trimmed.sum():,} frames ({trimmed.sum()/L.sum()*100:.1f}%), "
          f"per-episode {trimmed.min()}–{trimmed.max()}, 0 episodes untouched: "
          f"{(trimmed == 0).sum() == 0}")
    print(f"  boundary: detector {boundary[~labeled].min()}–{boundary[~labeled].max()} "
          f"(median {int(np.median(boundary[~labeled]))}), labels {boundary[labeled].min()}–{boundary[labeled].max()}"
          f"  |  MAE {tv['speed_knee']['mae_frames']:.0f} -> {tv['gripper_release_knee']['mae_frames']:.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true",
                    help="re-measure post-correction residual lag (needs the dataset)")
    a = ap.parse_args()
    fig_lag_correct(live=a.live)
    fig_dwell_trim()
