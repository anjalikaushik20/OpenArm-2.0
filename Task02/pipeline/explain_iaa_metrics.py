"""Worked-example figure for the three IAA metrics (tIoU, F1@k, MoF).

Teaching figure, not a measurement: it runs a small hand-built disagreement between two annotators
through the SAME functions `run_iaa.py` uses, so every number printed on the panels is computed by
`iaa.py` rather than written by hand. If a metric's implementation changes, this figure changes with
it -- which is the point of generating it from the real code instead of drawing it.

The toy case is built so each panel isolates what its metric can see and the other two cannot:
  * tIoU   -- boundary accuracy on a matched pair
  * F1@k   -- over-segmentation, which tIoU is blind to
  * MoF    -- the ±tolerance band, and why frames near a boundary are forgiven
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from pipeline.iaa import f1_at_iou, mean_tiou, mof_tolerant, temporal_iou

FIGS = Path(__file__).resolve().parent.parent / "reports" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

PHASE_COLOR = {
    "reach":         "#4C72B0",
    "grasp":         "#DD8452",
    "transport":     "#55A868",
    "place_release": "#C44E52",
    "retreat":       "#8172B3",
}
N_FRAMES = 700
TOL = 5

# Annotator A = reference. Annotator B disagrees in three deliberate ways:
#   - boundaries shifted by a few frames (everywhere)
#   - `transport` split into two segments   -> over-segmentation, only F1 sees it
#   - `place_release` boundary badly placed -> low tIoU on that segment
A = [
    {"start_frame": 0,   "end_frame": 120, "phase": "reach"},
    {"start_frame": 121, "end_frame": 180, "phase": "grasp"},
    {"start_frame": 181, "end_frame": 500, "phase": "transport"},
    {"start_frame": 501, "end_frame": 560, "phase": "place_release"},
    {"start_frame": 561, "end_frame": 699, "phase": "retreat"},
]
B = [
    {"start_frame": 0,   "end_frame": 110, "phase": "reach"},
    {"start_frame": 111, "end_frame": 176, "phase": "grasp"},
    {"start_frame": 177, "end_frame": 300, "phase": "transport"},      # split 1 of 2
    {"start_frame": 311, "end_frame": 498, "phase": "transport"},      # split 2 of 2
    {"start_frame": 499, "end_frame": 522, "phase": "place_release"},  # much too short
    {"start_frame": 555, "end_frame": 699, "phase": "retreat"},
]


def draw_track(ax, segs, y, h=0.62, label=None, edge="none", alpha=1.0):
    for s in segs:
        ax.add_patch(mpatches.Rectangle(
            (s["start_frame"], y), s["end_frame"] - s["start_frame"] + 1, h,
            facecolor=PHASE_COLOR[s["phase"]], edgecolor=edge, lw=1.4, alpha=alpha))
    if label:
        ax.text(-14, y + h / 2, label, ha="right", va="center", fontsize=9, fontweight="bold")


fig = plt.figure(figsize=(13.2, 12.6))
gs = fig.add_gridspec(4, 1, height_ratios=[1.2, 1.5, 1.4, 1.4], hspace=0.85)

# ----------------------------------------------------------------------------- panel 0: the setup
ax = fig.add_subplot(gs[0])
draw_track(ax, A, 1.15, label="Annotator A\n(reference)")
draw_track(ax, B, 0.20, label="Annotator B")
ax.set_xlim(-120, N_FRAMES); ax.set_ylim(0, 2.9)
ax.set_yticks([]); ax.set_xlabel("frame")
ax.set_title("The disagreement all three metrics are scored on\n"
             "same episode, same arm track — B shifts every boundary, splits `transport` in two, "
             "and cuts `place_release` short", fontsize=11, fontweight="bold", pad=14)
ax.legend(handles=[mpatches.Patch(color=c, label=p) for p, c in PHASE_COLOR.items()],
          loc="upper center", ncol=5, frameon=False, fontsize=9)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)

# ------------------------------------------------------------------- panel 1: temporal IoU
ax = fig.add_subplot(gs[1])
pairs = [
    ("`reach`: 10-frame boundary shift\non a 121-frame segment", A[0], B[0]),
    ("`place_release`: B cut it short,\nso most of the union is unmatched", A[3], B[4]),
]
for i, (name, ga, pb) in enumerate(pairs):
    y = 1.35 - i * 0.95
    lo, hi = max(ga["start_frame"], pb["start_frame"]), min(ga["end_frame"], pb["end_frame"])
    inter = max(0, hi - lo + 1)
    uni_lo, uni_hi = min(ga["start_frame"], pb["start_frame"]), max(ga["end_frame"], pb["end_frame"])
    iou = temporal_iou(ga, pb)

    ax.add_patch(mpatches.Rectangle((uni_lo, y - 0.10), uni_hi - uni_lo + 1, 0.72,
                                    facecolor="none", edgecolor="0.35", lw=1.3, ls=(0, (5, 3))))
    ax.add_patch(mpatches.Rectangle((ga["start_frame"], y + 0.34), ga["end_frame"] - ga["start_frame"] + 1,
                                    0.24, facecolor=PHASE_COLOR[ga["phase"]], alpha=0.95))
    ax.add_patch(mpatches.Rectangle((pb["start_frame"], y + 0.04), pb["end_frame"] - pb["start_frame"] + 1,
                                    0.24, facecolor=PHASE_COLOR[pb["phase"]], alpha=0.55))
    if inter > 0:
        ax.add_patch(mpatches.Rectangle((lo, y + 0.04), inter, 0.54,
                                        facecolor="none", hatch="////", edgecolor="0.15", lw=0.0))
    ax.text(uni_hi + 22, y + 0.30,
            f"{name}\nintersection {inter} ÷ union {uni_hi-uni_lo+1} frames  →  "
            + r"$\bf{tIoU=%.3f}$" % iou, va="center", fontsize=9.5)

ax.set_xlim(-40, 640); ax.set_ylim(0.15, 2.35)
ax.set_yticks([]); ax.set_xlabel("frame")
ax.set_title("1 — Temporal IoU: computed over a PAIR of same-phase segments, in frames\n"
             "hatched = intersection, dashed box = union.  The reported figure averages, over every "
             "A-segment, its best-IoU same-phase match in B", fontsize=11, fontweight="bold", pad=12)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)

# ------------------------------------------------------------------- panel 2: F1 @ IoU threshold
ax = fig.add_subplot(gs[2])
res = f1_at_iou(B, A, iou_thr=0.25)
matched, used = {}, set()
for bi, p in enumerate(B):
    best, bj = 0.0, None
    for j, g in enumerate(A):
        if j in used or g["phase"] != p["phase"]:
            continue
        v = temporal_iou(p, g)
        if v > best:
            best, bj = v, j
    if best >= 0.25:
        matched[bi] = (bj, best); used.add(bj)

draw_track(ax, A, 1.25, label="A (reference)")
for bi, s in enumerate(B):
    ok = bi in matched
    ax.add_patch(mpatches.Rectangle(
        (s["start_frame"], 0.30), s["end_frame"] - s["start_frame"] + 1, 0.62,
        facecolor=PHASE_COLOR[s["phase"]], alpha=1.0 if ok else 0.32,
        edgecolor="#1a7f37" if ok else "#c1121f", lw=2.2,
        hatch=None if ok else "xx"))
    ax.text((s["start_frame"] + s["end_frame"]) / 2, 0.16,
            "TP" if ok else "FP", ha="center", fontsize=9, fontweight="bold",
            color="#1a7f37" if ok else "#c1121f")
ax.text(-14, 0.61, "Annotator B", ha="right", va="center", fontsize=9, fontweight="bold")

ax.set_xlim(-120, N_FRAMES); ax.set_ylim(0.0, 2.15)
ax.set_yticks([]); ax.set_xlabel("frame")
ax.set_title(
    "2 — F1@0.25: computed over MATCHED PAIRS, one-to-one, greedy\n"
    f"B's two `transport` pieces compete for one A segment → only one can be a TP, the other is a "
    f"false positive.  "
    r"$\bf{precision\ %.3f\ (%d/%d)\ \cdot\ recall\ %.3f\ (%d/%d)\ \cdot\ F1\ %.3f}$"
    % (res["precision"], res["tp"], res["n_pred"], res["recall"], res["tp"], res["n_gt"], res["f1"]),
    fontsize=11, fontweight="bold", pad=12)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)

# ------------------------------------------------------------------- panel 3: MoF with tolerance
ax = fig.add_subplot(gs[3])
def rasterise(segs):
    arr = np.full(N_FRAMES, "", dtype=object)
    for s in segs:
        arr[s["start_frame"]:s["end_frame"] + 1] = s["phase"]
    return arr

aa, bb = rasterise(A), rasterise(B)
lo_z, hi_z = 168, 196                      # zoom on the grasp -> transport boundary
for i in range(lo_z, hi_z):
    ax.add_patch(mpatches.Rectangle((i, 1.55), 1, 0.42, facecolor=PHASE_COLOR.get(aa[i], "w"),
                                    edgecolor="w", lw=0.6))
    ax.add_patch(mpatches.Rectangle((i, 1.05), 1, 0.42, facecolor=PHASE_COLOR.get(bb[i], "w"),
                                    edgecolor="w", lw=0.6))
    strict = aa[i] == bb[i]
    tol_ok = bb[i] in aa[max(0, i - TOL):min(N_FRAMES, i + TOL + 1)]
    ax.add_patch(mpatches.Rectangle((i, 0.55), 1, 0.32,
                                    facecolor="#1a7f37" if strict else ("#f4a261" if tol_ok else "#c1121f"),
                                    edgecolor="w", lw=0.6))
ax.text(lo_z - 0.8, 1.76, "A", ha="right", va="center", fontsize=9, fontweight="bold")
ax.text(lo_z - 0.8, 1.26, "B", ha="right", va="center", fontsize=9, fontweight="bold")
ax.text(lo_z - 0.8, 0.71, "verdict", ha="right", va="center", fontsize=9, fontweight="bold")

b_edge = 177
ax.annotate("", xy=(b_edge, 1.02), xytext=(b_edge, 0.90),
            arrowprops=dict(arrowstyle="-|>", color="0.2", lw=1.4))
ax.plot([b_edge - TOL, b_edge + TOL], [0.44, 0.44], color="0.2", lw=2.0,
        solid_capstyle="butt", marker="|", ms=9)
ax.text(b_edge, 0.32, f"±{TOL}-frame tolerance window", ha="center", fontsize=9)

mof = mof_tolerant(B, A, N_FRAMES, tolerance=TOL)
strict_acc = float((aa == bb).mean())
ax.set_xlim(lo_z - 4.2, hi_z + 0.5); ax.set_ylim(0.18, 2.32)
ax.set_yticks([]); ax.set_xlabel("frame  (zoom on the grasp → transport boundary)")
ax.set_title(
    "3 — MoF: computed over EVERY FRAME of the episode, with a ±5-frame tolerance\n"
    "orange = counted correct only because of the tolerance (B's boundary is 4 frames early).  "
    r"$\bf{strict\ frame\ accuracy\ %.3f\ \to\ MoF_{\pm5}\ %.3f}$" % (strict_acc, mof),
    fontsize=11, fontweight="bold", pad=12)
ax.legend(handles=[mpatches.Patch(color="#1a7f37", label="exact frame match"),
                   mpatches.Patch(color="#f4a261", label="within ±5 frames — forgiven"),
                   mpatches.Patch(color="#c1121f", label="wrong")],
          loc="upper right", ncol=3, frameon=False, fontsize=9)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)

out = FIGS / "iaa_metrics_explained.png"
fig.savefig(out, dpi=145, bbox_inches="tight", facecolor="white")
print(f"[done] {out}")
print(f"  tIoU (mean over A segments) : {mean_tiou(B, A):.3f}")
print(f"  F1@0.25                     : P {res['precision']:.3f}  R {res['recall']:.3f}  F1 {res['f1']:.3f}"
      f"  (tp {res['tp']}, n_pred {res['n_pred']}, n_gt {res['n_gt']})")
print(f"  strict frame accuracy       : {strict_acc:.3f}")
print(f"  MoF +/-{TOL}                     : {mof:.3f}")
