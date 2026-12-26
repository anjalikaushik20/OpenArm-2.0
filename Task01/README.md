# Task 1 — Dataset Exploration & Quality Audit

| | |
|---|---|
| **Scope** | Quality checks across 6 families of `lerobot/aloha_static_coffee` |
| **Result** | **5 findings** — 2 justify deleting data, 3 explicitly do not |
| **Key measurement** | video lags state by **5 frames (100 ms)** in 50/50 episodes |
| **Tests** | 8 passing (`tests/test_integrity.py`) |

**Dataset:** `lerobot/aloha_static_coffee` — 50 episodes, 55,000 frames, 50 fps, 14-D bimanual
state/action/effort, four cameras (`cam_high`, `cam_low`, `cam_left_wrist`, `cam_right_wrist`).

The 2-filter / 3-annotate split is this audit's main output, and Task 3 implements it one-for-one.

---

## Teleoperation

### Profile episode count, trajectory length, joint anomalies, and sensor drop-outs

**50 episodes, all exactly 1100 frames** (22.0 s), zero variance. Because length is constant, the
planned p5/p95 tail-outlier filter has nothing to act on and was dropped.

| Check | Result |
|---|---|
| NaN / Inf in `observation.state` | 0 frames |
| Frozen / stuck joints | 0 episodes |
| Gripper chatter | 0 / 50 episodes |
| Idle padding at head/tail | 7 / 50 episodes, ≤6 frames — negligible |
| Action↔state lag | 0–5 frames (mean 1.74) — healthy controller latency |
| Action encoding | **absolute** joint targets, not deltas (residual 0.016 vs 0.388) |
| Sensor drop-outs | none — 0 non-monotonic timestamps, 0 gaps, 0 duration mismatches |
| Velocity / accel spikes | 623 frames at p99.9 — **discarded, see below** |
| Joint-limit violations | 1120 frames (~2%) — **discarded, see below** |

<p align="center">
  <img src="reports/figs/joint_ranges.png" width="88%">
</p>

*Per-joint empirical range. `left_wrist_rotate` spans 2.7 rad against `left_waist`'s 0.51 — a 5.2×
spread. This is why a pooled per-joint error metric is misleading in Task 5.*

<p align="center">
  <img src="reports/figs/velocity_accel_dist.png" width="100%">
</p>

*Both distributions are smooth and single-tailed, with no separated outlier population. A p99.9
threshold here cuts into the body of the distribution rather than isolating defects.*

---

### What would you filter before training? Identify at least 3 quality issues

5 defects survived scrutiny: 2 are fixed by removing data, 3 by annotation.

> **The filter-vs-annotate rule.** Remove data only when the fix is *unambiguous and bias-free* —
> a defensible boundary or a measured offset, applied without changing which behaviours survive.
> Otherwise keep every frame and attach a column, and defer the decision to the training loss or a
> human. Filtering is irreversible; annotating is not.

| # | Issue | Modality | Detector | Affected | Disposition |
|---|---|---|---|---|---|
| 1 | Post-completion motion | state | gripper release event (built in Task 3) | 50 eps, ~20% of frames | **FILTER — trim** |
| 2 | Video↔state offset | cross-modal | blur↔speed cross-correlation | 50 eps, **+5 frames** | **FILTER — resample** |
| 3 | Motion blur | wrist video | `lap_var < p10` (wrist 19.8 vs 147.3) | ~10% of frames | **ANNOTATE — mask** |
| 4 | Auto-exposure flicker | wrist video | luma std (wrist 0.85 vs 0.23) | all 50 eps | **ANNOTATE — mask** |
| 5 | Torque transients | effort | `\|Δeffort\| > p99.9`, gated on accel spikes | 598 frames | **ANNOTATE — review flag** |

#### #1 — Post-completion motion → FILTER

There is no success flag, completion timestamp, or phase annotation anywhere in the schema;
`next.done` marks episode *end*, not task *success*. Recording length is decoupled from task length,
so a successful early finish and a failure that ran out the clock are indistinguishable.

An idle-padding detector (`‖q̇‖ < p5` at head/tail) fires on 7/50 episodes, ≤6 frames — the
post-completion interval is not idle but an active reset-to-home sweep at 1.8–2.1 rad/s, which a
velocity floor cannot see. Task 3 detects the boundary from the gripper-release event instead and
trims **10,913 frames (~20%)**.

Filterable: the boundary is a physical event, not a percentile. Cost: action-distribution shift of
KS = 0.083, the removed reset sweep being real motion.

#### #2 — Video lags state by 5 frames (100 ms) → FILTER

A clean integer lag is also what a causal smoother produces, so speed was recomputed three ways —
including zero-phase `filtfilt`, which cannot inject lag by construction:

| Speed estimator | Pooled lag | Mean ± std | Episodes at lag 0 |
|---|---|---|---|
| `np.gradient` | **+5** | 4.76 ± 1.07 | **0 / 50** |
| Raw forward difference | +4 | 4.16 ± 1.14 | 0 / 50 |
| `filtfilt` zero-phase | +5 | 5.64 ± 1.65 | 0 / 50 |

All three land in the same 4–6 frame band: real capture latency, not a smoothing artifact.
`best_lag()` is self-tested against an identical signal (recovers 0) and synthetic ±3-frame shifts.

<p align="center">
  <img src="reports/figs/video_state_lag.png" width="72%">
</p>

*If the streams shared a timebase the extremum would sit at lag 0 (dotted). It sits at +5 (dashed).*

*Safe to filter* because a measured signed constant is arithmetic to correct. It must run **before**
#1's trim, or the streams get cut at different physical moments. Costs 250 frames (0.45%).

#### #3 — Motion blur (wrist) → ANNOTATE

Wrist `lap_var` p10 is 19.8 against third-person 147.3 (~7.5× lower), corroborated by an independent
gradient metric (Tenengrad, r = 0.84, <0.02% disagreement).

<p align="center">
  <img src="reports/figs/blur_distribution_wrist_vs_high.png" width="72%">
</p>

*Near-disjoint distributions — a property of where the camera is mounted, not a defect in some frames.*

**Must not be filtered:** blur correlates with joint speed at **r = −0.367** across all 55,000
frames, with mean blur falling monotonically across every speed decile. Deleting blurry frames
therefore preferentially deletes fast reach and insertion — a blur filter is a **velocity filter in
disguise**.

#### #4 — Auto-exposure flicker (wrist) → ANNOTATE

Frame-to-frame luma std 0.85 vs 0.23 (3.6×). Motion confound checked: joint speed explains only
r² ≈ 0.07 of luma variance, and 76% of high-flicker frames are not high-speed — so this is genuine
AE hunting, not scene change from camera motion.

**Must not be filtered:** deleting individual video frames breaks the parquet↔mp4 index
correspondence and desynchronises that camera from the other three.

#### #5 — Unexplained torque transients → ANNOTATE

Detector: `|Δeffort| > p99.9` per joint, gated against the acceleration-spike detector. Of 629
torque-rate spikes, **4.9%** coincide with an acceleration spike; the remaining **598 frames**
across all 50 episodes have no motion-side explanation.

<p align="center">
  <img src="reports/figs/torque_spike_vs_accel.png" width="50%">
</p>

**Must not be filtered:** no torque-limit spec exists, so any drop threshold would be arbitrary.

> Slip detection from effort was tested and does not work. Median gripper effort while
> *closed* is **0.0** versus **86.1** while *open* — the channel reports motor current during
> motion, not holding force. A first pass reported slips in 26/50 episodes, all artifact.
> `observation.effort` is usable for transients, not sustained load.

---

## Egocentric

### What quality issues are specific to the wrist camera?

**Motion blur and AE flicker** (findings #3 and #4) are egocentric-specific for the same reason.

The wrist camera is rigidly coupled to the end-effector, so camera motion *is* action magnitude. A
static third-person camera has no such coupling. That is why its blur floor is 7.5× higher and it
barely flickers.

Occlusion — measured, not treated as a defect. The gripper and forearm routinely occlude the
wrist view, and that occlusion coincides with contact. No `occlusion` column is emitted; scoring it
as a defect would down-weight the grasp frames.

### How would your filtering criteria differ from joint-state data?

**Structurally, not by threshold.** Joint state is filtered at the *episode* level: whole episodes
go in or out, trimming applies to every stream at once, and alignment survives trivially. Video is
scored per *frame* but frames cannot be deleted in place — removing frame *k* breaks the index
correspondence for everything after it. Frame-level video defects must be handled by masking,
per-frame weighting, whole-episode rejection, or re-cutting into sub-episodes.

| | Teleoperation (joint state) | Egocentric (wrist video) |
|---|---|---|
| **Natural unit** | Episode — phases have duration | Frame — contact is instantaneous |
| **Filtering** | Trim whole episodes; alignment preserved | Cannot delete frames; mask or weight |
| **What it cannot see** | Whether the gripper actually holds anything | Anything outside the camera's sweep |
| **Failure modes** | Encoder noise, latency, joint limits | Blur, AE hunting, self-occlusion |
| **Labeling cost** | Cheap — 1-D and thresholdable | Expensive — needs human viewing or a model |

The split falls on the modality boundary.

- Findings #1 and #2 have a temporal boundary, so they cut whole episodes.
- Findings #3 and #4 would break alignment if frames were dropped.
- Finding #5 has no threshold that can be justified.

**Whole-episode temporal cuts, yes. Per-frame deletion, never.**

---

## Summary

| # | Finding | Disposition | Task 3 implements as |
|---|---|---|---|
| 1 | Post-completion motion | **FILTER — trim** | `dwell_trim` |
| 2 | Video↔state offset | **FILTER — resample** | `lag_correct` |
| 3 | Motion blur | **ANNOTATE — mask** | `quality.*.blur_weight` |
| 4 | AE flicker | **ANNOTATE — mask** | `quality.*.flicker_candidate` |
| 5 | Torque transients | **ANNOTATE — review flag** | `review.torque_candidate` |
| — | Occlusion | not a defect — retained | deliberately no column |
| — | Trailing *idle* dwell | rejected hypothesis (7/50 eps) | superseded by #1 |

Everything else was clean, a tautology from a percentile threshold, or a hypothesis the data
argued against. #1 and #2 were both added on a second pass: #1 once Task 3 built the gripper-release
detector, #2 once video↔state was cross-correlated rather than inferred from the structural tests.

---

## Reproducing

```bash
conda activate openarm-task1
python pipeline/step1_schema.py            # schema recon
python pipeline/step2_5_state_audit.py     # profiling, joint/effort anomalies, timing
python pipeline/step6_video_quality.py     # video quality scoring (~11 min first run, cached after)
python pipeline/step7_blur_velocity.py     # blur vs velocity correlation
python pipeline/step8_alignment_lag.py     # video<->state temporal lag (finding #2)
python pipeline/step9_10_report.py         # audit_episodes.csv, audit_summary.json
pytest tests/test_integrity.py -v          # 8/8 cross-modal integrity tests
```

---

## Output artifacts

```
reports/
  audit_summary.json            # the 5 findings, machine-readable
  audit_episodes.csv            # one row per episode, every metric — Task 3's input
  alignment_lag.json            # finding #2: +5 frames, 3 speed estimators
  schema_recon.json  audit_summary_state.json  video_quality_summary.json
  blur_velocity_correlation.json
  figs/                         # the 5 figures embedded above
tests/test_integrity.py         # 8/8 (6 structural + next.done + temporal lag)
notebooks/01_audit.ipynb        # executed walkthrough
```
