# Task 3 — Data Curation Pipeline

| | |
|---|---|
| **Deliverable** | config-driven filter registry, 3 recipes → a valid `LeRobotDataset` |
| **Output** | **50 episodes / 43,837 frames**, 79.7% retention |
| **Filters that cut** | `lag_correct` (250 frames) · `dwell_trim` (10,913 frames) |
| **Tests** | 16 passing (alignment + synthetic corruption) |

**Dataset:** `lerobot/aloha_static_coffee` — 50 episodes × 1100 frames, 50 fps, 14-D bimanual
state/action/effort, four cameras.

---

## This pipeline implements Task 1's five findings, one-for-one

Task 1 ended with 5 findings and a rule: *remove data only when the fix is unambiguous and
bias-free; otherwise annotate and defer.* This pipeline is that rule executed. No filter here is one
the audit didn't ask for, and no audit finding is ignored.

| Task 1 finding | Disposition | Implemented as | Effect |
|---|---|---|---|
| **#1** Post-completion motion | FILTER — trim | `dwell_trim` | **10,913 frames removed (19.8%)** |
| **#2** Video↔state offset (−5 frames) | FILTER — resample | `lag_correct` | **250 frames removed (0.45%)** |
| **#3** Motion blur (wrist) | ANNOTATE — mask | `quality.*.blur_weight` | 0 removed |
| **#4** AE flicker (wrist) | ANNOTATE — mask | `quality.*.flicker_candidate` | 0 removed |
| **#5** Torque transients | ANNOTATE — review flag | `review.torque_candidate` | 598 flagged, 0 removed |
| — Occlusion (not a defect) | retain | *deliberately no column* | 0 removed |
| — *(new)* Structural outliers | ANNOTATE — review flag | `review.structural_z` | 6/50 flagged, 0 removed |

The two filters are the findings with a temporal boundary; both cut the episode as a whole, so
every stream is cut at the same instant. The three annotations are the per-frame findings, where
deletion would break the parquet↔mp4 correspondence (#3, #4) or needs a threshold that cannot be
justified (#5).

---

## Teleoperation

### Load episodes, apply at least two filtering steps, save a curated subset

Every filter is a pure function `(episode, params) -> (episode, report)`, looked up by name in a
registry, so a recipe is a YAML list rather than a code branch:

```
pipeline/
  run.py                    # load -> transform -> gate -> annotate -> write
  registry.py               # @register("name")
  stages/load.py, write.py
  filters/  lag_correct  dwell_trim  gripper_hysteresis  spike_median
            episode_gates  video_quality  structural_outlier
configs/  audit_only.yaml  conservative.yaml  aggressive.yaml
```

```bash
python -m pipeline.run --config configs/conservative.yaml [--write-video]
```

**The two transforms that remove data**, in the order they must run:

1. **`lag_correct`** (#2) — re-indexes video onto state's timebase. Must run first; every downstream
   stage assumes a shared timebase.
2. **`dwell_trim`** (#1) — trims to `completion_frame + 25 frames`, removing the post-completion
   reset-to-home sweep. **19.8% of all frames** — the largest single effect here.

**Retention, all three recipes:**

| Recipe | Episodes | Frames | Retained | Mean KS vs baseline |
|---|---|---|---|---|
| `audit_only` (baseline) | 50/50 | 55,000 | 100% | — |
| `conservative` (default) | 50/50 | **43,837** | **79.7%** | 0.083 |
| `aggressive` | **26**/50 | **22,639** | **41.2%** | 0.102 |

### Justify your filtering choices

**`lag_correct` runs first, and must.** The trim boundary is defined in state-frame indices, so
video must already share that timebase for the boundary to mean the same physical moment in both
streams. Cost: 5 frames × 50 episodes = 250 (0.45%). **Asserted, not assumed:** re-running
`best_lag()` on the corrected series gives mean |residual| < 2 frames
(`tests/test_alignment.py::test_lag_correction_zeroed_the_measured_lag`).

<p align="center">
  <img src="reports/figs/filter_lag_correct.png" width="85%">
</p>

*Left: the uncorrected lag per episode. 0/50 sit at zero, range 3–8 frames. The spread matters: a
smoothing artifact would give the same constant everywhere.*

*Right: the same `best_lag()` probe re-run after the resample. Mean |residual| is **0.92 frames**,
inside the ±2 band the test requires.*

A single −5 shift is applied to every episode while the true lag ranges 3–8, so the correction
overshoots slightly on the fastest ones. That is why the pass criterion is a band, not exact zero.

`dwell_trim` — why the boundary is labeled, not guessed. Task 1 proved `completion_frame` cannot
be derived from state or video alone. Task 2 hand-labeled 3 episodes; the other 47 need a fallback,
and that is where the plan broke.

<p align="center">
  <img src="reports/figs/filter_dwell_trim.png" width="62%">
</p>

*Every one of the 50 episodes is trimmed, by 75–324 frames. The completion boundary is marked, and
the three hand-verified episodes are flagged on the left edge.*

That consistency is the check that matters. It was **absent** while the rejected detector was in
use, when 30/47 episodes trimmed exactly 0 frames.

The detector's boundaries span 746–995 (median 853), matching the hand-verified labels at 793–904.
So it is not drifting on the 47 episodes it was never validated against.

---

## Egocentric

### How do you detect and remove bad frames (blur, occlusion, overexposure)?

Nothing is removed; bad frames become per-frame columns. Deleting a frame from one camera
breaks the parquet↔mp4 correspondence and desynchronises it from the other three and from state, so
detection feeds weighting rather than deletion.

- **Blur → soft weight.** `blur_weight = clip(lap_var / p10_threshold, 0, 1)`. A hard cutoff makes
  the boundary arbitrary; a ramp degrades gracefully and lets the loss decide. The threshold is the
  camera's *own* p10 (19.8 wrist vs 147.3 third-person) — Laplacian variance is content-dependent, so
  a shared cross-camera threshold would be meaningless.
- **Flicker → `flicker_candidate`, deliberately not `flicker_mask`.** Task 1 found AE hunting
  dominates but didn't fully rule out a per-frame motion confound. The name reflects that.
- **Overexposure → present, currently a no-op.** 0% on this camera. It costs nothing and is the kind
  of gate that fires on the *next* dataset.
- Occlusion → not scored as a defect at all. Self-occlusion is inherent to wrist mounting and
  frequently *is* the contact signal. Its absence is the decision, not an oversight.

**Why weighting rather than removal is the real answer:** blur correlates with joint speed at
r = −0.367, so a per-frame blur filter is a velocity filter in disguise. The `aggressive` recipe
ships that filter anyway with its bias quantified (KS 0.102 vs 0.083) rather than pretending the risk
doesn't exist.

### How do you maintain alignment between cleaned video and cleaned joint states?

1. **Correct the lag first**, before anything else touches the data.
2. **Track video's source index explicitly.** Every episode dict carries `video_orig_idx` — which
   frame of the *original* mp4 each output row came from. `lag_correct` shifts it, `dwell_trim`
   slices it, and every quality lookup indexes through it rather than assuming row position equals
   original frame number. *A lesson from this:* my hand-verified `completion_frame` labels were read
   off **video** frame numbers, which are not the timebase `dwell_trim` consumes — video frame 833 is
   state frame 828. Caught before it became a silent 5-frame boundary error.
3. Re-encode at the trimmed length — never re-reference the original file. Trimming changes frame
   counts, so output videos are genuinely re-decoded and re-encoded, not segment-copied.

---

## The one filter not from Task 1: `structural_outlier`

This stage scores how a demonstration was *performed* rather than whether a signal is corrupt, and
it is the pipeline's only consumer of Task 2's weak labels. It builds a per-episode fingerprint from
the phase segments (when each arm engages, how long it carries, how fragmented the motion is) and
scores each episode against the population.

Feature selection is deliberate, because the naive version breaks three ways. Auditing all 20
extractable features found **constant** ones (`l_grasp_dur`, `r_grasp_dur` are exactly 10 frames,
std 0.0 — that is `GRASP_RELEASE_WINDOW=5` baked into the labeler, and scoring it is a
divide-by-zero); **collinear** ones (`l_reach_dur` ≡ `l_grasp_start`, so one deviation gets counted
three times); and **trivial** ones (`*_reach_start` ≈ 0 everywhere). Seven independent features
survive. Scoring uses **median + MAD**, not mean + std, because a plain z-score divides by a spread
*itself inflated by the outlier it is looking for*. Both properties are regression-tested.

| Episode | Feature | Value vs median | Reading |
|---|---|---|---|
| 6, 9 | `r_transport_dur` | 91, 93 vs **57** | Right arm ~60% longer carrying the basket — alignment struggle |
| 15, 20 | `r_retreat_dur` | 100, 104 vs **226** | Withdrawal under half typical — ended abruptly after placement |
| 0, 39 | `l_nseg` / `r_nseg` | 5 and 18 vs **11–12** | Un- or over-fragmented motion (hesitation proxy) |

**Limitations.** It inherits every weak-label error, so `l_*` features are less trustworthy than
`r_*` given Task 2's measured left-arm asymmetry. `l_nseg` partly measures *how well the labeler
worked* rather than how the demo was performed. And with n=50, MAD gives a wobbly scale estimate.

---

## Synthetic corruption harness

Four gates fire on 0/50 real episodes. Untested code that never fires is not evidence it works.

| Injected defect | Gate | Result |
|---|---|---|
| NaN in `state[300, 4]` | `no_nan` | rejected ✓ |
| 30-frame deletion mid-episode | `timestamp_gaps` | rejected ✓ |
| Truncate to 40 frames | `min_length` | rejected ✓ |
| `lap_var` forced near-zero | `blur_frac_gate` | rejected ✓ |
| 5 untouched real episodes | all four | **all pass** ✓ |
| Injected 15-frame gripper chatter | `gripper_hysteresis` | smoothed ✓, real signal untouched ✓ |

Building this filter exposed two bugs in earlier versions of it. Both are described in
`pipeline/filters/gripper_hysteresis.py`.

---

## Retention and distribution shift

<p align="center">
  <img src="reports/figs/retention_waterfall.png" width="70%">
</p>

The most important plot in this task: per-dimension action histograms across the three recipes,
with a KS statistic per joint.

<p align="center">
  <img src="reports/figs/action_histogram_before_after.png" width="100%">
</p>

*The right-gripper panel is the one to read: `audit_only` (blue) carries a secondary mode around
0.4–0.55 that both curated recipes largely remove. That mode is the reset-to-home sweep — real robot
motion, deliberately dropped, visible here rather than asserted.*

| Recipe | Mean KS | Interpretation |
|---|---|---|
| `conservative` | **0.083** | Not negligible, and reported as such. Trimming removes ~20% of frames of *real robot motion*, so it genuinely removes a mode. That is the intended effect — a policy shouldn't learn "after releasing, sweep home" as part of the task — but it is a deliberate, measured change, not a free lunch |
| `aggressive` | **0.102** | Everything above **plus** dropping the blurriest-quartile episodes. Since blur correlates with speed, that step is a slow-episode selector in a video-quality costume. **The 0.083 → 0.102 gap is the cost of blur-filtering specifically** — which is why finding #3 is annotated, not filtered, by default |

Every filter reports retention *and* distribution shift, since a filter can change what the policy
learns without deleting anything.

---

## Reproducing

```bash
conda activate openarm-task1
cd Task03

python -m pipeline.run --config configs/audit_only.yaml      # baseline, 100% retention
python -m pipeline.run --config configs/conservative.yaml    # default recipe (state-level, fast)
python -m pipeline.run --config configs/conservative.yaml --write-video --max-write-episodes 50
python -m pipeline.run --config configs/aggressive.yaml      # risky recipe, cost quantified

python pipeline/analysis_trim.py                # speed_knee vs gripper_release_knee MAE
python pipeline/analysis_distribution_shift.py  # KS statistics + action histograms
python pipeline/build_curation_report.py        # consolidates -> reports/curation_report.json

pytest tests/ -v                                # 16 passed
```

---

## Output artifacts

```
reports/
  curation_report.json             # consolidated: retention, trim validation, shift, dataset proof
  curation_report_{audit_only,conservative,aggressive}.json
  completion_frames.json           # 3 hand-verified labels, state-frame terms
  trim_validation.json             # speed_knee vs gripper_release_knee
  distribution_shift.json          # KS per joint per recipe
  figs/                            # the 4 figures above
tests/                             # 16 passed (alignment + synthetic corruption)

/data/akaush39/open_arm/           # OUTSIDE the repo — large, regenerable
  curated/coffee_conservative/     #   50 episodes / 43,837 frames, verified loadable
```

---

## Assumptions and limitations

- The largest filter is validated on 6% of the data. `dwell_trim` removes ~20% of the dataset but
  only 3/50 boundaries are human-verified. Highest-value next step: label 10–15 more.
  *Sanity check now that the right detector actually runs on all 47:* boundaries land at frames
  746–995 (median 852), matching the hand-labeled range (793–904), and every episode trims 75–324
  frames. That consistency was conspicuously absent while the rejected detector was in use.
- The −5 frame video shift is a property of this capture rig, not a portable constant.
- Blur/flicker thresholds are per-camera percentiles calibrated on this dataset.
- The curated set carries **2 of the rig's 4 cameras** (`cam_left_wrist`, `cam_high`) — the two Task 1
  scored per-frame. This is a real ceiling on anything downstream wanting multi-view input.
- Output is **one LeRobotDataset v3.0 artifact**: all 50 episodes packed into 2 mp4s per camera plus
  one parquet. No `images/` content by design (`use_videos=True`); the empty `images/` directories
  are encoder scratch space.
