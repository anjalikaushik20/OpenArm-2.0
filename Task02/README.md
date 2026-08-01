# Task 2 — Data Labeling Design

| | |
|---|---|
| **Deliverable** | 3-level schema (episode / segment / frame) + weak labeler + IAA |
| **Bootstrap** | ~10–11.5 segments proposed per episode, no human input |
| **Agreement** | **tIoU 0.589** · F1@0.25 0.654 · MoF±5 0.627 |
| **Tests** | 3 passing (`tests/test_weak_labels.py`) |

The schema has no success flag, completion timestamp, or phase annotation, so a successful early
finish and a failure that ran out of clock are indistinguishable from the data. Every label below is
either derivable from a signal Task 1 measured, or is a field a human must supply; annotators
correct proposals rather than drawing boundaries from scratch.

---

## Teleoperation

### Q1 — What level to label at, and with what tool?

All three levels, because they answer different questions — plus a thin custom annotator that
exports Label Studio JSON.

#### Episode level

```yaml
episode:
  task_id, language_instruction
  outcome: {success, partial, failure}
  completion_frame: int | null        # THE field Task 1 proved is unrecoverable
  failure_mode: [missed_grasp, slip_after_grasp, wrong_placement, collision,
                 drop, misalignment, timeout, none]
  operator_id, lighting_condition, object_set, difficulty
```

`completion_frame` supplies Task 3's trim boundary, separates success from timeout, and provides
labels for a completion detector. `null`-able so an episode that never completed is representable.

**Status: 3 of 50 labeled.** Task 3 hand-verified episodes 0, 10 and 45 by decoding
`cam_right_wrist` around the candidate window, then used them to validate a detector for the other
47 — the gripper-release event this task identified, which lands within **1 frame** of the human
labels and trimmed ~20% of the dataset. The remaining 47 boundaries are detector-derived, not
human-verified.

> Labels read off video frame numbers are **not** in the same timebase as the state-frame boundary a
> trim stage consumes — video lags state by 5 frames (Q4). Stored labels are state-frame values.

#### Segment level — three parallel tracks

```yaml
segment:
  tracks: [left_arm, right_arm, coordination]
  arm_phases_auto:  [idle, reach, grasp, transport, place_release, retreat]   # weak labeler emits
  arm_phases_human: [pre_grasp, lift, align, place, release, recover]         # human refinement only
  coordination_phases: [independent, lead_follow, synchronized, handoff]
  fields: {start_frame, end_frame, track, phase, annotator_id, confidence}
```

The platform is bimanual (14-D = 2 × 7), so a single global phase sequence cannot express one arm
working while the other idles. Three tracks can.

The phase vocabulary is split by producer. The original flat list of 11 phases was checked
against emitted labels: **6 of 11 never appeared** across 50 episodes, and `place_release` was
emitted but never declared. `arm_phases_auto` now holds the 6 the weak labeler emits;
`arm_phases_human` holds the 6 that require human refinement.

**Taxonomy correction.** An initial `handoff` taxonomy built from `cam_high` was contradicted by
the gripper channel: the left gripper closes at frames 62–77, the right not until 688–764 — **a gap
of over 600 frames**, i.e. two objects handled in sequence, not a transfer.

<p align="center">
  <img src="reports/figs/ep000_contact_sheet.png" width="85%">
</p>

*Episode 0 every 50 frames — the view that produced the wrong read. The arms do appear to meet
mid-episode. `ep025` and `ep049` in the same directory show the pattern holds.*

Measured across all 50: `lead_follow` **50/50**, `handoff` **0/50**. The coordination track is
therefore degenerate on this dataset and retained only for schema generality.

#### Frame level

```yaml
frame:
  gripper_state: {open, closing, closed, opening}   # per arm
  contact: bool                                      # per arm
  in_hand_object: str | null
  is_keyframe: bool
  quality_weight: float                              # inherited from Task 1's audit columns
```

`quality_weight` is the *same column* Task 1's blur and flicker detectors produced — labeling and
curation write into one table, not two that must later be reconciled.

#### The weak-label bootstrap

Three detectors in `pipeline/weak_labels.py` generate boundaries with no human input:

| Signal | Produces | Relationship to Task 1 |
|---|---|---|
| Gripper channel, Schmitt trigger | grasp / release boundaries | New detector on the column Task 1's *chatter* check used |
| Smoothed joint speed, percentile threshold | idle / reach / transport / retreat | New detector, same velocity computation style |
| Torque-rate spike gated on accel spike | candidate failure moments | **Exact reuse** of Task 1 finding #5 — reproduces its 598-frame count |

This proposes **~10–11.5 segments per episode** and reproduces Task 1's 598 unexplained-torque frames
exactly, now serving as pre-seeded review candidates. The annotator's job collapses to nudging
proposals and supplying what no signal can infer: `outcome`, `completion_frame`, `failure_mode`,
`in_hand_object`.

#### Tooling

| Option | Verdict |
|---|---|
| CVAT | Strong for per-frame masks. No joint-state timeline. |
| Label Studio | Good video timeline, JSON import. Cannot render joint/torque traces against video. |
| FiftyOne | Best for embedding-based outlier review, not temporal segmentation. |
| **Custom** | **Chosen.** Four camera panes + speed / gripper / effort traces on one timebase. |

**Why custom:** to place a grasp boundary correctly an annotator must see the wrist video and the
gripper trace *simultaneously*, and no off-the-shelf tool renders both on one timeline.

<p align="center">
  <img src="reports/figs/annotator_mockup.png" width="88%">
</p>

*Real episode-0 data: four camera panes, the three weak-label segment tracks, and the
gripper/speed/candidate-failure traces — one shared timebase, one scrub line. The staggered gripper
plateaus in the bottom panel are the 600-frame offset that corrected the taxonomy.*

Exporting Label Studio JSON inherits its review queue and multi-annotator machinery for free.

---

### Q2 — Measuring inter-annotator agreement for motion-based labels

Cohen's / Fleiss' kappa is not used: it assumes pre-aligned discrete items, and temporal
segmentation has none — annotators disagree about where boundaries fall and how many segments exist.
Computed per frame, kappa scores a 2-frame boundary shift as harshly as a mislabeled phase.

| Metric used | Captures |
|---|---|
| Temporal IoU @ {0.10, 0.25, 0.50} | Per-segment overlap, threshold-swept |
| F1@k | Tolerates boundary jitter, penalises over-segmentation |
| MoF (Mean over Frames) with ±5-frame tolerance | Frame accuracy that forgives sub-100 ms disagreement |
| Krippendorff's α_u *(specified, not run — needs ≥2 annotators)* | Agreement under differing segmentation |

<p align="center">
  <img src="reports/figs/iaa_metrics_explained.png" width="92%">
</p>

*A worked example on a hand-built disagreement between two annotators. Each panel shows what its
metric is scored over: tIoU over a pair of same-phase segments, F1@0.25 over matched pairs, MoF over
every frame.*

*Each catches something the others miss. Splitting `transport` in two costs nothing in tIoU but drops
F1 precision to 0.833. The boundary shifts that dominate tIoU are largely forgiven by MoF's tolerance
(0.909 → 0.931).*

Generated by `pipeline/explain_iaa_metrics.py`, which calls the same `iaa.py` functions `run_iaa.py`
uses — every number on the panels is computed, not drawn.

**Measured** (weak-label proposals vs. my manual correction, episodes 0 and 25):

| | tIoU | F1@0.25 | MoF (±5 frames) |
|---|---|---|---|
| ep0 left / right | 0.483 / 0.706 | 0.800 / 0.625 | 0.612 / 0.656 |
| ep25 left / right | 0.526 / 0.643 | 0.667 / 0.526 | 0.661 / 0.579 |
| **mean** | **0.589** | **0.654** | **0.627** |

The fix was to change *what counts as a release*. The operator never opens the left gripper far
enough to cross a fixed threshold, but the gripper value still drops sharply. Detecting that drop
instead finds the release in every episode:

| How a release is detected | Left-arm releases found |
|---|---|
| Gripper value crosses a fixed threshold | 15 of 50 episodes |
| Gripper value drops by >15% of its range | **50 of 50 episodes** |

Three versions were then scored, to decide how the two detectors should be combined:

| Version | tIoU overall | left arm | right arm |
|---|---|---|---|
| Threshold only *(original)* | 0.549 | 0.424 | 0.675 |
| Drop only | 0.572 | 0.505 | 0.640 |
| **Threshold first, drop as fallback** | **0.589** | **0.504** | **0.675** |

The final version tries the threshold first and falls back to the drop detector only when the
threshold finds nothing. That recovers the left arm without changing the right. It also lifts MoF
from 0.531 to 0.627, and is regression-tested in `tests/test_weak_labels.py`.

**Limitations:** this is weak-label-vs-manual-correction, not multi-annotator IAA, and the
correction was not blind to the proposals.

**Protocol for a real effort:** 10 of 50 episodes double-labeled, pilot round, adjudication pass,
agreement reported **per phase** (grasp boundaries are far crisper than reach/transport transitions).
Targets α ≥ 0.667 tentative, ≥ 0.80 acceptable, boundary tolerance ±5 frames.

---

## Egocentric

### Q3 — What to label in egocentric video

<p align="center">
  <img src="reports/figs/ep000_cam_left_wrist.png" width="100%">
</p>

*The pod is visible in the gripper from frame ~100 to ~500, and gone by ~600.*

Object-in-hand is directly observable here. Joint states cannot confirm it, because the gripper
trajectory is identical whether or not something is between the fingers.

```yaml
egocentric_frame:
  object_interaction:
    contact_interval: bool
    active_object: str | null
    interaction_verb: [approach, touch, grasp, hold, insert, release, none]
  coordination_phase: [search, approach, servo, contact, manipulate, withdraw]
  failure_moment:
    type: [slip, miss, collision, occlusion_hesitation, drop, none]
  visibility:
    target_in_frame: bool
    self_occlusion: bool
  gaze_proxy: bbox | null
```

- **Object interaction — high.** Visible in the wrist view, nearly invisible in joint positions. This
  is the label that justifies having an egocentric stream at all.
- **Failure moments — high, and cheap.** Pre-seeded from Task 1's 598 torque frames, so the annotator
  reviews candidates instead of scrubbing 55,000 frames.
- **`target_in_frame` — nearly free, high leverage.** One boolean that explains a specific VLA failure
  mode: language grounding degrades when the referred object leaves frame.
- **`self_occlusion` — recorded, never filtered.** It is frequently the *signature of contact*.

**Gaze proxy is deliberately deprioritised.** A wrist camera has no gaze, and the image-center prior
is a proxy for end-effector heading — which forward kinematics already gives exactly. Annotating it
would re-derive, less accurately and at human cost, what the joint states already contain.

**Structural asymmetry:** joint-state labels are naturally **segment**-level (phases have duration);
egocentric labels are naturally **frame**-level (contact and visibility are per-frame). Q4 resolves
that mismatch.

### Q4 — Temporal alignment between egocentric and joint-state labels

Three layers:

1. **Labels reference timestamps, never frame indices.** Indices break the moment any stage trims or
   re-cuts an episode — which a completion-driven trim does.
2. **Cross-modal joins resolve by time.** Nearest-neighbour within tolerance for discrete labels,
   interpolation for continuous state — the same mechanism LeRobot's `delta_timestamps` / `tolerance_s`
   use, so labels ride the machinery the training loader already has. Frames near a transition are
   flagged ambiguous rather than forced.
3. Camera-to-state latency: +5 frames (100 ms), video lagging state.

That third number is **Task 1's finding #2**, not a labeling result — a stream-alignment defect is a
data-quality question. Derivation and robustness checks are in Task 1's README.

What is this task's business is the consequence, and it corrected the design. My original plan
specified a symmetric ±5 frame tolerance. That is wrong: folding a *signed systematic offset* into a
*symmetric window* lets video-derived and state-derived boundaries agree while both being wrong in
the same direction. Corrected to a **deterministic −5 frame shift before joining**, plus a **±2 frame
residual tolerance** matching the measured std.

---

## Assumptions and limitations

- Weak labels are **proposals for human correction**, not ground truth.
- Reported agreement is weak-label-vs-manual-correction, not multi-annotator IAA, and was not blind.
- Krippendorff's α_u is specified but not computed — it needs ≥2 independent annotators.
- The coordination track is degenerate here (`lead_follow` 50/50, `handoff` 0/50).
- The −5 frame shift is a property of this capture rig, not a portable constant.
- `completion_frame` is labeled for 3 of 50 episodes; the other 47 are detector-derived.

---

## Repository map

```
Task02/
  schema/labels.yaml            # three-level taxonomy + the documented taxonomy correction
  pipeline/
    weak_labels.py              # gripper Schmitt trigger, speed phases, torque candidates
    run_weak_labels.py          # runs over all 50 episodes -> reports/weak_labels.json
    iaa.py, run_iaa.py          # tIoU / F1@0.25 / MoF, weak vs manual
    mockup_timeline.py          # tooling justification on real episode-0 data
    compat.py                   # version-robust LeRobotDataset import
  reports/                      # weak_labels.json, iaa.json, figs/
  tests/test_weak_labels.py     # 3/3 — includes the fallback-detector regression test
```

---

## What this hands downstream

- `quality_weight` per frame (blur, flicker) — apply the −5 frame shift before joining to state.
- `completion_frame` — the labeled trim boundary Task 3 consumes (3 labeled, 47 detector-derived).
- 598 torque-flagged frames — a review queue, not a filter.
- Alignment constants: −5 frame video shift, ±2 residual tolerance.
- The gripper event detectors, which **Task 4 imports by path** to build its success criterion — so
  the milestone definitions cannot drift from the labeling task's.
