# Task 4 — Policy Evaluation Design

| | |
|---|---|
| **Deliverable** | 3-tier protocol + a milestone success criterion + completion detector |
| **Primary metric** | milestone success **M1–M4**, staged *n*/4 |

The policy under evaluation is the OpenVLA-7B fine-tune from Task 5, trained on Task 3's curated
subset. Two upstream facts constrain everything below:

- There is no success label in this dataset (Task 1). No episode is marked failed, so an
  evaluation protocol has to *create* that label, not assume it.
- Held-out splits must be by episode, never by frame. Task 1 measured 65–75% of wrist frames as
  visually near-static; a frame-level split puts near-duplicates on both sides.

---

## Teleoperation

### Design an evaluation protocol: what metrics, how many rollouts, what success criteria?

**Three tiers, cheapest first**, so tier 1 can kill a bad checkpoint before you book robot time.

### Tier 1 — Offline, on held-out episodes

| Metric | Why |
|---|---|
| **Milestone success (M1–M4), staged *n*/4** | The primary criterion. Did the four task events happen, in order, with plausible holds |
| **Milestone timing error**, in frames | The graded companion — the binary saturates, so a policy that fails everywhere scores 0 regardless of *how*. This ranks two such policies while staying task-referenced |
| **Gripper temporal consistency** | Single-frame steps larger than the demonstrator ever produced, plus direction reversals. Referenced to the demonstration's own maxima, not a chosen threshold |
| Action-distribution KS vs ground truth | Catches mode collapse — a policy emitting the dataset mean would otherwise look fine |

#### The replacement: a milestone-based success criterion

`scripts/milestone_success.py` → `reports/milestone_success.json`

Task 2's weak labeler already localises the events that define this task, so the milestones come
from those labels rather than a new detector:

| | Milestone | Detected as |
|---|---|---|
| **M1** | Coffee pod grasped | left gripper closes |
| **M2** | Pod placed / inserted | left gripper opens |
| **M3** | Dripper basket grasped | right gripper closes |
| **M4** | Basket seated | right gripper opens |

Success = all four, in order, with plausible hold durations, reported staged (*n*/4) because 3/4
is a different failure from 0/4. Detection imports Task 2's `gripper_events` /
`gripper_release_events` by file path rather than reimplementing them, so the definitions cannot
drift from the labeling task's.

| Control | Score | Result |
|---|---|---|
| Real episodes (n=50) | 4/4 | ✓ accepted 50/50 |
| Truncated before the basket | 2/4 | ✓ rejected — M3, M4 absent |
| Gripper never closes | 0/4 | ✓ rejected |
| Pod dropped 5 frames after grasp | 4/4 | ✓ rejected — held 6 frames, not a transport |

**Two detector defects the controls exposed:**

1. `gripper_events` normalises by *its own input's* min/max. Truncating an episode before the right
   arm acts leaves that channel with a range of 0.022 (vs 0.577 when it moves), so its **sensor noise
   is stretched to full scale** and the detector reported a confident grasp at frame 2. Fixed by
   requiring a channel to traverse ≥25% of its dataset-wide span; the worst real episode clears that
   by 3.3×.
2. Grasp-then-release-5-frames-later scored a clean 4/4. Fixed with a minimum hold of 25 frames
   (0.5 s), set from the data — the fastest genuine basket transport is 50 frames, the failure it
   must catch is 6.

#### The completion detector

`scripts/success_detector.py` → `reports/success_detector.json`

A frozen ResNet-18 with a logistic probe on `cam_right_wrist` separates frames before and after task
completion (train episodes 0–39, test 40–49). It detects completion, not success versus failure,
because the dataset has no failed episodes.

| Test frames | Visual AUROC | Frame index only |
|---|---|---|
| Full episodes | 1.000 | 0.999 |
| Within ±60 frames of completion (n = 36) | 1.000 | 0.895 |

The full-episode score is not evidence of a working visual detector, since a clock scores almost the
same. The narrow-window comparison is the one to read. Median detection latency is 32.5 frames.

### Tier 2 — Rollouts in simulation

Success criteria are the **M1–M4 milestones above**, already implemented and validated offline. A
rollout scores by the same function, with the simulator supplying what the gripper channel cannot:
that an object was actually held, that nothing collided, that it finished within budget.

**How many rollouts** — derived from the confidence interval you need, not a round number. For a
binomial proportion the 95% CI half-width at p ≈ 0.5 is ≈ 1/√n:

| n rollouts | 95% CI half-width | Can distinguish |
|---|---|---|
| 20 | ±22% | almost nothing |
| 50 | ±14% | large differences only |
| **100** | **±10%** | a 20-point gap |
| 400 | ±5% | a 10-point gap |

**100 per condition** is the floor for "policy A beats policy B", and only for gaps >20 points. Task
5 measured a 21% run-to-run swing from batch order alone, so anything smaller invites reading noise
as signal. Stratify across initial object positions and lighting rather than repeating one
configuration.

### Tier 3 — Real robot

Same staged criteria, far fewer rollouts (20–30 realistic), plus human review of every failure. At
that sample size the value is the *failure taxonomy*, not the success rate.

### Diagnosing a model that works in simulation but fails on the real robot

Cheapest and most likely first — the boring causes dominate.

1. **Input distribution mismatch.** Compare real camera frames against training frames on the exact
   statistics Task 1 computes: exposure, blur, colour balance. Task 1 found the wrist blur floor is
   7.5× lower than third-person and flickers 3.6× more. **Checkable before any rollout:** run the
   audit on 100 real frames and diff the distributions.
2. Preprocessing skew — the highest-risk silent bug. Task 5 hit three variants: CHW/HWC
   transposition, `[0,1]`→`uint8` without scaling (produces a *black image* that trains and infers
   without erroring), and double normalisation. None of them raise. Assert byte-identical
   preprocessing between train and deploy.
3. **Temporal/latency mismatch.** Task 1 measured video lagging state by 5 frames (100 ms) here. If
   the real system differs, the policy acts on stale observations. Measure it the same way.
4. **Action-space and normalisation mismatch.** `action` is *absolute* joint targets, not deltas —
   getting that backwards produces plausible-looking motion that is completely wrong. Verify the
   controller uses the same q01/q99 the model trained against; Task 5 ships `action_stats.json`
   inside every checkpoint because weights without them are undecodable.
5. **Compounding error.** If the first four are clean, this is the real one. **Diagnostic:** plot
   per-step action error against rollout timestep. Flat = distribution mismatch. Growing =
   compounding. Different fixes (better data vs DAgger).
6. **Contact dynamics.** Task 1's 598 unexplained torque transients are exactly what does not
   transfer from sim, and this task is contact-rich.

---

## Egocentric

### How does egocentric video change evaluation? What failure modes would joint states miss?

Joint states record where the arm went, not whether the object was acquired.

| Failure | Why joint states miss it | Visible egocentrically |
|---|---|---|
| **Grasp closing on nothing** | Gripper trajectory is *identical* either way | Object present/absent between jaws |
| **Slip after grasp** | Arm continues the transport perfectly | Object disappears mid-transport |
| **Wrong object** | Kinematically indistinguishable at the same pose | Object identity |
| **Near-miss insertion** | A few mm is within encoder noise | Visible misalignment at the fixture |
| **Occlusion-driven hesitation** | Reads as a small dwell | Visible cause of the dwell |

The effort channel does not substitute: median gripper effort while *closed* is **0.0** against
**86.1** while open — motor current during motion, not holding force.

**Consequences for the protocol:**
- Log wrist video for every rollout, not just failures — you cannot re-collect it.
- Auto-flag rollouts for review using Task 1's torque detector and Task 3's structural-outlier score.
- Report the *phase* at which failure occurred, not just that it failed.
- **Score video quality alongside the policy.** A failure during a high-blur stretch cannot be
  attributed to the policy — and blur correlates with speed, so the hardest-to-see moments are the
  fastest ones.

## What I would do next

1. **Label failures.** Everything weak here traces to their absence. 20–30 deliberately failed
   demonstrations would convert the completion detector into a real success classifier and give
   Tier-2 rollouts ground truth.
2. **Variable-length episodes.** Fixed 1100-frame recording is what let a clock score 0.999.
3. Measure real-rig latency and image statistics before the first rollout — all verifiable
   offline, at no cost.

---

## Reproducing

```bash
conda activate openarm-task1
cd Task04
python scripts/milestone_success.py                      # M1-M4 criterion + synthetic controls
CUDA_VISIBLE_DEVICES=0 python scripts/success_detector.py
```

---

## Output artifacts

```
scripts/milestone_success.py   # the criterion + its synthetic-failure controls
reports/milestone_success.json # per-episode milestones, staged scores, control results
scripts/success_detector.py    # frozen ResNet-18 + logistic probe
reports/success_detector.json  # AUROC, AP, latency, controls, window sweep
```

Task 5 applies the criterion to real checkpoints — `Task05/scripts/evaluate_milestones.py` imports it
from here **by path**, so what is validated above is exactly what scores the policies. The scores are in
[Task 5](../Task05/README.md#milestone-scores).

---

## Assumptions and limitations

- Milestones are read from the gripper channel, so the criterion confirms the gripper opened and
  closed in the right order at plausible times — not that an object was truly acquired. A grasp
  closing on empty air is kinematically identical. **Necessary, not sufficient.**
- The 25-frame hold threshold is calibrated to this operator and task (fastest genuine transport
  is 50 frames, the failure it catches is 6) and would need re-measuring elsewhere.
- **No failure episodes exist**, so the rejection side is validated against *synthetic* corruptions.
  Those are the failures I thought to construct; real ones will include modes I did not.
- 47 of 50 completion labels are detector-derived, so the visual detector is substantially
  learning to agree with another detector.
