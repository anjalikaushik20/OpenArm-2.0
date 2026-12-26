# Task 5 — Model Adaptation (VLA, Option A)

| | |
|---|---|
| **Deliverable** | OpenVLA-7B fine-tuned — **LoRA and full-parameter**, 1.00 epoch each |
| **Data** | 42,006 train frames (48 eps) / 1,831 val (2 eps), split by episode |
| **Cost** | LoRA 9.40 GB / 70.4 min · Full 37.96 GB / 72.7 min |
| **Weights** | published to the Hugging Face Hub — see below |

### Published checkpoints

| Model | Hub |
|---|---|
| LoRA adapter (309 MB) — loads on top of `openvla/openvla-7b` | **[anjali209/openvla-7b-aloha-coffee-lora](https://huggingface.co/anjali209/openvla-7b-aloha-coffee-lora)** |
| Full fine-tune (15 GB) — self-contained weights | **[anjali209/openvla-7b-aloha-coffee-full](https://huggingface.co/anjali209/openvla-7b-aloha-coffee-full)** |

Both repos ship `action_stats.json` alongside the weights. The action head emits *bin indices*, so
decoding one back into a joint target needs the exact q01/q99 statistics the model trained against.
Weights without that file are not a usable policy.

`openvla/openvla-7b` (7.54B params) was fine-tuned on Task
3's curated dataset — both **LoRA** and **full-parameter** — for a full epoch over all 50 curated
episodes, with episode-level held-out validation and saved checkpoints.

| | LoRA | Full fine-tune |
|---|---|---|
| Trainable | 80M (**1.06%**) | **7.54B (100%)** |
| Peak GPU memory | **9.4 GB** | **38.0 GB** (2× H100, sharded) |
| Steps | 5,250 = **1.00 epoch** | 5,250 = **1.00 epoch** |
| Wall time | 70.4 min | 72.7 min |
| Best val action MAE *(checkpoint-selection metric)* | 0.0532 @ 3500 | 0.0531 @ 4500 |

**Training data:** 43,837 curated frames → 42,006 train (48 episodes), 1,831 val (2 held-out).

Full fine-tuning 7.54B parameters matched LoRA's 80M, at 4× the memory and the same wall time.
Confirmed two ways: a 3-seed test at 300 steps, and this full-epoch run.

> Action error alone does not show whether the task would succeed. See [Milestone scores](#milestone-scores)
> below, which apply the [Task 4](../Task04/README.md) criterion to both checkpoints.

---

## Teleoperation

### How would you fine-tune a pre-trained VLA? What data format does it expect?

A VLA does not regress actions — it emits them as text tokens. That determines the whole format
(`scripts/vla_data.py`):

1. **Image** — one camera frame per timestep, PIL RGB, *unnormalised* (the processor owns resize and
   normalisation; doing it twice is a real bug — see Egocentric).
2. **Instruction** — OpenVLA's exact pretraining template,
   `"In: What action should the robot take to {instruction}?\nOut:"`. Changing this string at
   fine-tune time is a silent distribution shift on the text side.
3. **Action** — 14-D joint targets → per-dim q01/q99 normalisation to [−1,1] → 256 uniform bins →
   mapped onto the **least-used token ids** in the vocabulary (31744–31999).

OpenVLA overwrites rarely-used tokens rather than extending the embedding matrix, so the action
head adds **no new parameters** and needs no `resize_token_embeddings`. Loss is cross-entropy over
the 14 action tokens with the prompt masked to `-100`.

**Normalisation stats come from the *curated* set, not raw.** Task 3's trim removed ~20% of frames
and shifted the action distribution (KS = 0.083), so raw stats would mis-scale every bin. Verified
by round-trip: discretise→undiscretise is accurate to within half a bin width.

### Key hyperparameters

| Parameter | LoRA | Full FT | Reason |
|---|---|---|---|
| Learning rate | 2e-4 | **2e-5** | LoRA tolerates ~10× higher LR because only adapters move |
| LoRA r / α | 32 / 64 | — | α = 2r keeps the effective update scale ≈1 |
| Precision | bf16 | bf16 | fp16 underflows action-token logits in a 32k softmax tail |
| Target modules | `q,k,v,o,gate,up,down` | all | Attention-only LoRA under-fits — the MLP remaps visual features to motor output |
| Batch | 4 × 2 accum | same | Binding constraint is 256 image patch tokens, not 14 action tokens |
| Grad checkpointing | on | on | Full FT needs it: naive AdamW is 120.6 GB |

### Result: full fine-tuning buys nothing over LoRA

**(a) 3 seeds × 2 modes, 300 steps — statistically indistinguishable:**

| | Full FT | LoRA | Welch p |
|---|---|---|---|
| Best val loss | 5.267 ± 0.144 | 5.261 ± 0.028 | **0.95** |
| Final val action MAE | 0.0764 ± 0.0004 | 0.0749 ± 0.0055 | **0.68** |

**(b) Full epoch, all 50 episodes — same conclusion at 5× the data:**

| step | LoRA loss / MAE | Full loss / MAE |
|---|---|---|
| 250 | 4.577 / 0.0711 | 4.519 / 0.0693 |
| 1000 | 5.034 / 0.0630 | 4.899 / 0.0588 |
| 2000 | 5.283 / 0.0560 | 5.410 / 0.0548 |
| 3500 | 6.011 / **0.0532** | 6.215 / 0.0537 |
| 5250 | 7.195 / 0.0533 | 6.293 / **0.0531** |

A 0.1% difference on the checkpoint-selection metric. 94× the trainable parameters and 4× the peak
memory produced no measurable gain.

One asymmetry: full FT's val loss plateaus (~6.29 from step 4000) while LoRA's climbs to 7.20, so
full FT stays better calibrated late in training despite identical decoded action error.

### What the held-out split revealed that training loss hid

| step | VAL loss | VAL action MAE |
|---|---|---|
| 250 | **4.58** ← loss best | 0.0711 |
| 1000 | 5.03 | 0.0630 |
| 2000 | 5.28 | 0.0560 |
| **3500** | 6.01 | **0.0532** ← MAE best |
| 5250 | **7.20** | 0.0533 |

The two metrics disagree by an order of magnitude in step count. Cross-entropy bottoms at 250
then climbs +52%; action MAE keeps improving to 3500 then flattens. CE punishes
confident-but-wrong *token* predictions, so the model grows miscalibrated while its *decoded action*
holds. For a control policy the decoded action is what executes, so `--select-on val_action_mae` is the
default. Either way, **training past ~3500 steps bought nothing.**

### Milestone scores

`scripts/evaluate_milestones.py` scores both checkpoints with Task 4's M1–M4 criterion. This is
teacher-forced: the model sees the real camera frame at every step and its predictions drive nothing,
so the scores are an upper bound on rollout success.

| Episodes | LoRA | Full FT | Source |
|---|---|---|---|
| **Held-out (8, 9)** | **0/2** | **0/2** | `reports/milestone_eval_lora_vs_full.json` |
| All 50 (48 seen in training) | 41/50 | 44/50 | `reports/milestone_eval_all50.json` |

On the held-out episodes both checkpoints reach all four milestones, but the predicted gripper command
chatters and releases the basket 1–2 frames after grasping it, so the minimum-hold rule rejects them.
Pooled action MAE does not show this: the gripper is 2 of 14 dimensions and each spike lasts one frame.
No simulated or real-robot rollout has been run.

---

## Egocentric

### How would you preprocess and align the wrist camera stream?

Three silent failure modes, all hit or guarded (`CuratedVLADataset._to_pil`):

- **CHW → HWC.** LeRobot yields channel-first; PIL expects channel-last. Passing CHW through is read
  as a 3-pixel-tall image.
- **[0,1] float → uint8 *with* the ×255.** Casting without scaling floors every pixel to 0 — a
  black image that trains and infers without erroring, the worst available failure.
- **Do NOT resize/normalise here.** The Prismatic processor applies OpenVLA's own resize and
  normalisation; doing it first double-normalises and moves the input off the pretrained distribution.

**Alignment is inherited**, and is why this works at all: Task 1 measured video lagging state by
5 frames (100 ms), and Task 3's `lag_correct` resamples both streams onto a common timebase before
trimming. Without it every (image, action) pair would be mismatched by 100 ms — training the model to
predict the action for a moment it cannot yet see.

### What failure modes arise when a third-person-pretrained VLA gets egocentric input?

OpenVLA's pretraining (Open X-Embodiment) is overwhelmingly third-person, so a wrist view is an
input-distribution shift on top of the task shift:

1. **No stable reference frame.** The camera *is* the end-effector, so the scene sweeps and the robot
   is nearly invisible. Features encoding "gripper relative to target" go uninformative.
2. **Scale shift at contact.** The object fills the frame near grasp — a viewpoint scarcely
   represented in pretraining, exactly when precision matters most.
3. **Self-occlusion is signal, not noise.** The gripper occludes the view *at the moment of contact*;
   a prior treating occlusion as degradation discounts the most informative frames.
4. **Blur correlates with action magnitude** (r = −0.367). Image quality degrades exactly when the
   commanded action is largest — visual quality and action difficulty are adversarially coupled in a
   way third-person data never taught.
5. Frozen vs unfrozen vision tower cuts both ways. Freezing prevents catastrophic forgetting on
   small data but also prevents *adapting* to the viewpoint.

What the measurement shows — and why it does not confirm the above. A `cam_high` vs
`cam_left_wrist` run converged to nearly the same place (0.0503 vs 0.0636), a 26% gap barely above
the measured 21% seed noise. That experiment cannot detect the viewpoint shift: 120-step runs on
training loss largely measure memorisation, the vision tower was frozen, and there was no held-out
eval. The five failure modes are grounded in Task 1's measurements and in what OpenVLA was pretrained
on — hypotheses this run was not designed to test.

---

## What connects this to Tasks 1–3

| Upstream | Used here as |
|---|---|
| Task 3 curated dataset (trimmed, lag-corrected, 50 eps) | training set + source of action-normalisation stats |
| `quality.cam_left_wrist.blur_weight` (Task 1 #3) | **per-sample loss weight** |
| `review.structural_z` (Task 3) | optional episode exclusion (default **off**) |
| Task 1 finding #2: −5 frame lag | (image, action) pair alignment |

The blur weight is the payoff of Task 1's "annotate, don't delete." Task 1 refused to filter
blurry frames because blur correlates with joint speed. Because Task 3 wrote a *soft weight column*
instead of dropping rows, this script can down-weight those frames in the loss while keeping them in
the distribution. That needs per-sample loss (`reduction="none"` then a weighted mean); a plain
`model(**batch).loss` averages over the batch and makes the column unusable. Confirmed active: mean
batch weight varies 0.909–1.000 rather than sitting at 1.0.

---

## Limitations

- **One camera of four.** OpenVLA takes a single image; only `cam_left_wrist` is fed, and Task 3's
  curated set contains just 2 of the rig's 4 streams. Multi-view needs a different architecture.
- **n=1 per mode at full-epoch scale.** The seed-controlled comparison is the 300-step one.
- **Only 2 held-out episodes**, so the validation curves rest on a small sample.
- **Validation subset is 100 frames** (fixed stride over 1,831), chosen so evaluation cost does not
  dominate training time.

---

## Reproducing

```bash
conda activate openarm-task1
cd Task05

# full epoch, both modes, snapshots every 1000 steps
CUDA_VISIBLE_DEVICES=0,1 python scripts/finetune_full.py --mode lora --seed 0 \
    --max-steps 5250 --batch-size 4 --grad-accum 2 --eval-every 250 --save-every 1000
CUDA_VISIBLE_DEVICES=0,1 python scripts/finetune_full.py --mode full --seed 0 \
    --max-steps 5250 --batch-size 4 --grad-accum 2 --eval-every 250 --save-every 1000
```

```
scripts/vla_data.py       # curated dataset -> VLA batches; action tokenisation; episode split
scripts/finetune_full.py  # FULL vs LoRA, 2-GPU sharding, --seed, --save-every
scripts/finetune_vla.py   # earlier LoRA-only script; kept for the camera/quality ablations
reports/fullft_*.json     # validation curves, snapshots, checkpoint paths
scripts/evaluate_milestones.py  # both checkpoints scored with Task 4's milestone criterion
scripts/evaluate_checkpoint.py  # action MAE of one checkpoint against simple baselines
scripts/push_to_hub.py    # publishes the best checkpoints
reports/milestone_eval_*.json   # milestone scores: held-out episodes and all 50
reports/action_stats_curated.json
```
