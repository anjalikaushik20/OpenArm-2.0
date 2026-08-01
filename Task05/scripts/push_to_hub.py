"""Publish the two fine-tuned checkpoints to the Hugging Face Hub.

Pushes the `best` checkpoint of each run (the one selected on val_action_mae):

    lora_cam_left_wrist_s0/best   ~309 MB   LoRA adapter, loads on top of openvla/openvla-7b
    full_cam_left_wrist_s0/best    ~15 GB   full-parameter weights

Authentication is taken from the local HF login (`huggingface-cli login`) — no token is read from
the command line or written to disk by this script.

Run with --dry-run first: it resolves the account, shows the target repo ids and the exact file
list, and uploads nothing.
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

CKPT = Path("/data/akaush39/open_arm/checkpoints")
RUNS = {
    "lora": {"src": CKPT / "lora_cam_left_wrist_s0" / "best", "repo": "openvla-7b-aloha-coffee-lora"},
    "full": {"src": CKPT / "full_cam_left_wrist_s0" / "best", "repo": "openvla-7b-aloha-coffee-full"},
}

CARD = """---
license: mit
base_model: openvla/openvla-7b
tags: [robotics, vision-language-action, openvla, lerobot, aloha]
datasets: [lerobot/aloha_static_coffee]
---

# {title}

{intro}

Fine-tuned from [`openvla/openvla-7b`](https://huggingface.co/openvla/openvla-7b) on a curated
subset of [`lerobot/aloha_static_coffee`](https://huggingface.co/datasets/lerobot/aloha_static_coffee)
— a bimanual ALOHA arm making coffee.

## Read this before loading the weights

**`action_stats.json` in this repo is required to decode the model's output.** The action head emits
*bin indices*, not joint values. Turning a bin back into a joint target needs the exact q01/q99
statistics the model was trained against, which are in that file. Weights without it are not a
usable policy.

```python
{snippet}
```

## Training

| | |
|---|---|
| Base model | `openvla/openvla-7b` (7.54B params) |
| Trainable | {trainable} |
| Data | 42,006 train frames (48 episodes) / 1,831 val (2 held-out episodes) |
| Camera | `cam_left_wrist` — a single wrist (egocentric) view |
| Steps | 5,250 = 1.00 epoch |
| Precision | bf16, gradient checkpointing on |
| Optimizer | AdamW, OneCycleLR (`pct_start=0.03`), grad clip 1.0 |
| Learning rate | {lr} |
{extra}| Peak GPU memory | {mem} |
| Wall time | {wall} |
| Checkpoint selected on | `val_action_mae` (best {best}) |

Actions are 14-D joint targets, normalised per dimension with q01/q99 to [-1, 1], discretised into
256 uniform bins, and mapped onto the least-used token ids in the vocabulary (31744-31999). Loss is
cross-entropy over the 14 action tokens with the prompt masked.

Splits are **by episode, not by frame** — 65-75% of wrist frames are visually near-static, so a
frame-level split would put near-duplicates on both sides.

## Limitations

Please read these before using the model for anything.

- **Not validated on a robot or in simulation.** All evaluation was offline and teacher-forced: the
  model saw a real observation every frame and its predictions drove nothing, so compounding error
  is not measured at all.
- **It does not complete the task on held-out episodes.** Scored on a milestone criterion (pod
  grasped -> placed -> basket grasped -> seated, in order), it reaches all four milestones but
  fails the ordering/hold check on **both** held-out episodes: the predicted gripper closes on the
  basket and reopens 1-2 frames later.
- **The gripper command is temporally inconsistent.** Each action is an independent per-frame argmax
  over 256 bins, with nothing tying consecutive frames together. The predicted gripper moves up to
  **0.48 in a single frame** against a demonstration maximum of **0.036**. On hardware that is a
  command to snap the gripper open and shut at 50 Hz.
- **Large train/held-out gap.** The same criterion scores 85-92% on the 48 *training* episodes and
  0/2 on the 2 held-out ones — the model fits the demonstrations it saw and does not transfer.
- **One camera of four.** Only `cam_left_wrist` is used. Notably, the left arm handles the first
  sub-task while the right arm performs the one the model fails on.
- **Action MAE is not a good proxy for competence here.** A "repeat the previous frame's action"
  baseline beats this model 26x on that metric.

The practical next step this points at is constraining the gripper channel temporally at decode
time (action chunking, hysteresis, or a loss term penalising frame-to-frame gripper jumps).

## Provenance

Trained as part of a data-pipeline exercise covering dataset audit, labeling design, curation,
evaluation design, and VLA adaptation. Training data came from a curated build: post-completion
motion trimmed (~20% of frames) and a measured 5-frame video/state offset corrected before training.
"""

LORA_SNIPPET = """from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel
import json

REPO = "{repo_id}"
processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b", dtype="bfloat16", trust_remote_code=True)
model = PeftModel.from_pretrained(model, REPO)

# required to decode bins -> joint targets
from huggingface_hub import hf_hub_download
stats = json.load(open(hf_hub_download(REPO, "action_stats.json")))"""

FULL_SNIPPET = """from transformers import AutoModelForVision2Seq, AutoProcessor
import json

REPO = "{repo_id}"
processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(REPO, dtype="bfloat16", trust_remote_code=True)

# required to decode bins -> joint targets
from huggingface_hub import hf_hub_download
stats = json.load(open(hf_hub_download(REPO, "action_stats.json")))"""

META = {
    "lora": dict(
        title="OpenVLA-7B — ALOHA coffee (LoRA adapter)",
        intro="LoRA adapter (r=32, alpha=64) for bimanual coffee-making. Load on top of the base model.",
        trainable="79,953,920 (1.06%) — LoRA r=32, alpha=64, dropout 0.05",
        lr="2e-4", mem="9.4 GB", wall="70.4 min", best="0.0532 @ step 3500",
        extra="| Target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |\n",
        snippet=LORA_SNIPPET),
    "full": dict(
        title="OpenVLA-7B — ALOHA coffee (full fine-tune)",
        intro="Full-parameter fine-tune for bimanual coffee-making. Self-contained weights.",
        trainable="7,541,237,184 (100%)",
        lr="2e-5", mem="38.0 GB (2x H100, device_map sharded)", wall="72.7 min",
        best="0.0531 @ step 4500", extra="", snippet=FULL_SNIPPET),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="resolve and list; upload nothing")
    ap.add_argument("--private", action="store_true", help="create the repos private")
    ap.add_argument("--only", choices=["lora", "full"], help="push just one of them")
    args = ap.parse_args()

    api = HfApi()                       # token comes from `huggingface-cli login`
    who = api.whoami()
    user = who["name"]
    print(f"[auth] {user}")

    targets = [args.only] if args.only else ["lora", "full"]
    for key in targets:
        src, name = RUNS[key]["src"], RUNS[key]["repo"]
        repo_id = f"{user}/{name}"
        files = sorted(p for p in src.iterdir() if p.is_file())
        size = sum(p.stat().st_size for p in files) / 1e9
        print(f"\n[{key}] {src}  ->  {repo_id}   ({size:.2f} GB, {len(files)} files, "
              f"{'private' if args.private else 'PUBLIC'})")
        for p in files:
            print(f"      {p.stat().st_size/1e6:9.1f} MB  {p.name}")
        if not (src / "action_stats.json").exists():
            raise SystemExit(f"refusing to push {repo_id}: action_stats.json missing — "
                             f"the weights would be undecodable")

        card = CARD.format(**{**META[key], "snippet": META[key]["snippet"].format(repo_id=repo_id)})
        if args.dry_run:
            print(f"      [dry-run] would write README.md ({len(card)} chars) and upload the folder")
            continue

        api.create_repo(repo_id, private=args.private, exist_ok=True, repo_type="model")
        (src / "README.md").write_text(card)
        api.upload_folder(folder_path=str(src), repo_id=repo_id, repo_type="model",
                          commit_message="Add fine-tuned checkpoint (best on val_action_mae)")
        print(f"      done -> https://huggingface.co/{repo_id}")

    if args.dry_run:
        print("\n[dry-run] nothing was uploaded. Re-run without --dry-run to publish.")


if __name__ == "__main__":
    main()
