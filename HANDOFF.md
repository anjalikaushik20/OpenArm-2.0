# OpenArm handoff

This repository contains the OpenArm data-pipeline and VLA take-home work across Tasks 1–5. `OpenArm_Submission.pdf` is the submission; the task README files describe the methods and evaluation.

## Published models

The selected best checkpoints are published at [LoRA](https://huggingface.co/anjali209/openvla-7b-aloha-coffee-lora) (step 3500) and [full fine-tune](https://huggingface.co/anjali209/openvla-7b-aloha-coffee-full) (step 4500). They require the action statistics described in their model cards.

## Local data and outstanding backup (2026-12-21)

`/data/akaush39/open_arm/checkpoints/` holds six full-model snapshots (steps 1000–5000 and final, about 85 GiB) and six LoRA snapshots (about 1.9 GiB). These individual snapshots have not been verified on Hugging Face; do not delete them on the assumption that the published best models cover them. `/data/akaush39/open_arm/curated/coffee_conservative/` holds the curated training dataset (about 632 MiB), including four videos; it has not been verified on a remote destination.

The generated Task01 frame-score/state parquet files and Task05 predicted-action NumPy arrays are tracked in Git as experiment outputs. Caches and local publish scripts may contain environment-specific information and were not added.
