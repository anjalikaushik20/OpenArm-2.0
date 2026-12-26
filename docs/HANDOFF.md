# OpenArm handoff

This repository contains the OpenArm data-pipeline and VLA take-home work across Tasks 1–5. `OpenArm_Submission.pdf` is the submission; the task README files describe the methods and evaluation.

## Published models

The selected best checkpoints are published at [LoRA](https://huggingface.co/anjali209/openvla-7b-aloha-coffee-lora) (step 3500) and [full fine-tune](https://huggingface.co/anjali209/openvla-7b-aloha-coffee-full) (step 4500). They require the action statistics described in their model cards.

## Local data and outstanding backup (2026-12-21)

`/data/akaush39/open_arm/checkpoints/` holds six full-model snapshots (steps 1000–5000 and final, about 85 GiB) and six LoRA snapshots (about 1.9 GiB). These individual snapshots have not been verified on Hugging Face; do not delete them on the assumption that the published best models cover them. `/data/akaush39/open_arm/curated/coffee_conservative/` holds the curated training dataset (about 632 MiB), including four videos; it has not been verified on a remote destination.

The generated Task01 frame-score/state parquet files and Task05 predicted-action NumPy arrays are tracked in Git as experiment outputs. Caches and local publish scripts may contain environment-specific information and were not added.

## Preservation update (2026-12-21)

The final full and LoRA checkpoints are in the private [OpenArm final checkpoints repository](https://huggingface.co/anjali209/openarm-coffee-final-checkpoints), under `full/` and `lora/`; all 28 local files were checked against their remote content hashes. These are separate from the publicly published best-validation checkpoints above. The curated dataset, including all four videos, is in the private [curated dataset repository](https://huggingface.co/datasets/anjali209/openarm-coffee-curated); all nine files were checked against remote hashes. Access requires permission to the private repositories. Task03/artifacts/coffee_conservative contains its non-video metadata and tabular data; retrieve videos from Hugging Face using the original paths.

The user chose not to retain intermediate checkpoints. The ignored local `Task05/scripts/push_to_hub.sh` was not published because an automated scan found a possible credential; do not commit it without a proper secret review. The prior note that final snapshots and dataset had not been verified predates this update.

## Final snapshots removed (2026-12-21)

At the user’s request, the private `anjali209/openarm-coffee-final-checkpoints` repository and its final full and LoRA snapshots were deleted. The two public best-validation models linked above remain available, and the private curated dataset is unchanged. Earlier notes describing final snapshot availability are historical.

## Local environment cleanup (2026-12-21)

The local `openarm-task1` Conda environment and its symlink were removed after checking for active use. `ENVIRONMENT_INVENTORY.md` records package names, versions and Conda builds; it is an inventory rather than a reproducible lockfile. The local OpenArm repository and data folders had already been removed. The public best-validation models and private curated dataset remain available at the links above.
