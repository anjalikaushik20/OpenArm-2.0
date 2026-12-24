# OpenArm 2.0: Robot Data Pipeline and VLA Fine-Tuning

An end-to-end pipeline for robot demonstration data: audit it, label it, curate it, plan the evaluation, and fine-tune a vision-language-action model (OpenVLA-7B) on the result.

It uses [`lerobot/aloha_static_coffee`](https://huggingface.co/datasets/lerobot/aloha_static_coffee): 50 teleoperated demonstrations of a two-arm ALOHA robot making coffee, with 1,100 frames per episode at 50 fps, 14-dimensional joint data and 4 cameras.

![Camera frames from one episode](Task02/reports/figs/ep000_contact_sheet.png)

## Pipeline

| Stage | What it does | Result |
|---|---|---|
| [1. Audit](Task01/README.md) | Checks data quality | 5 findings, 2 of which justify removing data |
| [2. Labeling](Task02/README.md) | Three-level schema with a weak labeler | About 10 segments proposed per episode without human input |
| [3. Curation](Task03/README.md) | Config-driven filters | A valid `LeRobotDataset` with 79.7% of frames kept |
| [4. Evaluation](Task04/README.md) | Three-tier protocol with a success criterion | Milestone-based success metric |
| [5. Fine-tuning](Task05/README.md) | OpenVLA-7B, LoRA and full-parameter | [LoRA model](https://huggingface.co/anjali209/openvla-7b-aloha-coffee-lora), [full fine-tune](https://huggingface.co/anjali209/openvla-7b-aloha-coffee-full) |

## Setup

```bash
conda create -n openarm-task1 python=3.11 -y && conda activate openarm-task1
pip install -r requirements.txt
conda install -y ffmpeg -c conda-forge
```

Commands to reproduce each stage are in that stage's README.

## Repository layout

Each `Task` folder stands alone, with code in `pipeline/` or `scripts/`, measured output in `reports/`, and tests in `tests/` where they apply (Tasks 1 to 3).

`Task03/artifacts/coffee_conservative/` holds the curated metadata and tables. The matching videos are in a private Hugging Face dataset.
