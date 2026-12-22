# OpenArm 2.0 — Egocentric Data & Teleoperation Pipeline

Take-home submission.

**Dataset:** `lerobot/aloha_static_coffee` — 50 teleoperated demonstrations of a bimanual ALOHA arm
making coffee. Each episode: 1,100 frames @ 50 fps, 14-D joint state/action/effort, 4 cameras
(2 third-person, 2 wrist-mounted "egocentric").

*What the data is, and what Task 2 adds to it: four synchronised camera streams (two third-person,
two wrist), the weak-label segment tracks derived from them, and the gripper/speed/effort traces
they come from — all on one timebase. Everything in Tasks 3–5 is built on these three layers.*

![Camera Captures](Task02/reports/figs/ep000_contact_sheet.png)

---

## The five tasks

| Task | Description | Detail |
|---|---|---|
| **1 Audit** | Identifying Quality Issues | [Task01](Task01/README.md) |
| **2 Labeling design** | 3-level schema, weak labeler, inter-annotator agreement | [Task02](Task02/README.md) |
| **3 Curation pipeline** | Config-driven filters → a valid `LeRobotDataset` | [Task03](Task03/README.md) |
| **4 Evaluation design** | 3-tier protocol, success criterion, completion detector | [Task04](Task04/README.md) |
| **5 VLA fine-tuning** | OpenVLA-7B, LoRA **and** full-parameter finetuning | [Task05](Task05/README.md) |
---

## Repository

Every task is a self-contained directory with the same shape — `pipeline/` or `scripts/` for code,
`reports/` for measured output, `README.md` for the derivation, `tests/` where there is something to
assert.

```
Task01/  Dataset audit       pipeline/step1..step10        tests/ (8)
Task02/  Labeling design     pipeline/weak_labels.py       tests/ (3)
Task03/  Curation pipeline   pipeline/filters/ + configs/  tests/ (16)
Task04/  Evaluation design   scripts/
Task05/  VLA fine-tuning     scripts/
```
## Setup

```bash
conda create -n openarm-task1 python=3.11 -y && conda activate openarm-task1
pip install -r requirements.txt
conda install -y ffmpeg -c conda-forge
```

Per-task reproduction commands are in each task's README.

### Preserved artifacts

The final full and LoRA checkpoints are available in the private [Hugging Face checkpoint repository](https://huggingface.co/anjali209/openarm-coffee-final-checkpoints); the complete curated dataset is in the private [Hugging Face dataset repository](https://huggingface.co/datasets/anjali209/openarm-coffee-curated). Access requires permission. `Task03/artifacts/coffee_conservative/` contains the smaller metadata and tabular files; its videos are in the dataset repository. The selected best-validation models remain linked in [Task 5](Task05/README.md).
