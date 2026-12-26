# OpenArm 2.0: Robot Data Pipeline and VLA Fine-Tuning

A pipeline that takes robot demonstrations from raw recordings to a trained policy: audit the data, label it, curate it, define how a policy is evaluated, and fine-tune the vision-language-action model OpenVLA-7B on the curated set.

It was built as a take-home project ([brief](OpenArm_DataPipeline_TakeHome.pdf), [submitted write-up](OpenArm_Submission.pdf)). The data is [`lerobot/aloha_static_coffee`](https://huggingface.co/datasets/lerobot/aloha_static_coffee): 50 teleoperated episodes of a two-arm ALOHA robot making coffee, each 1,100 frames at 50 fps, with 14-dimensional joint state and 4 cameras.

![Camera frames from one episode](Task02/reports/figs/ep000_contact_sheet.png)

## Pipeline and results

| Stage | What it does | Main result |
|---|---|---|
| [1. Audit](Task01/README.md) | Checks joint data, timing, torque and video quality | 5 findings: 2 justify cutting data, 3 are annotated instead. Video lags joint state by 5 frames (100 ms) |
| [2. Label](Task02/README.md) | Episode, segment and frame schema, with a weak labeler that proposes segments | About 11 segments per arm per episode with no human input. Mean temporal IoU 0.589 against manual correction (2 episodes) |
| [3. Curate](Task03/README.md) | Config-driven filters that write a valid `LeRobotDataset` | 50 episodes and 43,837 of 55,000 frames kept (79.7%) |
| [4. Evaluate](Task04/README.md) | Three-tier protocol with a four-milestone success criterion | Accepts all 50 real episodes and rejects every synthetic failure |
| [5. Fine-tune](Task05/README.md) | OpenVLA-7B with LoRA and with all parameters, one epoch each | Same validation action error for both (0.053). LoRA peaks at 9.4 GB of GPU memory, full fine-tuning at 38.0 GB |

Low action error did not mean task success. On the 2 held-out episodes, both models reach all four milestones but score 0/2, because the predicted gripper command releases the basket within 1 to 2 frames of grasping it. These are offline scores on recorded frames; no simulated or real-robot rollouts were run. See [milestone scores](Task05/README.md#milestone-scores).

Trained weights: [LoRA adapter](https://huggingface.co/anjali209/openvla-7b-aloha-coffee-lora) and [full fine-tune](https://huggingface.co/anjali209/openvla-7b-aloha-coffee-full).

## Where to look

| Path | Contents |
|---|---|
| `Task01/` to `Task05/` | One folder per stage. Each README covers the method, results and limits |
| `Task0N/pipeline/` or `scripts/` | Code |
| `Task0N/reports/` | Measured output (JSON, CSV, figures) behind the numbers in the READMEs |
| `Task01/tests/` to `Task03/tests/` | Data integrity, labeler, alignment and synthetic-corruption tests |
| `Task03/configs/` | The three curation recipes |
| `Task03/artifacts/coffee_conservative/` | Curated tables and metadata, without the videos |
| `docs/` | Maintenance notes and the package inventory of the original environment |

## Setup

```bash
conda create -n openarm-task1 python=3.11 -y && conda activate openarm-task1
pip install -r requirements.txt
conda install -y ffmpeg -c conda-forge
```

Fine-tuning and the Task 4 completion detector need extra packages, listed as optional at the end of `requirements.txt`. The commands for each stage are in that stage's README.

Some scripts read the dataset cache, curated videos and checkpoints from `/data/akaush39/open_arm/`, which is not part of this repository. Change those paths near the top of each script, or use its command-line options where it has them, before running on another machine.
