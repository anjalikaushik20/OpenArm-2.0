"""Task 5 data path: curated LeRobotDataset -> VLA training batches.

This is the piece that makes Task 5 continuous with Tasks 1-3 rather than a fresh start. Three
things flow through from upstream and change what the model trains on:

  1. The dataset is the CURATED one (Task 3), not the raw one. That matters concretely: trimming
     removed ~20% of frames and shifted the action distribution (KS = 0.083 vs. raw). Action
     normalisation statistics are therefore computed on the curated set -- computing them on raw
     data and applying them to curated data would mis-scale every action bin.

  2. `quality.cam_left_wrist.blur_weight` (Task 1 finding #3, Task 3 annotation) becomes a
     PER-SAMPLE LOSS WEIGHT. This is the whole point of Task 1's "annotate, don't delete"
     decision: blur correlates with joint speed at r = -0.367, so *deleting* blurry frames would
     preferentially delete fast motion and bias the policy. Down-weighting instead keeps the
     frames and lets the loss decide, which is only possible because Task 3 wrote a soft weight
     column rather than dropping rows.

  3. `review.structural_z` (Task 3) can optionally exclude behaviourally anomalous episodes.
     Default OFF -- Task 3 flags these for human review, not removal, and silently dropping them
     here would contradict that.

Action representation follows OpenVLA's scheme: per-dimension q01/q99 normalisation to [-1, 1],
uniform discretisation into 256 bins, and mapping bin index onto the least-used tokens at the top
of the LLM vocabulary. That last step is why no vocabulary surgery is needed -- the action tokens
are existing token ids the base model almost never emits.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

TASK3 = Path("/home/asurite.ad.asu.edu/akaush39/OpenArm/Task03")
sys.path.insert(0, str(TASK3))

CURATED_ROOT = Path("/data/akaush39/open_arm/curated/coffee_conservative")
CURATED_REPO = "local/coffee_conservative"

N_ACTION_BINS = 256
ACTION_DIM = 14

# OpenVLA's prompt template. The model was pretrained with exactly this string; changing it at
# fine-tune time is a silent distribution shift on the text side.
PROMPT = "In: What action should the robot take to {instruction}?\nOut:"


def load_curated(root=CURATED_ROOT, repo=CURATED_REPO):
    from pipeline.compat import LeRobotDataset
    return LeRobotDataset(repo, root=root)


def compute_action_stats(ds, low_pct=1.0, high_pct=99.0):
    """Per-dimension q01/q99 over the CURATED action distribution.

    Percentiles, not min/max: a single outlier frame would otherwise compress every real action
    into a handful of bins. q01/q99 is what OpenVLA uses, and it means ~2% of actions clip -- an
    accepted trade for bin resolution where the mass actually is.
    """
    cols = [c for c in ds.hf_dataset.column_names if c.startswith("observation.images")]
    df = ds.hf_dataset.remove_columns(cols).to_pandas()
    A = np.stack(df["action"].to_numpy()).astype(np.float64)
    return {
        "q01": np.percentile(A, low_pct, axis=0).tolist(),
        "q99": np.percentile(A, high_pct, axis=0).tolist(),
        "mean": A.mean(0).tolist(),
        "std": A.std(0).tolist(),
        "n_frames": int(len(A)),
        "source": "curated (conservative recipe) -- NOT raw; trimming shifted this distribution",
    }


def discretize(actions, stats, n_bins=N_ACTION_BINS):
    """(..., 14) float actions -> (..., 14) int bin indices in [0, n_bins-1]."""
    q01 = np.asarray(stats["q01"])
    q99 = np.asarray(stats["q99"])
    x = 2.0 * (np.asarray(actions) - q01) / np.maximum(q99 - q01, 1e-8) - 1.0
    x = np.clip(x, -1.0, 1.0)
    return np.clip(((x + 1.0) / 2.0 * (n_bins - 1)).round().astype(np.int64), 0, n_bins - 1)


def undiscretize(bins, stats, n_bins=N_ACTION_BINS):
    """Inverse of `discretize`. Needed at eval time, and it is what the round-trip test checks."""
    q01 = np.asarray(stats["q01"])
    q99 = np.asarray(stats["q99"])
    x = np.asarray(bins).astype(np.float64) / (n_bins - 1) * 2.0 - 1.0
    return (x + 1.0) / 2.0 * (q99 - q01) + q01


def bins_to_token_ids(bins, vocab_size, n_bins=N_ACTION_BINS):
    """Map bin index -> token id at the top of the vocabulary.

    OpenVLA overwrites the least-used tokens rather than extending the embedding matrix, so the
    action head is 'free': no new parameters, no resize, and the base model rarely emits these
    ids naturally so there is little to unlearn.
    """
    return vocab_size - n_bins + np.asarray(bins)


def token_ids_to_bins(token_ids, vocab_size, n_bins=N_ACTION_BINS):
    return np.asarray(token_ids) - (vocab_size - n_bins)


class CuratedVLADataset(Dataset):
    """Emits (image, prompt, action_token_ids, loss_weight) per frame.

    camera: which stream the VLA sees. This is the egocentric design decision -- OpenVLA is
    pretrained overwhelmingly on THIRD-PERSON data (Open X-Embodiment), so feeding it a wrist
    view is an input-distribution shift on top of the usual task shift. Exposed as a parameter
    precisely because it is the thing worth ablating, not a detail to hardcode.
    """

    def __init__(self, ds, stats, processor=None, camera="cam_left_wrist",
                 instruction=None, use_quality_weights=True,
                 exclude_structural_z=None, vocab_size=32000, episodes=None):
        self.ds = ds
        self.stats = stats
        self.processor = processor
        self.camera_key = f"observation.images.{camera}"
        if self.camera_key not in ds.features:
            avail = [k for k in ds.features if k.startswith("observation.images")]
            raise KeyError(f"{self.camera_key} not in curated dataset; available: {avail}")
        self.instruction = instruction
        self.use_quality_weights = use_quality_weights
        self.vocab_size = vocab_size

        self.blur_key = f"quality.{camera}.blur_weight"
        self.has_blur = self.blur_key in ds.features

        # `episodes`: restrict to these episode indices. Held-out splits MUST be taken at the
        # EPISODE level, never by shuffling frames -- consecutive frames of one demonstration are
        # near-duplicates (Task 1 measured 65-75% of frames as visually near-static), so a
        # random frame split leaks almost every validation frame into training and produces a
        # val curve that tracks train no matter how badly the model generalises.
        self.indices = list(range(len(ds)))
        if episodes is not None:
            wanted = set(int(e) for e in episodes)
            # Read episode_index from the PARQUET, not via ds[i]. Indexing the LeRobotDataset
            # decodes a video frame for every camera on every call, so filtering 43,837 rows that
            # way costs ~8 minutes of pure video decode to read an integer column -- paid twice
            # (train + val) on every run. The parquet column is the same data, and free.
            ep_col = np.asarray(ds.hf_dataset["episode_index"])
            self.indices = [i for i in self.indices if int(ep_col[i]) in wanted]

        if exclude_structural_z is not None and "review.structural_z" in ds.features:
            keep = []
            for i in self.indices:
                if float(ds[i]["review.structural_z"]) <= exclude_structural_z:
                    keep.append(i)
            self.indices = keep

    def __len__(self):
        return len(self.indices)

    @staticmethod
    def _to_pil(img):
        """LeRobot yields CHW float32 in [0,1]; OpenVLA's Prismatic processor expects PIL RGB.

        This conversion IS the "preprocess the wrist stream for VLA fine-tuning" step, and it is
        where silent damage happens if done carelessly:
          * CHW -> HWC. Passing CHW through would be interpreted as a 3-pixel-tall image.
          * [0,1] float -> [0,255] uint8, rounded. Casting without scaling floors everything to 0
            (a black image) -- a failure that trains without erroring.
          * NO resize or normalisation here on purpose. The processor applies OpenVLA's own
            resize + ImageNet/SigLIP normalisation; doing it twice would double-normalise and
            move the input off the pretrained distribution, which is exactly the kind of silent
            egocentric-input mismatch Task 5 asks about.
        """
        from PIL import Image
        arr = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
        if arr.ndim == 3 and arr.shape[0] in (1, 3):        # CHW -> HWC
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 + 1e-6 else arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")

    def __getitem__(self, i):
        item = self.ds[self.indices[i]]
        img = self._to_pil(item[self.camera_key])       # PIL RGB, unnormalised
        action = item["action"].numpy()
        bins = discretize(action, self.stats)
        token_ids = bins_to_token_ids(bins, self.vocab_size)

        instr = self.instruction or item.get("task", "complete the task")
        weight = 1.0
        if self.use_quality_weights and self.has_blur:
            # Task 1 finding #3 -> Task 3 column -> loss weight here. Frames the audit judged
            # low-quality contribute less gradient, but are NOT removed, so the fast-motion
            # frames blur correlates with stay in the training distribution.
            weight = float(item[self.blur_key])

        return {
            "image": img,   # PIL RGB
            "instruction": instr,
            "action_token_ids": torch.as_tensor(token_ids, dtype=torch.long),
            "action": torch.as_tensor(action, dtype=torch.float32),
            "loss_weight": torch.tensor(weight, dtype=torch.float32),
        }


def build_collate(processor, tokenizer, vocab_size=32000):
    """Build the (image, prompt, action-token) batch the model trains on.

    Labels mask the prompt with -100 so loss is computed ONLY over action tokens -- the model is
    not rewarded for reproducing the instruction text it was given.
    """
    def collate(batch):
        prompts = [PROMPT.format(instruction=b["instruction"]) for b in batch]
        images = [b["image"] for b in batch]          # PIL RGB (see CuratedVLADataset._to_pil)

        enc = processor(text=prompts, images=images, return_tensors="pt", padding=True)
        act = torch.stack([b["action_token_ids"] for b in batch])          # (B, 14)
        input_ids = torch.cat([enc["input_ids"], act], dim=1)
        attn = torch.cat([enc["attention_mask"], torch.ones_like(act)], dim=1)

        labels = input_ids.clone()
        labels[:, : enc["input_ids"].shape[1]] = -100                      # mask the prompt
        if tokenizer.pad_token_id is not None:
            labels[input_ids == tokenizer.pad_token_id] = -100

        out = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
        out.update(
            input_ids=input_ids,
            attention_mask=attn,
            labels=labels,
            loss_weight=torch.stack([b["loss_weight"] for b in batch]),
            action=torch.stack([b["action"] for b in batch]),
        )
        return out

    return collate
