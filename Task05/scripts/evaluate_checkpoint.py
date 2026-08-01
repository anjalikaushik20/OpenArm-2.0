"""Action-MAE diagnostics — NOT part of the evaluation criterion.

Action MAE was REMOVED from Task 4's evaluation protocol, and this script is the evidence for why,
kept runnable so the claim can be re-checked rather than taken on trust. The replacement criterion
is milestone success (`evaluate_milestones.py`); MAE survives elsewhere only as a training-time
checkpoint selector inside `finetune_full.py`, which is a different job from evaluation.

The decisive finding produced here: predict-previous-frame scores 0.00198 against the policy's
0.052, i.e. a degenerate baseline beats the trained model 26x. A metric that a constant-velocity
guess wins cannot serve as evidence a policy learned control.

Reports what a single pooled MAE hides:
  * per-JOINT MAE (14 dims with spans differing ~3.5x -- a pooled mean is dominated by the
    wide-range joints and says nothing about the narrow ones)
  * the GRIPPER dims separately (2 of 14, but they carry the open/close decision that determines
    task outcome; averaging them into 14 joints drowns the one bit that matters)
  * BASELINES, without which an MAE is uninterpretable:
      - quantisation floor: the best any model could score given 256 bins
      - predict train-set mean: the mode-collapse score
      - predict PREVIOUS frame's action: at 50 fps this is near-trivially strong, and any policy
        that cannot beat it has not demonstrated it learned control
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from vla_data import (  # noqa: E402
    CuratedVLADataset, build_collate, compute_action_stats, discretize, load_curated,
    token_ids_to_bins, undiscretize,
)
from finetune_vla import _patch_transformers_for_openvla  # noqa: E402

REPORTS = ROOT / "reports"
JOINTS = [f"{s}_{j}" for s in ("left", "right")
          for j in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper")]
GRIPPER_IDX = [6, 13]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="/data/akaush39/open_arm/checkpoints/lora_cam_left_wrist_s0/best")
    p.add_argument("--base-model", default="openvla/openvla-7b")
    p.add_argument("--camera", default="cam_left_wrist")
    p.add_argument("--val-episodes", type=int, nargs="*", default=[8, 9])
    p.add_argument("--max-batches", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--out", default=None)
    return p.parse_args()


def baselines(A_val, ep_val, A_train, stats):
    """Reference points. Without these an MAE is a number with no scale."""
    quant = float(np.abs(undiscretize(discretize(A_val, stats), stats) - A_val).mean())
    mean_pred = float(np.abs(A_val - A_train.mean(0)).mean())
    prev = A_val.copy()
    for e in np.unique(ep_val):
        m = ep_val == e
        seg = A_val[m].copy()
        seg[1:] = seg[:-1]          # shift by one frame within the episode
        prev[m] = seg
    persistence = float(np.abs(A_val - prev).mean())
    per_joint_persist = np.abs(A_val - prev).mean(0)
    return {"quantisation_floor": quant, "predict_train_mean": mean_pred,
            "predict_previous_frame": persistence,
            "predict_previous_frame_per_joint": {JOINTS[i]: float(per_joint_persist[i]) for i in range(14)}}


def main():
    args = parse_args()
    ckpt = Path(args.checkpoint)
    stats = json.loads((ckpt / "action_stats.json").read_text()) if (ckpt / "action_stats.json").exists() else None

    ds = load_curated()
    if stats is None:
        stats = compute_action_stats(ds)
        print("[warn] checkpoint has no action_stats.json -- recomputed. A checkpoint without its "
              "normalisation stats is strictly not decodable; this fallback can silently mis-scale.")

    cols = [c for c in ds.hf_dataset.column_names if c.startswith("observation.images")]
    df = ds.hf_dataset.remove_columns(cols).to_pandas()
    A = np.stack(df["action"].to_numpy()).astype(float)
    ep = df["episode_index"].to_numpy()
    val_m = np.isin(ep, args.val_episodes)

    base = baselines(A[val_m], ep[val_m], A[~val_m], stats)
    print("[baselines] quantisation floor %.5f | predict-mean %.5f | predict-previous %.5f"
          % (base["quantisation_floor"], base["predict_train_mean"], base["predict_previous_frame"]))

    from transformers import AutoModelForVision2Seq, AutoProcessor
    _patch_transformers_for_openvla()
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.base_model, dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True, attn_implementation="eager",
        device_map="balanced" if torch.cuda.device_count() > 1 else None)
    if (ckpt / "adapter_config.json").exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ckpt)
        print(f"[model] base + LoRA adapter from {ckpt}")
    else:
        model = AutoModelForVision2Seq.from_pretrained(
            ckpt, dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True,
            attn_implementation="eager",
            device_map="balanced" if torch.cuda.device_count() > 1 else None)
        print(f"[model] full weights from {ckpt}")
    model.eval()

    tok = getattr(processor, "tokenizer", processor)
    vocab = len(tok)
    va = CuratedVLADataset(ds, stats, camera=args.camera, vocab_size=vocab,
                           episodes=args.val_episodes, use_quality_weights=False)
    n_eval = args.max_batches * args.batch_size
    stride = max(1, len(va) // n_eval)
    sub = torch.utils.data.Subset(va, list(range(0, len(va), stride))[:n_eval])
    loader = torch.utils.data.DataLoader(sub, batch_size=args.batch_size, shuffle=False,
                                         collate_fn=build_collate(processor, tok, vocab), num_workers=0)
    in_dev = next(model.parameters()).device

    preds, gts = [], []
    with torch.no_grad():
        for b in loader:
            b.pop("loss_weight"); gt = b.pop("action")
            b = {k: (v.to(in_dev, dtype=torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point()
                     else v.to(in_dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            out = model(**b)
            T = b["labels"].shape[1]
            logits = out.logits[:, -T:][:, :-1]
            pb = token_ids_to_bins(logits[:, -14:].argmax(-1).float().cpu().numpy(), vocab)
            preds.append(undiscretize(np.clip(pb, 0, 255), stats)); gts.append(gt.numpy())
    P, G = np.concatenate(preds), np.concatenate(gts)
    err = np.abs(P - G)

    overall = float(err.mean())
    per_joint = {JOINTS[i]: float(err[:, i].mean()) for i in range(14)}
    gripper = float(err[:, GRIPPER_IDX].mean())
    arm = float(np.delete(err, GRIPPER_IDX, axis=1).mean())

    print(f"\n[model] pooled MAE {overall:.5f} over {len(P)} val frames")
    print(f"  arm joints (12)  {arm:.5f}   |   grippers (2)  {gripper:.5f}")
    print("  per joint:")
    for j, v in sorted(per_joint.items(), key=lambda kv: -kv[1]):
        print(f"    {j:22s} {v:.5f}   (persistence baseline {base['predict_previous_frame_per_joint'][j]:.5f})")
    print(f"\n  vs quantisation floor : {overall/base['quantisation_floor']:.1f}x worse")
    print(f"  vs predict-previous   : {overall/base['predict_previous_frame']:.1f}x worse  <-- the one that matters")
    print(f"  vs predict-mean       : {overall/base['predict_train_mean']:.2f}x  (<1 = beats mode collapse)")

    out = {"checkpoint": str(ckpt), "camera": args.camera, "val_episodes": args.val_episodes,
           "n_val_frames_scored": int(len(P)),
           "model": {"pooled_mae": overall, "arm_joints_mae": arm, "gripper_mae": gripper,
                     "per_joint_mae": per_joint},
           "baselines": base,
           "ratios": {"vs_quantisation_floor": overall / base["quantisation_floor"],
                      "vs_predict_previous_frame": overall / base["predict_previous_frame"],
                      "vs_predict_train_mean": overall / base["predict_train_mean"]},
           "interpretation": "A pooled action MAE is uninterpretable without these baselines. The "
                             "decisive one is predict-previous-frame: at 50 fps consecutive actions "
                             "barely differ, so temporal persistence is a very strong predictor. A "
                             "policy that does not beat it has not demonstrated it learned control "
                             "from vision -- it has demonstrated that the metric is easy."}
    dest = Path(args.out) if args.out else REPORTS / f"eval_{ckpt.parent.name}_{ckpt.name}.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"[done] wrote {dest}")


if __name__ == "__main__":
    main()
