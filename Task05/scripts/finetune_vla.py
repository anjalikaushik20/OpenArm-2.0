"""Task 5 — LoRA fine-tune a pre-trained VLA on the curated OpenArm dataset.

    python scripts/finetune_vla.py --steps 60 --batch-size 4 --camera cam_left_wrist

Design decisions this script encodes (the substance of Task 5):

DATA FORMAT. A VLA consumes (image, language instruction, action) triples. Actions are not
regressed -- they are emitted as *text tokens*. Each of the 14 joint targets is normalised by the
curated set's q01/q99, discretised into 256 bins, and mapped onto the least-used ids at the top of
the LLM vocabulary. Consequence: no new parameters and no embedding resize, and loss is plain
cross-entropy over 14 tokens.

KEY HYPERPARAMETERS, and why these values:
  * LoRA r=32, alpha=64 -- the standard OpenVLA fine-tune setting; alpha=2r keeps the effective
    update scale at ~1 so the base LR transfers.
  * lr 2e-4 constant, no warmup decay -- LoRA tolerates a LR ~10x higher than full fine-tuning
    because only the adapters move.
  * bf16 on H100. fp16 underflows the action-token logits, which sit in the tail of a 32k
    softmax.
  * Target modules = all attention + MLP projections. Restricting LoRA to attention is common for
    text tasks but under-fits action heads, which need the MLP to remap visual features.
  * batch 4-8 per H100 at 224x224. The real limit is image tokens, not action tokens.
  * FROZEN vision encoder by default -- with 10 episodes there is not enough data to move it
    without catastrophic forgetting of the visual prior, which is the main thing being borrowed.

WHAT MAKES THIS DIFFERENT from a generic fine-tune script: it consumes Task 3's curated dataset
*and its annotation columns*. Blur weight becomes a per-sample loss weight, so Task 1's decision
to annotate-rather-than-delete has a concrete downstream effect. See vla_data.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from vla_data import (  # noqa: E402
    CuratedVLADataset, build_collate, compute_action_stats, load_curated,
    undiscretize, token_ids_to_bins,
)

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openvla/openvla-7b")
    p.add_argument("--fallback-model", default="HuggingFaceTB/SmolVLM-256M-Instruct",
                   help="Used if --model is unavailable. Reported explicitly in the output "
                        "JSON -- a smaller backbone validates the data path and training loop, "
                        "it does not reproduce OpenVLA's numbers.")
    p.add_argument("--camera", default="cam_left_wrist")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--no-quality-weights", action="store_true",
                   help="Ablation: ignore Task 3's blur_weight column.")
    p.add_argument("--freeze-vision", action="store_true", default=True)
    p.add_argument("--out", default=None)
    return p.parse_args()


def _patch_transformers_for_openvla():
    """OpenVLA's remote code targets transformers==4.40.1 and reads private flags
    (`_supports_sdpa`, `_supports_flash_attn_2`) that newer transformers removed, so loading it
    on 4.57 dies with a bare AttributeError. Re-adding the defaults is enough.

    This is the dependency conflict `requirements.txt` warns about, made concrete: OpenVLA pins
    an old transformers, lerobot pins a recent huggingface-hub, and naively `pip install`ing the
    VLA stack into the Task 1-3 environment breaks lerobot's dataset loader. The shim is the
    minimal alternative to maintaining two environments; the version banner OpenVLA prints on
    load is left visible rather than suppressed, because a silenced compatibility warning is how
    an inference-time regression goes unnoticed.
    """
    from transformers.modeling_utils import PreTrainedModel
    for attr, val in (("_supports_sdpa", True), ("_supports_flash_attn_2", False)):
        if not hasattr(PreTrainedModel, attr):
            setattr(PreTrainedModel, attr, val)


def load_model(model_id, fallback_id):
    from transformers import AutoModelForVision2Seq, AutoProcessor
    _patch_transformers_for_openvla()
    for mid in (model_id, fallback_id):
        try:
            proc = AutoProcessor.from_pretrained(mid, trust_remote_code=True)
            model = AutoModelForVision2Seq.from_pretrained(
                mid, dtype=torch.bfloat16, trust_remote_code=True,
                low_cpu_mem_usage=True, attn_implementation="eager",
            )
            return model, proc, mid
        except Exception as e:
            print(f"[load] {mid} unavailable: {type(e).__name__}: {str(e)[:160]}")
    raise RuntimeError("no model could be loaded")


def main():
    args = parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()

    ds = load_curated()
    stats = compute_action_stats(ds)
    print(f"[data] curated: {ds.num_frames} frames / {ds.num_episodes} episodes")

    model, processor, model_id = load_model(args.model, args.fallback_model)
    tok = getattr(processor, "tokenizer", processor)
    vocab = len(tok)
    print(f"[model] {model_id} | vocab={vocab} | params={sum(p.numel() for p in model.parameters())/1e9:.2f}B")

    from peft import LoraConfig, get_peft_model
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[lora] trainable {trainable/1e6:.1f}M / {total/1e9:.2f}B ({100*trainable/total:.3f}%)")

    if args.freeze_vision:
        n_frozen = 0
        for name, p in model.named_parameters():
            if any(k in name.lower() for k in ("vision", "visual", "image_encoder")):
                p.requires_grad = False
                n_frozen += 1
        print(f"[lora] froze {n_frozen} vision-tower tensors (10 episodes cannot move a visual prior safely)")

    model.to(dev)

    train = CuratedVLADataset(
        ds, stats, camera=args.camera,
        use_quality_weights=not args.no_quality_weights, vocab_size=vocab,
    )
    collate = build_collate(processor, tok, vocab_size=vocab)
    loader = torch.utils.data.DataLoader(
        train, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        num_workers=0,   # see finetune_full.py: >0 hits a LeRobot video-decoder fork race
    )
    print(f"[data] camera={args.camera} | quality_weights={not args.no_quality_weights} | n={len(train)}")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()

    log, step = [], 0
    it = iter(loader)
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)

        w = batch.pop("loss_weight").to(dev)
        gt_action = batch.pop("action")
        # pixel_values comes out of the processor as float32; the model is bf16. Casting only the
        # floating-point image tensor (never input_ids/labels, which must stay integral).
        batch = {
            k: (v.to(dev, dtype=torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point()
                else v.to(dev) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }

        out = model(**batch)

        # OpenVLA's Prismatic backbone SPLICES image patch embeddings into the sequence, so
        # out.logits is longer than input_ids (e.g. 294 vs 38 -- 256 patch tokens). Naively doing
        # logits[:, :-1] vs labels[:, 1:] compares text predictions against image positions and
        # raises a shape error; if the lengths ever happened to match it would silently train on
        # garbage. Aligning from the RIGHT is correct regardless of how many patch tokens the
        # backbone inserts, because the action tokens are always the final 14 positions.
        T = batch["labels"].shape[1]
        logits = out.logits[:, -T:][:, :-1]
        labels = batch["labels"][:, 1:]

        # Per-sample loss so Task 3's blur weight can scale it. reduction="none" then a
        # weighted mean -- a plain model(**batch).loss would average over the batch and make the
        # quality column unusable, which is the whole reason it exists.
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            labels.reshape(-1), ignore_index=-100, reduction="none",
        ).view(labels.shape)
        valid = (labels != -100).float()
        per_sample = (ce * valid).sum(1) / valid.sum(1).clamp(min=1)
        loss = (per_sample * w).sum() / w.sum().clamp(min=1e-6)

        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)

        # decoded-action error in the ORIGINAL action space -- cross-entropy on tokens is not
        # interpretable as control error, so report both.
        with torch.no_grad():
            pred_bins = token_ids_to_bins(
                logits[:, -14:].argmax(-1).float().cpu().numpy(), vocab)
            pred = undiscretize(np.clip(pred_bins, 0, 255), stats)
            mae = float(np.abs(pred - gt_action.numpy()).mean())

        log.append({"step": step, "loss": float(loss.detach()), "action_mae": mae,
                    "mean_quality_weight": float(w.mean())})
        if step % 10 == 0 or step == args.steps - 1:
            print(f"  step {step:3d} | loss {float(loss):.4f} | action MAE {mae:.4f} | w̄ {float(w.mean()):.3f}")
        step += 1

    # window must not overlap on short runs, or "first" and "last" are the same numbers and the
    # reported improvement is a meaningless 0.0%
    w = max(1, min(10, len(log) // 4))
    first = float(np.mean([r["loss"] for r in log[:w]]))
    last = float(np.mean([r["loss"] for r in log[-w:]]))
    result = {
        "model_id": model_id,
        "used_fallback_model": model_id != args.model,
        "camera": args.camera,
        "quality_weights_enabled": not args.no_quality_weights,
        "steps": args.steps, "batch_size": args.batch_size, "lr": args.lr,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha},
        "trainable_params_M": trainable / 1e6,
        "loss_first": first, "loss_last": last,
        "loss_reduction_pct": 100 * (first - last) / first if first else None,
        "window": w,
        "action_mae_first": float(np.mean([r["action_mae"] for r in log[:w]])),
        "action_mae_last": float(np.mean([r["action_mae"] for r in log[-w:]])),
        "wall_time_s": time.time() - t_start,
        "action_stats_source": stats["source"],
        "log": log,
    }
    out = Path(args.out) if args.out else REPORTS / f"finetune_{args.camera}{'_noqw' if args.no_quality_weights else ''}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"\n[done] loss {first:.4f} -> {last:.4f} ({result['loss_reduction_pct']:.1f}% down) | "
          f"action MAE {result['action_mae_first']:.4f} -> {result['action_mae_last']:.4f}")
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
