"""Task 5 — FULL-PARAMETER fine-tune of OpenVLA-7B, sharded across H100s, with held-out eval.

    python scripts/finetune_full.py --mode full --epochs 3
    python scripts/finetune_full.py --mode lora --epochs 3     # matched-budget comparison

Two things distinguish this from `finetune_vla.py`:

1. FULL fine-tune -- every one of the 7.54B parameters updates, not 1% LoRA adapters. That does
   not fit one 94GB H100 with AdamW:

       bf16 params 15.1 + bf16 grads 15.1 + AdamW fp32 m,v 60.3 + fp32 master 30.2 = 120.6 GB

   so the model is sharded across GPUs with `device_map`, and gradient checkpointing trades
   recompute for activation memory. Sharded over 2 GPUs that is ~60 GB/GPU, which fits.

2. HELD-OUT EVALUATION, split by EPISODE. The earlier LoRA runs reported training loss only,
   which on 120 steps mostly measures memorisation speed. With 8 train / 2 val episodes the
   val curve can actually show the thing worth knowing here: whether updating 7.54B parameters
   on ~6.7k frames overfits relative to updating 80M.

The expected result is that full FT overfits and LoRA matches or beats it on val -- the standard
tiny-data outcome. Whether that holds is measured below, not assumed.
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
    token_ids_to_bins, undiscretize,
)
from finetune_vla import _patch_transformers_for_openvla  # noqa: E402

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openvla/openvla-7b")
    p.add_argument("--mode", choices=["full", "lora"], default="full")
    p.add_argument("--camera", default="cam_left_wrist")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max-steps", type=int, default=None, help="hard cap, overrides --epochs")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=None, help="default: 2e-5 full, 2e-4 lora")
    p.add_argument("--val-episodes", type=int, nargs="*", default=[8, 9])
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=25)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--no-quality-weights", action="store_true")
    p.add_argument("--seed", type=int, default=0,
                   help="Controls DataLoader shuffle order. Replicates across seeds are the\n"
                        "only way to tell a real full-vs-LoRA gap from batch-order noise.")
    p.add_argument("--save-dir", default="/data/akaush39/open_arm/checkpoints",
                   help="Where trained weights go. Checkpoints live on /data, not the repo: a "
                        "full-FT checkpoint is ~15GB of bf16.")
    p.add_argument("--no-save", action="store_true",
                   help="Metrics-only run (the earlier behaviour). Off by default now -- reporting "
                        "a 'best checkpoint' and then discarding it is not a real result.")
    p.add_argument("--select-on", choices=["val_action_mae", "val_loss"], default="val_action_mae",
                   help="Metric for best-checkpoint selection. Defaults to action MAE, not "
                        "cross-entropy: the two disagree about when to stop (CE rises after ~step "
                        "50 while decoded-action error keeps improving), and it is the decoded "
                        "action that a robot actually executes.")
    p.add_argument("--save-every", type=int, default=1000,
                   help="Snapshot a checkpoint AND flush the metrics JSON every N steps. Periodic "
                        "snapshots are not the same as best-checkpoint saving: they make a long "
                        "run recoverable and let you compare step-1000 vs step-5000 behaviour "
                        "after the fact, rather than only keeping the argmin.")
    p.add_argument("--out", default=None)
    return p.parse_args()


def save_checkpoint(model, processor, path, tag, meta):
    """Save weights + the action-normalisation stats needed to decode them.

    The stats are NOT optional extra metadata: action tokens are bin indices, and turning a bin
    back into a joint target requires the exact q01/q99 the model was trained against. A
    checkpoint saved without them is undecodable -- the weights alone are not a usable policy.
    """
    import json as _json
    from pathlib import Path as _P
    d = _P(path) / tag
    d.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(d)              # PEFT -> adapter only (~MBs); full -> full weights
    try:
        processor.save_pretrained(d)
    except Exception as e:
        print(f"  [save] processor not saved ({type(e).__name__}); model weights are saved")
    (d / "action_stats.json").write_text(_json.dumps(meta["action_stats"], indent=2))
    (d / "checkpoint_info.json").write_text(_json.dumps(
        {k: v for k, v in meta.items() if k != "action_stats"}, indent=2, default=str))
    return str(d)


def load_sharded(model_id, n_gpus):
    """device_map='balanced' spreads layers across the visible GPUs (naive model parallelism).

    FSDP would give better throughput, but OpenVLA loads via trust_remote_code with a custom
    module tree, and FSDP's auto-wrap needs to reason about that tree; naive MP is the
    lower-risk way to get a genuine full-parameter fine-tune onto two cards. The cost is
    pipeline bubbles (one GPU active at a time), not correctness.
    """
    from transformers import AutoModelForVision2Seq, AutoProcessor
    _patch_transformers_for_openvla()
    proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    kw = dict(dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True,
              attn_implementation="eager")
    if n_gpus > 1:
        kw["device_map"] = "balanced"
    model = AutoModelForVision2Seq.from_pretrained(model_id, **kw)
    if n_gpus == 1:
        model = model.to("cuda")
    return model, proc


@torch.no_grad()
def evaluate(model, loader, stats, vocab, n_batches, in_dev):
    model.eval()
    losses, maes = [], []
    for bi, batch in enumerate(loader):
        if bi >= n_batches:
            break
        batch.pop("loss_weight")
        gt = batch.pop("action")
        batch = {k: (v.to(in_dev, dtype=torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point()
                     else v.to(in_dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = model(**batch)
        T = batch["labels"].shape[1]
        logits = out.logits[:, -T:][:, :-1]
        labels = batch["labels"][:, 1:].to(out.logits.device)
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1),
            ignore_index=-100, reduction="none").view(labels.shape)
        valid = (labels != -100).float()
        # UNWEIGHTED on validation, always: quality weights are a training-time decision, and
        # weighting the val metric too would make runs with different weighting incomparable.
        losses.append(float(((ce * valid).sum(1) / valid.sum(1).clamp(min=1)).mean()))
        pred_bins = token_ids_to_bins(logits[:, -14:].argmax(-1).float().cpu().numpy(), vocab)
        maes.append(float(np.abs(undiscretize(np.clip(pred_bins, 0, 255), stats) - gt.numpy()).mean()))
    model.train()
    return float(np.mean(losses)), float(np.mean(maes))


def main():
    args = parse_args()
    lr = args.lr if args.lr is not None else (2e-5 if args.mode == "full" else 2e-4)
    n_gpus = torch.cuda.device_count()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()

    ds = load_curated()
    stats = compute_action_stats(ds)
    # parquet column, not ds[i] -- see vla_data.py: indexing the dataset decodes video
    all_eps = sorted(set(int(e) for e in np.asarray(ds.hf_dataset["episode_index"])))
    val_eps = [e for e in args.val_episodes if e in all_eps]
    train_eps = [e for e in all_eps if e not in val_eps]
    print(f"[data] {ds.num_frames} frames | train episodes {train_eps} | val episodes {val_eps}")

    model, processor = load_sharded(args.model, n_gpus)
    tok = getattr(processor, "tokenizer", processor)
    vocab = len(tok)
    total_params = sum(p.numel() for p in model.parameters())

    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    else:
        for p in model.parameters():
            p.requires_grad = True          # FULL: nothing frozen, including the vision tower

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            # Gradient checkpointing + a frozen base (LoRA) severs the autograd graph: the inputs
            # to each checkpointed block do not require grad, so backward dies with "element 0 of
            # tensors does not require grad". enable_input_require_grads() makes the embedding
            # output require grad, reconnecting the graph through the checkpoint boundary.
            # Needed for LoRA; harmless for full FT, where everything already requires grad.
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            elif hasattr(model, "get_input_embeddings"):
                model.get_input_embeddings().register_forward_hook(
                    lambda m, inp, out: out.requires_grad_(True))
            print("[mem] gradient checkpointing ON (+ input grads enabled)")
        except Exception as e:
            print(f"[mem] gradient checkpointing unavailable: {type(e).__name__}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] {args.model} | mode={args.mode} | trainable {trainable/1e9:.2f}B / "
          f"{total_params/1e9:.2f}B ({100*trainable/total_params:.2f}%) | gpus={n_gpus} | lr={lr}")

    collate = build_collate(processor, tok, vocab_size=vocab)
    mk = lambda eps: CuratedVLADataset(ds, stats, camera=args.camera, vocab_size=vocab,
                                       use_quality_weights=not args.no_quality_weights, episodes=eps)
    tr_ds, va_ds = mk(train_eps), mk(val_eps)
    # num_workers=0 is DELIBERATE, not an oversight. LeRobotDataset caches a video decoder whose
    # internal state does not survive DataLoader fork: with num_workers=2 this dies partway
    # through training with "Could not push packet to decoder: Invalid data found when processing
    # input" -- a corrupt-looking error that is really a worker race, since the same frames read
    # back fine single-threaded (300/300 random accesses OK on both torchcodec and pyav).
    # multiprocessing_context="spawn" does not help either (the dataset holds unpicklable
    # handles, so it fails at batch 0). The cost here is negligible: data loading runs at ~0.06 s
    # per batch versus a far slower GPU step, so decode is nowhere near the bottleneck.
    tr = torch.utils.data.DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                                     collate_fn=collate, num_workers=0, drop_last=True)
    # Validation is scored on ONE fixed, evenly-spread subset of the val episodes.
    #   * Not the first N batches (shuffle=False): that would always score the opening frames of
    #     the first val episode -- only the reach phase -- while looking like a real validation
    #     number, missing grasp/transport/release entirely.
    #   * Not shuffle=True either: a DataLoader generator advances between iterations, so each
    #     eval call would draw a DIFFERENT subset and the val curve would carry sampling noise
    #     that looks like real movement.
    # A fixed stride-sampled Subset covers every phase of both val episodes, is identical at
    # every eval step, and is identical across the full-FT and LoRA runs being compared.
    n_eval = args.eval_batches * args.batch_size
    stride = max(1, len(va_ds) // n_eval)
    eval_idx = list(range(0, len(va_ds), stride))[:n_eval]
    va = torch.utils.data.DataLoader(torch.utils.data.Subset(va_ds, eval_idx),
                                     batch_size=args.batch_size, shuffle=False,
                                     collate_fn=collate, num_workers=0)
    print(f"[eval] fixed val subset: {len(eval_idx)} frames, stride {stride} over {len(va_ds)}")
    print(f"[data] train {len(tr_ds)} frames / val {len(va_ds)} frames")

    steps = args.max_steps or int(args.epochs * len(tr) / args.grad_accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                            weight_decay=0.0, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.03)
    in_dev = next(model.parameters()).device
    model.train()

    ckpt_root = f"{args.save_dir}/{args.mode}_{args.camera}_s{args.seed}"
    if not args.no_save:
        print(f"[save] checkpoints -> {ckpt_root}")
    log, best = [], {"val_loss": float("inf"), "val_action_mae": float("inf")}
    out_path = Path(args.out) if args.out else REPORTS / f"fullft_{args.mode}_{args.camera}_s{args.seed}.json"
    snapshots = []

    def flush_results(status, step_now, final_path=None):
        """Write the metrics JSON as the run progresses, not only at the end. A 5,250-step run
        that dies at step 4,000 should still leave every measurement it earned on disk."""
        peak_now = max(torch.cuda.max_memory_allocated(i) for i in range(n_gpus)) / 1e9
        out_path.write_text(json.dumps({
            "status": status, "steps_completed": step_now, "steps_planned": steps,
            "mode": args.mode, "model": args.model, "camera": args.camera, "seed": args.seed,
            "trainable_params_B": trainable / 1e9, "total_params_B": total_params / 1e9,
            "trainable_pct": 100 * trainable / total_params,
            "lr": lr, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
            "effective_batch": args.batch_size * args.grad_accum,
            "train_episodes": train_eps, "val_episodes": val_eps,
            "train_frames": len(tr_ds), "val_frames": len(va_ds),
            "epochs_completed": step_now * args.batch_size * args.grad_accum / max(len(tr_ds), 1),
            "n_gpus": n_gpus, "peak_gpu_mem_GB": peak_now,
            "quality_weights": not args.no_quality_weights, "select_on": args.select_on,
            "best": best, "final": log[-1] if log else None,
            "checkpoint_best": None if args.no_save else f"{ckpt_root}/best",
            "checkpoint_final": final_path,
            "periodic_snapshots": snapshots,
            "wall_time_s": time.time() - t0, "log": log,
        }, indent=2, default=str))
    step, micro = 0, 0
    it = iter(tr)
    while step < steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(tr); batch = next(it)

        w = batch.pop("loss_weight").to(in_dev)
        batch.pop("action")
        batch = {k: (v.to(in_dev, dtype=torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point()
                     else v.to(in_dev) if torch.is_tensor(v) else v) for k, v in batch.items()}

        out = model(**batch)
        T = batch["labels"].shape[1]
        logits = out.logits[:, -T:][:, :-1]
        labels = batch["labels"][:, 1:].to(out.logits.device)
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1),
            ignore_index=-100, reduction="none").view(labels.shape)
        valid = (labels != -100).float()
        per_sample = (ce * valid).sum(1) / valid.sum(1).clamp(min=1)
        w = w.to(per_sample.device)
        loss = (per_sample * w).sum() / w.sum().clamp(min=1e-6) / args.grad_accum
        loss.backward()
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1

            if step % args.eval_every == 0 or step == steps:
                vl, vm = evaluate(model, va, stats, vocab, args.eval_batches, in_dev)
                tl = float(loss.detach()) * args.grad_accum
                log.append({"step": step, "train_loss": tl, "val_loss": vl, "val_action_mae": vm,
                            "lr": sched.get_last_lr()[0]})
                cur = vm if args.select_on == "val_action_mae" else vl
                flag = ""
                if cur < best.get(args.select_on, float("inf")):
                    best = {"step": step, "val_loss": vl, "val_action_mae": vm}
                    flag = "  <-- best"
                    # SAVE the best checkpoint when it happens, not at the end. The earlier
                    # version tracked "best @ step 50" and then kept training to step 300 with no
                    # save, so the checkpoint whose number got reported no longer existed by the
                    # time the run finished.
                    if not args.no_save:
                        p_ = save_checkpoint(model, processor, ckpt_root, "best", {
                            "selected_on": args.select_on, "step": step, "val_loss": vl,
                            "val_action_mae": vm, "mode": args.mode, "seed": args.seed,
                            "camera": args.camera, "base_model": args.model,
                            "action_stats": stats})
                        flag += f"  [saved -> {p_}]"
                print(f"  step {step:4d}/{steps} | train {tl:.4f} | VAL loss {vl:.4f} | "
                      f"VAL MAE {vm:.4f}{flag}")

            if args.save_every and step % args.save_every == 0:
                snap = None
                if not args.no_save:
                    snap = save_checkpoint(model, processor, ckpt_root, f"step_{step}", {
                        "selected_on": "periodic", "step": step, "mode": args.mode,
                        "seed": args.seed, "camera": args.camera, "base_model": args.model,
                        "val_loss": log[-1]["val_loss"] if log else None,
                        "val_action_mae": log[-1]["val_action_mae"] if log else None,
                        "action_stats": stats})
                snapshots.append({"step": step, "path": snap,
                                  "val_loss": log[-1]["val_loss"] if log else None,
                                  "val_action_mae": log[-1]["val_action_mae"] if log else None,
                                  "epochs": step * args.batch_size * args.grad_accum / len(tr_ds)})
                flush_results("running", step)
                print(f"  [snapshot @ {step}] -> {snap}  (results flushed to {out_path.name})")

    final_path = None
    if not args.no_save:
        final_path = save_checkpoint(model, processor, ckpt_root, "final", {
            "selected_on": "none (last step)", "step": step, "mode": args.mode,
            "seed": args.seed, "camera": args.camera, "base_model": args.model,
            "action_stats": stats})
        print(f"[save] final -> {final_path}")

    peak = max(torch.cuda.max_memory_allocated(i) for i in range(n_gpus)) / 1e9
    flush_results("complete", step, final_path)
    print(f"\n[done] mode={args.mode} | best VAL loss {best['val_loss']:.4f} @ step {best.get('step')} | "
          f"VAL MAE {best['val_action_mae']:.4f} | peak {peak:.1f}GB | {(time.time()-t0)/60:.1f} min")
    print(f"[done] {len(snapshots)} periodic snapshots | wrote {out_path}")


if __name__ == "__main__":
    main()
