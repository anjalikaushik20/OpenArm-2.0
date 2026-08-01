"""Task 5 checkpoints scored by Task 4's MILESTONE success criterion, not pooled MAE.

MAE asks "was frame 812 close?". This asks "did the four task events happen, in order?" -- which is
the question a policy exists to answer. See Task04/scripts/milestone_success.py for the criterion
and its synthetic-failure validation.

**Action MAE is deliberately NOT reported here.** It was removed from the evaluation criterion, for
reasons that were measured rather than assumed:
  * a trivial baseline beats it 26x (predict-previous-frame, 0.00198 vs the policy's 0.052), and a
    metric a degenerate predictor wins cannot be evidence of competence;
  * it is a sum of independent per-frame terms, so it has NO term coupling frame t to frame t-1 --
    a sequence with 128 physically impossible single-frame gripper spikes scores essentially the
    same as a smooth one. That is exactly the defect that decides the verdict here;
  * it averages 12 continuous arm angles together with 2 grippers that carry a BINARY hold/release
    decision, so the one channel whose small numeric error changes the outcome discretely is
    diluted to 1/7th of the number.
It survives in `finetune_full.py` as a TRAINING-TIME checkpoint selector only -- a dense signal
computable every 250 steps, which a binary criterion is far too sparse to replace. That is a
different job from evaluation, and it is labelled as such wherever it appears.

The graded metrics that replace it below are task-referenced and none is won by persistence:
  * milestone TIMING ERROR (frames between a predicted milestone and where it truly occurs)
  * gripper TEMPORAL CONSISTENCY (single-frame steps larger than the demonstrator ever produced,
    and direction reversals) -- measured against the demonstration's own maxima, not a chosen
    threshold.

WHAT THIS IS, PRECISELY -- read before believing any number below.

This is **teacher-forced open-loop** evaluation, not a rollout. At every frame the model is shown
the REAL camera image from the held-out episode, predicts one action, and that action is recorded.
The predicted actions never drive anything, so the observation stream never drifts. Consequences:

  * There is NO compounding error here. A real deployment would feed the model its own consequences
    and the observation distribution would leave the training manifold within a few dozen steps.
    This evaluation cannot see that failure mode at all. It is an UPPER BOUND on rollout milestone
    success, and the gap between it and a real rollout is unmeasurable without a simulator.
  * The "predict previous frame" baseline becomes meaningless in this mode: teacher forcing hands
    it the ground-truth previous action at every step, so it emits the GT sequence shifted by one
    frame and trivially scores 4/4. It is reported anyway, clearly marked, because its collapse
    from "26x better than the model on MAE" to "an artefact of the protocol" is the point. The
    honest closed-loop version of that baseline is `frozen_action` (repeat one action forever),
    which scores 0/4.

Controls included, because a criterion applied to a new kind of input needs re-validating:
  * GT actions                -> must score 4/4, else the criterion cannot be met at all here
  * GT actions round-tripped through the 256-bin tokeniser -> the QUANTISATION CEILING. If
    discretising alone destroys a milestone, no tokenised policy could ever pass and the metric
    would be measuring the action space, not the policy.
"""
import argparse
import importlib.util as _ilu
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
TASK4 = Path("/home/asurite.ad.asu.edu/akaush39/OpenArm/Task04")
sys.path.insert(0, str(ROOT / "scripts"))

# Load Task 4's criterion by path: Task04/scripts is not a package and several tasks ship modules
# with colliding names. Importing rather than reimplementing means the criterion scored here is
# byte-identical to the one validated against synthetic failures in Task 4.
_spec = _ilu.spec_from_file_location("t4_milestones", TASK4 / "scripts" / "milestone_success.py")
_ms = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_ms)
extract_milestones, score, MILESTONES = _ms.extract_milestones, _ms.score, _ms.MILESTONES

from vla_data import (  # noqa: E402
    CuratedVLADataset, build_collate, compute_action_stats, discretize, load_curated,
    token_ids_to_bins, undiscretize,
)
from finetune_vla import _patch_transformers_for_openvla  # noqa: E402

REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", nargs="+", default=[
        "/data/akaush39/open_arm/checkpoints/lora_cam_left_wrist_s0/best",
        "/data/akaush39/open_arm/checkpoints/full_cam_left_wrist_s0/best",
    ])
    p.add_argument("--base-model", default="openvla/openvla-7b")
    p.add_argument("--camera", default="cam_left_wrist")
    p.add_argument("--val-episodes", type=int, nargs="+", default=[8, 9])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", default=None)
    return p.parse_args()


def load_model(ckpt, base_model):
    from transformers import AutoModelForVision2Seq
    dm = "balanced" if torch.cuda.device_count() > 1 else None
    kw = dict(dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True,
              attn_implementation="eager", device_map=dm)
    if (ckpt / "adapter_config.json").exists():
        from peft import PeftModel
        m = PeftModel.from_pretrained(AutoModelForVision2Seq.from_pretrained(base_model, **kw), ckpt)
        kind = "lora"
    else:
        m = AutoModelForVision2Seq.from_pretrained(ckpt, **kw)
        kind = "full"
    m.eval()
    # A checkpoint sharded onto GPUs that other jobs have already filled gets silently offloaded to
    # the meta device, and the model then emits GARBAGE while raising nothing: measured MAE 0.484
    # against a true 0.055, a 9x error that looks like a real result. Fail loudly instead.
    meta = [n for n, prm in m.named_parameters() if prm.device.type == "meta"]
    if meta:
        raise RuntimeError(
            f"{len(meta)} parameters landed on the meta device (e.g. {meta[0]}). Free GPU memory is "
            f"insufficient, and inference would return silently wrong numbers. Restrict the visible "
            f"devices to GPUs with free memory (CUDA_VISIBLE_DEVICES=...) and rerun.")
    return m, kind


def predict_sequence(model, loader, stats, vocab, n_frames):
    """Run the policy over every frame in order and return the (T, 14) predicted action sequence.

    Every frame, not a stride-sampled subset: a milestone is a single transition, so sampling every
    Nth frame would delete the exact events being scored.
    """
    in_dev = next(model.parameters()).device
    out = np.zeros((n_frames, 14), dtype=float)
    i = 0
    with torch.no_grad():
        for bi, b in enumerate(loader):
            b.pop("loss_weight", None), b.pop("action", None)
            b = {k: (v.to(in_dev, dtype=torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point()
                     else v.to(in_dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            T = b["labels"].shape[1]
            logits = model(**b).logits[:, -T:][:, :-1]
            # Image patch tokens shift the sequence, so the action tokens are aligned from the RIGHT.
            bins = token_ids_to_bins(logits[:, -14:].argmax(-1).float().cpu().numpy(), vocab)
            pred = undiscretize(np.clip(bins, 0, 255), stats)
            out[i:i + len(pred)] = pred
            i += len(pred)
            if bi % 25 == 0:
                print(f"    frame {i}/{n_frames}", flush=True)
    assert i == n_frames, f"predicted {i} actions for {n_frames} frames"
    return out


GRIPPER_IDX = [6, 13]


def gripper_jitter(P, G, ep, val_eps):
    """Quantify temporal consistency of the GRIPPER command -- the thing pooled MAE cannot see.

    Each action is decoded by an independent per-frame argmax over 256 bins, with nothing tying
    frame t to frame t-1. The arm joints tolerate that (they move smoothly and the error stays
    small in radians), but the gripper carries a BINARY decision: hold or release. A one-frame
    excursion that costs almost nothing in MAE is, on hardware, a command to snap the gripper open
    and shut at 50 Hz -- which is why the milestone criterion rejects these runs and MAE does not.
    """
    out = {}
    for lbl, gi in (("left", GRIPPER_IDX[0]), ("right", GRIPPER_IDX[1])):
        pj, tj, flips_p, flips_t = [], [], 0, 0
        for e in val_eps:
            m = ep == e
            dp, dt = np.abs(np.diff(P[m][:, gi])), np.abs(np.diff(G[m][:, gi]))
            pj.append(dp.max()); tj.append(dt.max())
            flips_p += int((np.diff(np.sign(np.diff(P[m][:, gi]))) != 0).sum())
            flips_t += int((np.diff(np.sign(np.diff(G[m][:, gi]))) != 0).sum())
            # a "jump" = a single-frame change larger than anything the demonstrator ever produced
            thr = dt.max()
            out.setdefault(f"{lbl}_frames_exceeding_demo_max_step", 0)
            out[f"{lbl}_frames_exceeding_demo_max_step"] += int((dp > thr).sum())
        out[f"{lbl}_max_step_pred"] = float(max(pj))
        out[f"{lbl}_max_step_true"] = float(max(tj))
        out[f"{lbl}_step_ratio_pred_over_true"] = float(max(pj) / max(tj))
        out[f"{lbl}_direction_reversals_pred"] = flips_p
        out[f"{lbl}_direction_reversals_true"] = flips_t
    return out


def milestone_timing_error(P, G, ep, val_eps):
    """Frames between each predicted milestone and where it actually occurs.

    The binary criterion saturates -- a policy that fails every episode scores 0 no matter how it
    failed, which cannot rank two checkpoints. This is the graded companion: it asks how far off
    the four events land, in frames, and is still referenced to the task rather than to raw joint
    error. Milestones the policy never produces are counted as misses, not silently skipped.
    """
    per_ms = {m: [] for m in MILESTONES}
    misses = 0
    for e in val_eps:
        m = ep == e
        gt, pr = extract_milestones(G[m]), extract_milestones(P[m])
        for k in MILESTONES:
            if pr[k] is None or gt[k] is None:
                misses += 1
            else:
                per_ms[k].append(abs(pr[k] - gt[k]))
    allerr = [v for vs in per_ms.values() for v in vs]
    return {
        "mean_abs_frames": float(np.mean(allerr)) if allerr else None,
        "median_abs_frames": float(np.median(allerr)) if allerr else None,
        "per_milestone_mean_frames": {k: (float(np.mean(v)) if v else None) for k, v in per_ms.items()},
        "undetected_milestones": misses,
    }


def score_sequences(A, ep, val_eps, tag):
    per_ep, n_succ = {}, 0
    for e in val_eps:
        r = score(extract_milestones(A[ep == e]))
        per_ep[str(e)] = r
        n_succ += r["success"]
    hits = [r["n_milestones_hit"] for r in per_ep.values()]
    print(f"  {tag:34s} success {n_succ}/{len(val_eps)}   milestones hit {hits}")
    return {"n_success": int(n_succ), "n_episodes": len(val_eps),
            "milestones_hit": hits, "per_episode": per_ep}


def main():
    args = parse_args()
    ds = load_curated()
    cols = [c for c in ds.hf_dataset.column_names if c.startswith("observation.images")]
    df = ds.hf_dataset.remove_columns(cols).to_pandas()
    A_all = np.stack(df["action"].to_numpy()).astype(float)
    ep_all = df["episode_index"].to_numpy()
    val = args.val_episodes
    val_m = np.isin(ep_all, val)
    A_gt, ep_val = A_all[val_m], ep_all[val_m]

    stats = None
    for c in args.checkpoints:                       # stats travel with the checkpoint
        f = Path(c) / "action_stats.json"
        if f.exists():
            stats = json.loads(f.read_text()); break
    if stats is None:
        stats = compute_action_stats(ds)
        print("[warn] no checkpoint carried action_stats.json -- recomputed; decoding may mis-scale")

    print(f"=== CONTROLS (val episodes {val}, {val_m.sum()} frames) ===")
    results = {"ground_truth": score_sequences(A_gt, ep_val, val, "ground-truth actions")}
    rt = undiscretize(discretize(A_gt, stats), stats)
    results["quantisation_ceiling"] = score_sequences(rt, ep_val, val, "GT through 256-bin tokeniser")
    frozen = np.concatenate([np.repeat(A_gt[ep_val == e][:1], (ep_val == e).sum(), axis=0) for e in val])
    results["frozen_action_closed_loop"] = score_sequences(frozen, ep_val, val, "frozen action (closed-loop persistence)")
    prev = A_gt.copy()
    for e in val:
        m = ep_val == e; seg = A_gt[m].copy(); seg[1:] = seg[:-1]; prev[m] = seg
    results["predict_previous_teacher_forced"] = score_sequences(
        prev, ep_val, val, "predict-previous (TEACHER-FORCED, see docstring)")

    from transformers import AutoProcessor
    _patch_transformers_for_openvla()
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    tok = getattr(processor, "tokenizer", processor)
    vocab = len(tok)

    print(f"\n=== POLICIES (teacher-forced open loop, every frame) ===")
    results["policies"] = {}
    for c in args.checkpoints:
        ckpt = Path(c)
        name = ckpt.parent.name
        print(f"\n[{name}] loading {ckpt}")
        model, kind = load_model(ckpt, args.base_model)
        va = CuratedVLADataset(ds, stats, camera=args.camera, vocab_size=vocab,
                               episodes=val, use_quality_weights=False)
        loader = torch.utils.data.DataLoader(
            va, batch_size=args.batch_size, shuffle=False,          # order matters: it is a sequence
            collate_fn=build_collate(processor, tok, vocab), num_workers=0)
        P = predict_sequence(model, loader, stats, vocab, len(va))
        r = score_sequences(P, ep_val, val, f"{name} ({kind})")
        r["checkpoint"] = str(ckpt)
        r["timing_error"] = milestone_timing_error(P, A_gt, ep_val, val)
        results["policies"][name] = r
        # Save the raw predicted sequence: diagnosing WHY a milestone verdict came out the way it
        # did requires the trace, and regenerating it costs a full GPU pass over every val frame.
        # Scope goes in the filename: a 2-episode held-out run and a 50-episode run write the same
        # kind of array, and a shared name silently overwrites one with the other.
        np.save(REPORTS / f"predicted_actions_{name}_{len(val)}ep.npy", P)
        jit = gripper_jitter(P, A_gt, ep_val, val)
        r["gripper_jitter"] = jit
        print(f"    milestone timing error: mean {r['timing_error']['mean_abs_frames']:.1f} frames, "
              f"median {r['timing_error']['median_abs_frames']:.1f}, "
              f"{r['timing_error']['undetected_milestones']} milestones never produced")
        print(f"    gripper max single-frame step: pred {jit['right_max_step_pred']:.4f} vs "
              f"demo {jit['right_max_step_true']:.4f} ({jit['right_step_ratio_pred_over_true']:.0f}x); "
              f"{jit['right_direction_reversals_pred']} reversals vs {jit['right_direction_reversals_true']}")
        del model
        torch.cuda.empty_cache()

    out = {
        "protocol": "teacher-forced open-loop; model sees REAL observations every frame and its "
                    "predictions drive nothing. UPPER BOUND on rollout success -- no compounding error.",
        "criterion": "Task 4 M1-M4: pod grasped -> placed -> basket grasped -> seated, in order, "
                     "with minimum hold durations",
        "action_mae": "REMOVED from the evaluation criterion. Beaten 26x by predict-previous-frame; "
                      "structurally blind to temporal structure (no term couples consecutive "
                      "frames); dilutes the binary gripper decision across 12 continuous arm "
                      "joints. Retained only as a training-time checkpoint selector in "
                      "finetune_full.py, which is a different job.",
        "graded_metrics": ["milestone timing error (frames)", "gripper temporal consistency"],
        "val_episodes": val,
        "n_val_frames": int(val_m.sum()),
        **results,
    }
    dest = Path(args.out) if args.out else REPORTS / "milestone_eval_lora_vs_full.json"
    dest.write_text(json.dumps(out, indent=2, default=str))
    print(f"\n[done] wrote {dest}")


if __name__ == "__main__":
    main()
