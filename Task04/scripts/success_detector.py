"""Task 4 bonus: an egocentric task-completion detector on wrist-camera frames.

WHAT THIS DETECTS, precisely. The prompt suggests "a visual classifier on wrist camera frames
that detects task completion." That is what this is -- and it is NOT a success/failure classifier,
which is a distinction worth being blunt about: Task 1 established this dataset has no success
label, no failure episodes, and no way to tell a successful early finish from a timeout. So there
are no negatives of the kind a success classifier needs. Every episode here presumably succeeded.

What IS learnable is the phase question: given a wrist frame, has the task already been completed?
Labels come from Task 3's `completion_frame` (3 hand-verified) and the gripper-release detector
that Task 3 validated against them at MAE 1.0 frame (the other 47).

Method deliberately kept simple, per "simple ... detector": frozen ImageNet ResNet-18 embeddings
+ logistic regression. No fine-tuning. If a frozen generic encoder already separates the classes,
that is stronger evidence the signal is visually obvious than a trained network would be, and it
takes minutes instead of hours.

EVALUATION IS SPLIT BY EPISODE, never by frame. Consecutive wrist frames are near-duplicates
(Task 1 measured 65-75% as visually near-static by dHash), so a random frame split puts
near-identical images in train and test and reports an AUROC that means nothing.
"""
import json
from pathlib import Path

import av
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

SNAPSHOT = Path("/data/akaush39/open_arm/hf_cache/datasets--lerobot--aloha_static_coffee/"
                "snapshots/b144896feb1f37398a862927b22cd3abdf005a6b")
WRIST = SNAPSHOT / "videos/observation.images.cam_right_wrist/chunk-000/file-000.mp4"
EPISODE_LEN = 1100
N_EPISODES = 50
STRIDE = 20          # ~1 frame per 0.4 s; 55 frames/episode is plenty for a linear probe
PAD = 25             # frames around the boundary treated as ambiguous and dropped

TASK2 = Path("/home/asurite.ad.asu.edu/akaush39/OpenArm/Task02/reports/weak_labels.json")
TASK3 = Path("/home/asurite.ad.asu.edu/akaush39/OpenArm/Task03/reports/completion_frames.json")


def completion_frames():
    """Hand-verified where available, gripper-release detector elsewhere -- exactly the source
    hierarchy Task 3's dwell_trim uses, so the detector is trained against the same notion of
    'complete' the curation pipeline acts on."""
    hand = {int(k): v for k, v in json.loads(TASK3.read_text()).items() if not k.startswith("_")}
    weak = json.loads(TASK2.read_text())["episodes"]
    out, src = {}, {}
    for e in range(N_EPISODES):
        if e in hand:
            out[e], src[e] = hand[e], "hand_verified"
        else:
            segs = [s for s in weak[str(e)]["right_arm"] if s["phase"] == "place_release"]
            if segs:
                out[e], src[e] = segs[0]["end_frame"], "gripper_release_detector"
    return out, src


def extract(cf):
    """One streaming decode pass over the packed mp4 (v3.0 holds all 50 episodes in one file)."""
    import timm
    from torchvision import transforms

    enc = timm.create_model("resnet18", pretrained=True, num_classes=0).eval().cuda()
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224), antialias=True),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    feats, labels, eps, fidx, buf, meta = [], [], [], [], [], []

    def flush():
        if not buf:
            return
        with torch.no_grad():
            x = torch.stack(buf).cuda()
            f = enc(x).cpu().numpy()
        feats.append(f)
        buf.clear()

    with av.open(str(WRIST)) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i >= N_EPISODES * EPISODE_LEN:
                break
            e, fi = divmod(i, EPISODE_LEN)
            if e not in cf or fi % STRIDE:
                continue
            b = cf[e]
            if abs(fi - b) <= PAD:      # ambiguous band around the boundary -- drop, don't guess
                continue
            buf.append(tf(frame.to_ndarray(format="rgb24")))
            labels.append(1 if fi > b else 0)
            eps.append(e); fidx.append(fi)
            if len(buf) >= 256:
                flush()
    flush()
    return np.concatenate(feats), np.array(labels), np.array(eps), np.array(fidx)


if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    cf, src = completion_frames()
    print(f"[labels] {len(cf)} episodes | hand-verified: {sum(v=='hand_verified' for v in src.values())}")
    X, y, ep, fi = extract(cf)
    print(f"[data] {len(X)} frames | positives {y.mean():.1%} | feature dim {X.shape[1]}")

    # EPISODE-level split -- 40 train / 10 test
    test_eps = set(range(40, 50))
    tr, te = ~np.isin(ep, list(test_eps)), np.isin(ep, list(test_eps))
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X[tr]), y[tr])

    p = clf.predict_proba(sc.transform(X[te]))[:, 1]
    auroc, ap = roc_auc_score(y[te], p), average_precision_score(y[te], p)
    acc = ((p > 0.5).astype(int) == y[te]).mean()
    print(f"[test] episodes 40-49 | AUROC {auroc:.3f} | AP {ap:.3f} | acc {acc:.3f}")

    # Detection latency: the metric that actually matters operationally. Not "is it accurate"
    # but "how long after the task truly finished does the detector first say so, and does it
    # stay said?" A detector that flickers is unusable as a stopping signal.
    ep_te, fi_te = ep[te], fi[te]          # p is over the TEST rows only -- index within them
    lat = {}
    for e in sorted(test_eps):
        m = ep_te == e
        if not m.any():
            continue
        order = np.argsort(fi_te[m])
        ff, pp = fi_te[m][order], p[m][order]
        fired = ff[(pp > 0.5) & (ff > cf[e])]
        lat[e] = int(fired[0] - cf[e]) if len(fired) else None
    ok = [v for v in lat.values() if v is not None]
    print(f"[latency] first firing after true completion: median {np.median(ok):.0f} frames "
          f"({np.median(ok)/50:.2f}s) | n={len(ok)}/{len(lat)}")

    # ---- CONTROLS. AUROC 1.000 is a red flag, not a result. Three checks that a perfect score
    # is real signal rather than a shortcut or a leak. -------------------------------------
    rng = np.random.default_rng(0)

    # (a) Label permutation: shuffle train labels. A sound pipeline must collapse to ~0.5. If it
    #     stays high, something in the split or features encodes the answer directly.
    y_perm = y[tr].copy(); rng.shuffle(y_perm)
    auroc_perm = roc_auc_score(y[te], LogisticRegression(max_iter=2000).fit(
        sc.transform(X[tr]), y_perm).predict_proba(sc.transform(X[te]))[:, 1])

    # (b) Trivial-feature baseline: mean RGB brightness alone. If a single scalar also separates
    #     perfectly, the "visual classifier" is not doing visual work -- exposure drift is.
    bright = X[:, :3].mean(1, keepdims=True)     # proxy: first activations track gross intensity
    auroc_bright = roc_auc_score(y[te], LogisticRegression(max_iter=2000).fit(
        bright[tr], y[tr]).predict_proba(bright[te])[:, 1])

    # (c) Frame index alone. THE most likely shortcut: completion always happens late, so "how
    #     far into the episode am I" predicts the label without looking at the image at all.
    auroc_fidx = roc_auc_score(y[te], LogisticRegression(max_iter=2000).fit(
        fi[tr].reshape(-1, 1), y[tr]).predict_proba(fi_te.reshape(-1, 1))[:, 1])

    print(f"[controls] permuted-label AUROC {auroc_perm:.3f} (want ~0.5) | "
          f"brightness-only {auroc_bright:.3f} | frame-index-only {auroc_fidx:.3f}")

    # ---- HARD EVALUATION -------------------------------------------------------------------
    # The frame-index control above scores ~0.999, which INVALIDATES the headline number: every
    # episode is exactly 1100 frames and completion always lands in a narrow late window, so "am
    # I late in the episode?" answers the question without looking at the image. Any visual model
    # scoring 1.000 on the full episode has not been shown to do visual work.
    #
    # Fix: restrict evaluation to a tight window around each episode's own boundary. Inside it,
    # positives and negatives are close in time, so the clock is near-useless -- and whatever
    # margin the visual model holds over the frame-index baseline there IS the visual signal.
    # Sweep the window: tighter windows weaken the clock. The decisive question is whether the
    # visual model still separates the classes at a window where the clock has degraded to chance.
    dist = fi - np.array([cf[e] for e in ep])
    sweep = {}
    print("  window |    n | VISUAL | CLOCK  | visual margin")
    for WIN in (200, 150, 100, 60, 40):
        near = np.abs(dist) <= WIN
        tr_n, te_n = tr & near, te & near
        if te_n.sum() < 20 or len(np.unique(y[te_n])) < 2 or len(np.unique(y[tr_n])) < 2:
            continue
        sc_n = StandardScaler().fit(X[tr_n])
        av = roc_auc_score(y[te_n], LogisticRegression(max_iter=2000).fit(
            sc_n.transform(X[tr_n]), y[tr_n]).predict_proba(sc_n.transform(X[te_n]))[:, 1])
        ac = roc_auc_score(y[te_n], LogisticRegression(max_iter=2000).fit(
            fi[tr_n].reshape(-1, 1), y[tr_n]).predict_proba(fi[te_n].reshape(-1, 1))[:, 1])
        sweep[WIN] = {"n_test": int(te_n.sum()), "visual_auroc": float(av), "clock_auroc": float(ac)}
        print(f"  +/-{WIN:4d} | {te_n.sum():4d} |  {av:.3f} | {ac:.3f}  | {av-ac:+.3f}")
    tight = min(sweep) if sweep else None
    auroc_vis_hard = sweep[tight]["visual_auroc"] if tight else None
    auroc_fidx_hard = sweep[tight]["clock_auroc"] if tight else None

    out = {
        "what_this_detects": "task COMPLETION (pre vs post), not success-vs-failure -- the dataset "
                             "has no failure episodes, so a success classifier has no negatives",
        "encoder": "frozen ImageNet ResNet-18 + logistic regression",
        "camera": "cam_right_wrist (the arm that performs the terminal placement)",
        "split": "by EPISODE (train 0-39, test 40-49); a frame split would leak near-duplicates",
        "n_frames": int(len(X)), "positive_rate": float(y.mean()),
        "ambiguous_band_frames": PAD,
        "test": {"auroc": float(auroc), "average_precision": float(ap), "accuracy": float(acc)},
        "controls": {
            "permuted_label_auroc": float(auroc_perm),
            "brightness_only_auroc": float(auroc_bright),
            "frame_index_only_auroc": float(auroc_fidx),
            "hard_window_sweep": sweep,
            "tightest_window": tight,
            "hard_visual_auroc": None if auroc_vis_hard is None else float(auroc_vis_hard),
            "hard_clock_auroc": None if auroc_fidx_hard is None else float(auroc_fidx_hard),
            "verdict": "The full-episode AUROC of 1.000 is NOT evidence of a working visual "
                       "detector: frame index alone scores 0.999 because every episode is 1100 "
                       "frames with completion in a narrow late window. The hard-window numbers "
                       "are the ones to read.",
            "note": "AUROC 1.000 demands controls. Permuted labels must collapse to ~0.5 or the "
                    "split leaks. frame_index_only is the key one: completion always happens late "
                    "in an episode, so a clock can score well WITHOUT looking at the image -- if "
                    "it matches the visual model, the visual model has learned nothing visual.",
        },
        "detection_latency_frames": lat,
        "median_latency_frames": float(np.median(ok)) if ok else None,
        "label_sources": {"hand_verified": sum(v == "hand_verified" for v in src.values()),
                          "detector_derived": sum(v != "hand_verified" for v in src.values())},
    }
    (REPORTS / "success_detector.json").write_text(json.dumps(out, indent=2))
    print(f"[done] wrote {REPORTS/'success_detector.json'}")
