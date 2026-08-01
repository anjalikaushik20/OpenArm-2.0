"""Step 6: egocentric frame-quality scoring. Decodes each camera's mp4
streaming, once, and never materializes all frames in memory.

v3.0 packs all 50 episodes of a camera into one file
(videos/<camera>/chunk-000/file-000.mp4), back-to-back with no gaps
(confirmed via meta/episodes from_timestamp/to_timestamp in Step 6 recon).
Episode length is a constant 1100 frames/episode (see Step 3), so frame i
in decode order belongs to episode i // 1100, frame_index i % 1100.
"""
import time
from pathlib import Path

import av
import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

SNAPSHOT = Path(
    "/data/akaush39/open_arm/hf_cache/"
    "datasets--lerobot--aloha_static_coffee/snapshots/"
    "b144896feb1f37398a862927b22cd3abdf005a6b"
)
EPISODE_LEN = 1100  # frames/episode, constant across this dataset (Step 3 finding)

CAMERAS = {
    "cam_left_wrist": SNAPSHOT / "videos/observation.images.cam_left_wrist/chunk-000/file-000.mp4",
    "cam_high": SNAPSHOT / "videos/observation.images.cam_high/chunk-000/file-000.mp4",
}


def score_video(path, episode_len):
    rows = []
    t0 = time.time()
    with av.open(str(path)) as c:
        for i, frame in enumerate(c.decode(video=0)):
            rgb = frame.to_ndarray(format="rgb24")
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            rows.append({
                "episode_index": i // episode_len,
                "frame_index": i % episode_len,
                "lap_var": cv2.Laplacian(gray, cv2.CV_64F).var(),
                "tenengrad": float((gx ** 2 + gy ** 2).mean()),
                "luma": float(gray.mean()),
                "clip_hi": float((gray >= 250).mean()),
                "clip_lo": float((gray <= 5).mean()),
                "dhash": str(imagehash.dhash(Image.fromarray(rgb))),
            })
            if i % 10000 == 0 and i > 0:
                print(f"  ...{i} frames ({i / (time.time() - t0):.0f} fps)")
    print(f"  decoded {len(rows)} frames in {time.time() - t0:.1f}s")
    return pd.DataFrame(rows)


def per_episode_metrics(df, blur_p10, clip_hi_thresh=0.02, clip_lo_thresh=0.02):
    out = []
    for e, g in df.groupby("episode_index"):
        g = g.sort_values("frame_index")
        blur_frac = float((g["lap_var"] < blur_p10).mean())
        overexp_frac = float((g["clip_hi"] > clip_hi_thresh).mean())
        underexp_frac = float((g["clip_lo"] > clip_lo_thresh).mean())
        flicker = float(g["luma"].diff().std())
        dhash_arr = g["dhash"].to_numpy()
        # consecutive-frame dHash Hamming distance == 0 -> duplicate/frozen frame
        dup = 0
        for a, b in zip(dhash_arr[:-1], dhash_arr[1:]):
            if a == b:
                dup += 1
        dup_frac = dup / max(len(dhash_arr) - 1, 1)
        out.append({
            "episode_index": int(e),
            "blur_frac": blur_frac,
            "overexp_frac": overexp_frac,
            "underexp_frac": underexp_frac,
            "flicker_luma_std": flicker,
            "dup_frac": dup_frac,
            "mean_lap_var": float(g["lap_var"].mean()),
            "mean_tenengrad": float(g["tenengrad"].mean()),
        })
    return pd.DataFrame(out)


def blur_corroboration(df):
    """Tenengrad should agree with lap_var if lap_var's blur calls are trustworthy
    (both are gradient-energy blur proxies, computed differently). Low agreement
    means lap_var alone is not a reliable blur detector for this camera."""
    r = float(np.corrcoef(df["lap_var"], df["tenengrad"])[0, 1])
    # frames lap_var calls sharp (top half) that tenengrad calls blurry (bottom
    # decile), and vice versa -> detector disagreement, not just noise
    lap_med = df["lap_var"].median()
    ten_p10 = df["tenengrad"].quantile(0.10)
    ten_med = df["tenengrad"].median()
    lap_p10 = df["lap_var"].quantile(0.10)
    disagree = float((((df["lap_var"] >= lap_med) & (df["tenengrad"] <= ten_p10)) |
                       ((df["tenengrad"] >= ten_med) & (df["lap_var"] <= lap_p10))).mean())
    return {"pearson_r_lapvar_tenengrad": r, "disagreement_frac": disagree}


if __name__ == "__main__":
    all_frame_scores = {}
    all_episode_metrics = {}
    all_corroboration = {}

    for cam, path in CAMERAS.items():
        cache_path = REPORTS / f"frame_scores_{cam}.parquet"
        if cache_path.exists():
            print(f"loading cached frame scores for {cam} ({cache_path.name})...")
            df = pd.read_parquet(cache_path)
        else:
            print(f"scoring {cam} ({path.name})...")
            df = score_video(path, EPISODE_LEN)
            df["camera"] = cam
            df.to_parquet(cache_path)

        blur_p10 = float(np.percentile(df["lap_var"], 10))
        print(f"  {cam} blur p10 threshold: {blur_p10:.2f}")
        ep_metrics = per_episode_metrics(df, blur_p10)
        ep_metrics["camera"] = cam
        corrob = blur_corroboration(df)
        print(f"  {cam} lap_var/tenengrad corroboration: r={corrob['pearson_r_lapvar_tenengrad']:.3f}, "
              f"disagreement_frac={corrob['disagreement_frac']:.4f}")

        all_frame_scores[cam] = df
        all_episode_metrics[cam] = ep_metrics
        all_corroboration[cam] = corrob

        ep_metrics.to_csv(REPORTS / f"episode_video_metrics_{cam}.csv", index=False)

    # combined blur distribution: wrist vs third-person
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for cam, color in [("cam_left_wrist", "#4C72B0"), ("cam_high", "#DD8452")]:
        vals = all_frame_scores[cam]["lap_var"]
        ax.hist(np.log1p(vals), bins=80, alpha=0.5, label=cam, color=color, density=True)
    ax.set_xlabel("log1p(variance of Laplacian) — blur proxy")
    ax.set_ylabel("density")
    ax.set_title("Blur distribution: egocentric wrist vs third-person")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "blur_distribution_wrist_vs_high.png", dpi=150)
    plt.close(fig)

    # underexposure (crushed shadows) per-episode, both cameras
    fig, ax = plt.subplots(figsize=(7, 4))
    for cam, color in [("cam_left_wrist", "#4C72B0"), ("cam_high", "#DD8452")]:
        ax.plot(
            all_episode_metrics[cam]["episode_index"],
            all_episode_metrics[cam]["underexp_frac"],
            marker="o", markersize=3, label=cam, color=color,
        )
    ax.set_xlabel("episode_index")
    ax.set_ylabel("underexp_frac (fraction of frames with clip_lo > 0.02)")
    ax.set_title("Underexposure (crushed shadows) per episode")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "underexposure_per_episode.png", dpi=150)
    plt.close(fig)

    summary = {
        cam: {
            "blur_p10_threshold": float(np.percentile(all_frame_scores[cam]["lap_var"], 10)),
            "mean_blur_frac": float(all_episode_metrics[cam]["blur_frac"].mean()),
            "mean_overexp_frac": float(all_episode_metrics[cam]["overexp_frac"].mean()),
            "mean_underexp_frac": float(all_episode_metrics[cam]["underexp_frac"].mean()),
            "episodes_underexp_frac_gt_0.05": int((all_episode_metrics[cam]["underexp_frac"] > 0.05).sum()),
            "mean_flicker": float(all_episode_metrics[cam]["flicker_luma_std"].mean()),
            "mean_dup_frac": float(all_episode_metrics[cam]["dup_frac"].mean()),
            "episodes_dup_frac_gt_0": int((all_episode_metrics[cam]["dup_frac"] > 0).sum()),
            "blur_corroboration": all_corroboration[cam],
        }
        for cam in CAMERAS
    }
    import json
    (REPORTS / "video_quality_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {REPORTS / 'video_quality_summary.json'}")
    print(f"wrote {FIGS / 'blur_distribution_wrist_vs_high.png'}")
