"""Trimming changes frame counts, so the output videos must be RE-ENCODED, not merely
re-referenced -- skipping this is the single most likely way to ship a broken dataset (the
parquet row count would no longer match the mp4 frame count, exactly what Task 1/2's integrity
tests check for).

Video pixels are decoded here, once per camera in a single streaming pass over the source mp4
(not once per episode -- PyAV has no cheap random-access seek in the way this pipeline reads
frames, so a single pass collecting every target episode's frames is far cheaper than one pass
per episode).
"""
import sys
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from pipeline.compat import LeRobotDataset

SNAPSHOT = Path(
    "/data/akaush39/open_arm/hf_cache/datasets--lerobot--aloha_static_coffee/"
    "snapshots/b144896feb1f37398a862927b22cd3abdf005a6b"
)
EPISODE_LEN = 1100


def extract_video_frames(episode_indices_and_video_idx, cameras):
    """One decode pass per camera over the full source mp4, picking out exactly the frames
    each target episode needs (post lag-correct + trim, via each episode's video_orig_idx).
    Returns {episode_index: {camera: (N, H, W, 3) uint8 array in output-row order}}."""
    needed = {}  # global_frame_idx -> list of (episode_index, output_row)
    for ei, video_orig_idx in episode_indices_and_video_idx.items():
        for row, orig in enumerate(video_orig_idx):
            g = ei * EPISODE_LEN + int(orig)
            needed.setdefault(g, []).append((ei, row))

    result = {ei: {} for ei in episode_indices_and_video_idx}
    max_needed = max(needed.keys())

    for cam in cameras:
        path = SNAPSHOT / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
        buffers = {
            ei: np.zeros((len(idx), 480, 640, 3), dtype=np.uint8)
            for ei, idx in episode_indices_and_video_idx.items()
        }
        with av.open(str(path)) as c:
            for i, frame in enumerate(c.decode(video=0)):
                if i > max_needed:
                    break
                if i in needed:
                    img = frame.to_ndarray(format="rgb24")
                    for ei, row in needed[i]:
                        buffers[ei][row] = img
        for ei in episode_indices_and_video_idx:
            result[ei][cam] = buffers[ei]
    return result


def write_curated_dataset(curated_episodes, fps, out_root, repo_id, cameras=("cam_left_wrist", "cam_high")):
    video_frames = extract_video_frames(
        {ei: ep["video_orig_idx"] for ei, ep in curated_episodes.items()}, cameras
    )

    features = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": None},
        "action": {"dtype": "float32", "shape": (14,), "names": None},
        "observation.effort": {"dtype": "float32", "shape": (14,), "names": None},
    }
    for cam in cameras:
        features[f"observation.images.{cam}"] = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channel"]}

    # Discover annotation columns generically from the episode dict rather than hardcoding
    # names. The earlier version hardcoded `review.torque_candidate` and auto-detected only
    # `quality.*`, so when structural_outlier added `review.structural_z` the column was
    # computed, reported, and then silently dropped on write -- the annotation existed in the
    # report and not in the dataset anyone would actually train on. dtype is inferred from the
    # array itself, not from a substring guess.
    def _annotation_keys(ep):
        return sorted(k for k in ep if k.startswith(("quality.", "review.")))

    sample_ep = next(iter(curated_episodes.values()))
    for key in _annotation_keys(sample_ep):
        arr = np.asarray(sample_ep[key])
        features[key] = {
            "dtype": "bool" if arr.dtype == bool else "float32",
            "shape": (1,),
            "names": None,
        }

    out_root = Path(out_root)
    if out_root.exists():
        import shutil
        shutil.rmtree(out_root)

    ds = LeRobotDataset.create(repo_id=repo_id, fps=fps, features=features, root=out_root, use_videos=True)

    for ei in sorted(curated_episodes.keys()):
        ep = curated_episodes[ei]
        n = len(ep["state"])
        for i in range(n):
            frame = {
                "observation.state": ep["state"][i],
                "action": ep["action"][i],
                "observation.effort": ep["effort"][i],
                "task": ep["language_instruction"],
            }
            for cam in cameras:
                frame[f"observation.images.{cam}"] = video_frames[ei][cam][i]
            for key in features:
                if key.startswith(("quality.", "review.")):
                    frame[key] = np.array([ep[key][i]], dtype=features[key]["dtype"])
            ds.add_frame(frame)
        ds.save_episode()

    # Without this, episode metadata sits in an in-memory buffer (flushed only every
    # metadata_buffer_size episodes) and the parquet footer never gets written -- the dataset
    # looks complete on disk (data/videos are there) but LeRobotDataset() can't load it, and
    # worse, the failed local load silently falls through to a Hub network lookup instead of
    # erroring clearly. Caught by actually re-loading the output in a fresh process, not by
    # trusting that "no exception during write" meant "valid dataset."
    ds.finalize()
    return ds
