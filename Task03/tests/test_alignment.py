"""Same six integrity checks from Task 1's Step 8, now run on this pipeline's OUTPUT rather
than the raw dataset -- proving curation didn't break what auditing confirmed was intact. Plus
two checks specific to this pipeline: lag correction actually removes the measured lag, and no
curated episode is shorter than min_length.

Run with: pytest tests/test_alignment.py -v
Requires configs/conservative.yaml to have been run with --write-video first.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.compat import LeRobotDataset

# Curated datasets are written to /data (see configs/*.yaml `dataset.out`), not into the repo --
# they are large, regenerable build artifacts. Overridable for a different machine.
OUT_ROOT = Path(os.environ.get("CURATED_ROOT", "/data/akaush39/open_arm/curated/coffee_conservative"))


@pytest.fixture(scope="module")
def ds():
    if not (OUT_ROOT / "meta" / "info.json").exists():
        pytest.skip("data/curated/coffee_conservative not built -- run `python -m pipeline.run "
                    "--config configs/conservative.yaml --write-video` first")
    return LeRobotDataset("local/coffee_conservative", root=OUT_ROOT)


@pytest.fixture(scope="module")
def df(ds):
    cols_to_drop = [c for c in ds.hf_dataset.column_names if c.startswith("observation.images")]
    return ds.hf_dataset.remove_columns(cols_to_drop).to_pandas()


def test_decoded_frame_count_matches_parquet_row_count(ds, df):
    """Total decoded video frames must equal total parquet rows, per camera.

    LeRobot v3.0 packs many episodes per mp4 but ROLLS OVER to file-001, file-002... past a size
    limit. The first version of this test assigned `n_decoded` inside the per-file loop instead of
    accumulating, so it only ever counted the LAST file. That passed silently while the curated
    set was small enough to fit one file per camera, and broke the moment the 50-episode build
    produced two (35,128 + 8,709 = 43,837). A test that only works below a size threshold is worse
    than no test, because it reads as coverage.
    """
    import av
    for cam_key in ds.meta.video_keys:
        files = sorted((OUT_ROOT / "videos" / cam_key).glob("chunk-*/file-*.mp4"))
        assert files, f"{cam_key}: no video files found"
        n_decoded = 0
        for chunk_file in files:
            with av.open(str(chunk_file)) as c:
                n_decoded += sum(1 for _ in c.decode(video=0))
        assert n_decoded == len(df), (
            f"{cam_key}: decoded {n_decoded} frames across {len(files)} file(s) "
            f"vs {len(df)} parquet rows")


def test_all_cameras_equal_frame_counts_per_episode(ds, df):
    """Real assertion, not a vacuous skip. The earlier version's entire body was a
    pytest.skip(), so it could never fail and only inflated the passing count. This version
    actually decodes each camera and compares; it still skips on a single-camera output, but
    when >1 camera is present it does real work."""
    if len(ds.meta.video_keys) < 2:
        pytest.skip("single-camera output -- nothing to cross-check")
    import av
    counts = {}
    for cam_key in ds.meta.video_keys:
        n = 0
        for f in sorted((OUT_ROOT / "videos" / cam_key).glob("chunk-*/file-*.mp4")):
            with av.open(str(f)) as c:
                n += sum(1 for _ in c.decode(video=0))
        counts[cam_key] = n
    assert len(set(counts.values())) == 1, f"cameras disagree on frame count: {counts}"
    assert next(iter(counts.values())) == len(df)


def test_timestamp_strictly_monotonic_within_episode(df):
    bad = []
    for e, g in df.groupby("episode_index"):
        t = g.sort_values("frame_index")["timestamp"].to_numpy()
        if not (np.diff(t) > 0).all():
            bad.append(int(e))
    assert not bad, f"non-monotonic timestamps in episodes: {bad}"


def test_frame_index_contiguous_within_episode(df):
    bad = []
    for e, g in df.groupby("episode_index"):
        fi = np.sort(g["frame_index"].to_numpy())
        if not np.array_equal(fi, np.arange(len(fi))):
            bad.append(int(e))
    assert not bad, f"frame_index not contiguous 0..len-1 in episodes: {bad}"


def test_episode_index_contiguous_and_matches_total(ds, df):
    eps = sorted(df["episode_index"].unique().tolist())
    assert eps == list(range(len(eps))), "episode_index values are not contiguous from 0"
    assert len(eps) == ds.meta.info["total_episodes"]


def test_min_length_respected(df, min_length=100):
    lengths = df.groupby("episode_index").size()
    assert (lengths >= min_length).all(), f"episodes under min_length: {lengths[lengths < min_length].to_dict()}"


def _best_lag(lap_var, speed, max_lag=10):
    scores = {}
    for k in range(-max_lag, max_lag + 1):
        a, b = (lap_var[k:], speed[: len(speed) - k]) if k >= 0 else (lap_var[: len(lap_var) + k], speed[-k:])
        n = min(len(a), len(b))
        scores[k] = float(np.corrcoef(a[:n], b[:n])[0, 1])
    return max(scores, key=lambda k: abs(scores[k]))


def test_lag_correction_zeroed_the_measured_lag():
    """Step 3's "turn an assumption into a test": Task 2 measured video lagging state by ~5
    frames (three independent methods agreed, 0/50 episodes at lag 0). After lag_correct runs,
    re-running the same best_lag() probe should land close to 0. Operates directly on the
    pipeline's internal arrays (load -> lag_correct), not the re-encoded video output --
    re-scoring re-encoded video would require redecoding it for a claim already provable
    without that cost, since lag_correct's effect on the score-to-state pairing is exactly
    reindexing, which is deterministic and doesn't depend on the pixels having been
    re-compressed.
    """
    from pipeline.filters.lag_correct import lag_correct
    from pipeline.stages.load import load_dataset

    episodes, fps, _ = load_dataset()
    lags = []
    for ep in episodes.values():
        ep = dict(ep)
        ep, _ = lag_correct(ep, shift_frames=-5)
        speed = np.linalg.norm(np.gradient(ep["state"], 1 / fps, axis=0), axis=1)
        lap = ep["quality_full"]["cam_left_wrist"]["lap_var"][ep["video_orig_idx"]]
        lags.append(_best_lag(lap, speed))

    mean_abs_residual_lag = float(np.mean(np.abs(lags)))
    # Task 2's uncorrected mean was 4.76 frames; post-correction should be near 0, not just
    # "smaller" -- a residual within the ±2 frame jitter band Task 2 established is a pass.
    assert mean_abs_residual_lag < 2.0, (
        f"lag_correct left a residual mean |lag| of {mean_abs_residual_lag:.2f} frames, "
        f"outside the ±2 frame jitter band -- correction did not work as claimed"
    )


def test_every_annotation_column_survives_the_write(ds):
    """Regression: annotation columns computed by the pipeline must actually reach the written
    dataset. write.py originally hardcoded `review.torque_candidate` and auto-detected only
    `quality.*`, so when structural_outlier added `review.structural_z` the column was computed,
    reported in curation_report.json, and then silently dropped on write -- present in the report,
    absent from the dataset anyone would train on. Asserts every annotation the conservative
    recipe declares is present in the output."""
    import yaml

    cfg = yaml.safe_load((ROOT / "configs" / "conservative.yaml").read_text())
    declared = {a["name"] for a in cfg.get("annotations", [])}
    cols = set(ds.features)

    if "torque_review" in declared:
        assert "review.torque_candidate" in cols, "torque_review ran but its column is missing"
    if "structural_outlier" in declared:
        assert "review.structural_z" in cols, "structural_outlier ran but its column is missing"
    if "video_quality" in declared:
        assert any(c.startswith("quality.") for c in cols), "video_quality ran but no quality.* column"
