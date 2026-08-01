"""Step 8 — cross-modal integrity checks, as real assertions, not print statements.

Run with: pytest tests/test_integrity.py -v
Depends on artifacts produced by pipeline/step2_5_state_audit.py and
pipeline/step6_video_quality.py (run those first).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

CAMERAS = ["cam_left_wrist", "cam_high"]


@pytest.fixture(scope="module")
def state_df():
    return pd.read_parquet(REPORTS / "state_frame.parquet")


@pytest.fixture(scope="module")
def raw_df():
    import sys
    sys.path.insert(0, str(ROOT))
    from pipeline.compat import LeRobotDataset
    ds = LeRobotDataset("lerobot/aloha_static_coffee")
    cols_to_drop = [c for c in ds.hf_dataset.column_names if c.startswith("observation.images")]
    return ds.hf_dataset.remove_columns(cols_to_drop).to_pandas()


@pytest.fixture(scope="module", params=CAMERAS)
def frame_scores(request):
    return pd.read_parquet(REPORTS / f"frame_scores_{request.param}.parquet"), request.param


def test_decoded_frame_count_matches_parquet_row_count_per_episode(frame_scores, raw_df):
    scores, cam = frame_scores
    decoded_counts = scores.groupby("episode_index").size()
    parquet_counts = raw_df.groupby("episode_index").size()
    mismatches = []
    for e in parquet_counts.index:
        if decoded_counts.get(e, -1) != parquet_counts[e]:
            mismatches.append((int(e), int(decoded_counts.get(e, -1)), int(parquet_counts[e])))
    assert not mismatches, f"[{cam}] decoded vs parquet frame count mismatch: {mismatches}"


def test_all_cameras_equal_frame_counts_per_episode():
    counts = {}
    for cam in CAMERAS:
        scores = pd.read_parquet(REPORTS / f"frame_scores_{cam}.parquet")
        counts[cam] = scores.groupby("episode_index").size()
    base_cam = CAMERAS[0]
    for cam in CAMERAS[1:]:
        mismatches = counts[base_cam].compare(counts[cam])
        assert mismatches.empty, f"{base_cam} vs {cam} frame count mismatch:\n{mismatches}"


def test_timestamp_strictly_monotonic_within_episode(raw_df):
    non_monotonic = []
    for e, g in raw_df.groupby("episode_index"):
        t = g.sort_values("frame_index")["timestamp"].to_numpy()
        if not (np.diff(t) > 0).all():
            non_monotonic.append(int(e))
    assert not non_monotonic, f"non-monotonic timestamps in episodes: {non_monotonic}"


def test_frame_index_contiguous_within_episode(raw_df):
    bad = []
    for e, g in raw_df.groupby("episode_index"):
        fi = np.sort(g["frame_index"].to_numpy())
        if not np.array_equal(fi, np.arange(len(fi))):
            bad.append(int(e))
    assert not bad, f"frame_index not contiguous 0..len-1 in episodes: {bad}"


def test_episode_index_contiguous_and_matches_total(raw_df):
    eps = sorted(raw_df["episode_index"].unique().tolist())
    assert eps == list(range(len(eps))), "episode_index values are not contiguous from 0"

    import sys
    sys.path.insert(0, str(ROOT))
    from pipeline.compat import LeRobotDataset
    ds = LeRobotDataset("lerobot/aloha_static_coffee")
    assert len(eps) == ds.meta.info["total_episodes"]


def test_next_done_true_exactly_once_per_episode_on_last_frame(raw_df):
    bad = []
    for e, g in raw_df.groupby("episode_index"):
        g = g.sort_values("frame_index")
        done = g["next.done"].to_numpy()
        n_true = int(done.sum())
        last_is_true = bool(done[-1])
        if n_true != 1 or not last_is_true:
            bad.append((int(e), n_true, last_is_true))
    assert not bad, f"next.done not exactly-once-on-last-frame in episodes: {bad}"


def _best_lag(lap_var, speed, max_lag=10):
    import numpy as _np
    scores = {}
    for k in range(-max_lag, max_lag + 1):
        a, b = ((lap_var[k:], speed[: len(speed) - k] if k > 0 else speed) if k >= 0
                else (lap_var[: len(lap_var) + k], speed[-k:]))
        n = min(len(a), len(b))
        scores[k] = float(_np.corrcoef(a[:n], b[:n])[0, 1])
    return max(scores, key=lambda k: abs(scores[k]))


def test_video_state_temporal_lag_is_nonzero_and_consistent(raw_df):
    """The six structural checks above all pass and prove only that the streams have EQUAL
    SAMPLE COUNTS -- not that sample i in each refers to the same moment. This is the temporal
    check they cannot make, and it fails the naive assumption: video lags state by ~5 frames in
    every episode.

    Asserted rather than merely reported because everything downstream that joins video to state
    depends on it. If a future re-encode or a different rig makes this land at 0, that is a
    material change to the pipeline's assumptions and the test should fail loudly.
    """
    import numpy as np
    import pandas as pd

    scores_path = ROOT / "reports" / "frame_scores_cam_left_wrist.parquet"
    if not scores_path.exists():
        pytest.skip("run pipeline/step6_video_quality.py first")

    S = np.stack(raw_df["observation.state"].to_numpy())
    ep = raw_df["episode_index"].to_numpy()
    lap = pd.read_parquet(scores_path).sort_values(
        ["episode_index", "frame_index"])["lap_var"].to_numpy()
    assert len(lap) == len(S)

    lags = []
    for e in np.unique(ep):
        m = ep == e
        seg = S[m]
        speed = np.linalg.norm(np.gradient(seg, 1 / 50, axis=0), axis=1)
        lags.append(_best_lag(lap[m], speed))
    lags = np.array(lags)

    assert (lags == 0).sum() == 0, f"{(lags==0).sum()}/50 episodes now align at lag 0 -- the -5 frame correction may no longer apply"
    assert 3 <= lags.mean() <= 7, f"video-state lag drifted to {lags.mean():.2f} frames (expected ~4.8)"
    assert lags.std() < 3.0, f"lag is no longer consistent across episodes (std {lags.std():.2f})"
