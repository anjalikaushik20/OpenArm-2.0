"""Regression tests for the weak labeler, focused on the one measured defect it had:
left-arm release detection.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.compat import LeRobotDataset
from pipeline.weak_labels import LEFT_GRIPPER, gripper_events, gripper_release_events

LEFT_GRIPPER_IDX = LEFT_GRIPPER


@pytest.fixture(scope="module")
def states():
    ds = LeRobotDataset("lerobot/aloha_static_coffee")
    cols = [c for c in ds.hf_dataset.column_names if c.startswith("observation.images")]
    df = ds.hf_dataset.remove_columns(cols).to_pandas()
    S = np.stack(df["observation.state"].to_numpy())
    ep = df["episode_index"].to_numpy()
    return {int(e): S[ep == e] for e in np.unique(ep)}


def test_relative_drop_detector_finds_left_release_where_threshold_cannot(states):
    """The measured motivation for gripper_release_events. The Schmitt-trigger detector finds a
    left-arm release in only ~15/50 episodes because the operator never fully reopens the
    gripper; the relative-drop detector should find one in essentially all of them."""
    thr_hits = sum(1 for s in states.values() if len(gripper_events(s, LEFT_GRIPPER_IDX)[1]) > 0)
    drop_hits = sum(1 for s in states.values() if len(gripper_release_events(s, LEFT_GRIPPER_IDX)) > 0)

    assert thr_hits < 25, f"baseline changed: threshold detector now finds {thr_hits}/50"
    assert drop_hits >= 45, f"relative-drop detector only found {drop_hits}/50 left releases"
    assert drop_hits > thr_hits * 2, "relative-drop detector is no longer a clear improvement"


def test_release_events_land_after_the_grasp(states):
    """A release before the grasp is nonsense; guards against the detector firing on the
    initial approach motion."""
    bad = []
    for e, s in states.items():
        grasps, _ = gripper_events(s, LEFT_GRIPPER_IDX)
        rels = gripper_release_events(s, LEFT_GRIPPER_IDX)
        if len(grasps) and len(rels) and rels.max() < grasps[0]:
            bad.append(e)
    assert not bad, f"all detected releases precede the grasp in episodes: {bad}"


def test_refractory_suppresses_duplicate_detections(states):
    """Detections must be spaced by at least the refractory window -- otherwise one physical
    release is reported as several adjacent events."""
    for e, s in list(states.items())[:15]:
        rels = gripper_release_events(s, LEFT_GRIPPER_IDX, refractory=50)
        if len(rels) > 1:
            assert np.diff(np.sort(rels)).min() >= 50, f"ep{e}: detections closer than refractory"
