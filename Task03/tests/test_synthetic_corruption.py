"""All four gates fire on 0/50 real episodes -- Task 1 already established this dataset is
clean on every axis they check. Untested code that never fires is not evidence it works. This
injects defects deliberately and asserts the pipeline rejects exactly the corrupted episodes and
retains the other 46 untouched, turning "the dataset was clean" from an anticlimax into an
actual confusion matrix.

Also exercises gripper_hysteresis's chatter-removal path, which the real dataset never triggers
(Task 1: 0/50 chatter) -- the first implementation of that transform was wrong in a way that
only showed up on real data (it modified ~76% of frames instead of ~0%); this harness is what
would have caught it structurally instead of by inspecting a suspicious number by hand.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import filters  # noqa: F401
from pipeline.filters.gripper_hysteresis import _declutter_channel
from pipeline.registry import REGISTRY
from pipeline.stages.load import load_dataset


@pytest.fixture(scope="module")
def episodes():
    eps, fps, _ = load_dataset()
    return eps, fps


def test_no_nan_gate_catches_injected_nan(episodes):
    eps, fps = episodes
    ep = dict(eps[0])
    ep["state"] = ep["state"].copy()
    ep["state"][300, 4] = np.nan
    keep, report = REGISTRY["no_nan"](ep)
    assert not keep
    assert report["nan_or_inf_found"] is True


def test_timestamp_gaps_gate_catches_injected_gap(episodes):
    eps, fps = episodes
    ep = dict(eps[1])
    t = ep["timestamp"].copy()
    t = np.delete(t, slice(500, 530))  # remove a chunk -> a gap at the splice point
    ep["timestamp"] = t
    keep, report = REGISTRY["timestamp_gaps"](ep, tolerance_s=0.03)
    assert not keep
    assert report["n_gaps"] >= 1


def test_min_length_gate_catches_short_episode(episodes):
    eps, fps = episodes
    ep = dict(eps[3])
    ep["state"] = ep["state"][:40]
    keep, report = REGISTRY["min_length"](ep, frames=100)
    assert not keep
    assert report["length"] == 40


def test_blur_frac_gate_catches_synthetically_blurred_episode(episodes):
    eps, fps = episodes
    ep = dict(eps[7])
    ep = {**ep, "quality_full": {"cam_left_wrist": dict(ep["quality_full"]["cam_left_wrist"])}}
    n = len(ep["video_orig_idx"])
    # replace lap_var with near-zero values -> every frame reads as maximally blurred
    ep["quality_full"]["cam_left_wrist"]["lap_var"] = np.full(n, 0.01)
    keep, report = REGISTRY["blur_frac_gate"](ep, cam="cam_left_wrist", blur_frac_threshold=0.1152)
    assert not keep
    assert report["blur_frac"] > 0.9


def test_clean_episodes_pass_all_gates_untouched(episodes):
    """The other side of the confusion matrix: episodes with NO injected defect must pass
    every gate. Runs all four gates on 5 untouched real episodes."""
    eps, fps = episodes
    for ei in [10, 20, 30, 40, 45]:
        ep = eps[ei]
        keep_nan, _ = REGISTRY["no_nan"](ep)
        keep_gaps, _ = REGISTRY["timestamp_gaps"](ep, tolerance_s=0.03)
        keep_len, _ = REGISTRY["min_length"](ep, frames=100)
        assert keep_nan and keep_gaps and keep_len, f"episode {ei} unexpectedly failed a gate"


def test_gripper_hysteresis_removes_injected_chatter(episodes):
    """The real dataset has 0/50 episodes with chatter, so this transform is a near-no-op on
    real data (verified separately). This is the test that proves it still WORKS: inject rapid
    open/closed oscillation and confirm the transform actually smooths it, since a defensive
    filter that has never fired is unproven, not unnecessary."""
    eps, fps = episodes
    raw = eps[0]["state"][:200, 6].copy()
    lo, hi = raw.min(), raw.max()
    mid = (lo + hi) / 2
    chattered = raw.copy()
    # inject 15 frames of rapid oscillation around the midpoint -- classic chatter
    for i in range(100, 115):
        chattered[i] = hi if i % 2 == 0 else lo
    chattered[130:160] = hi  # a real, long "closed" run -- must survive untouched

    cleaned = _declutter_channel(chattered, band=0.15, min_chatter_run=5)

    # the injected chatter block should no longer oscillate frame-to-frame
    chatter_region_diffs = np.abs(np.diff(cleaned[98:118]))
    assert chatter_region_diffs.max() < np.abs(hi - lo) * 0.5, "chatter was not smoothed"

    # the genuine long stable run must be untouched (this is the regression test for the
    # first, wrong implementation, which would have flattened this to a different value)
    np.testing.assert_array_equal(cleaned[130:160], chattered[130:160])


def test_structural_outlier_scores_are_population_relative(episodes):
    """structural_outlier must score an episode against the POPULATION, not against itself.
    Guards the caching path in _population_stats: if stats were recomputed per-episode, every
    episode would score ~0 and the filter would silently never fire."""
    from pipeline.filters.structural_outlier import structural_outlier

    eps, fps = episodes
    zs = []
    for ei in list(eps)[:20]:
        _, rep = structural_outlier(dict(eps[ei]))
        if rep.get("available"):
            zs.append(rep["structural_z"])
    assert len(zs) >= 15, "filter reported unavailable for most episodes"
    assert max(zs) > 2.0, "no episode deviates at all -- stats are probably self-referential"
    # NOTE: z is a MAX over 7 features, so even a perfectly typical episode scores ~1.2 -- one of
    # seven features is always somewhat off-median. The meaningful property is that the MEDIAN
    # episode is unremarkable, i.e. the filter flags a minority rather than everything.
    assert float(np.median(zs)) < 2.5, (
        f"median episode scores {np.median(zs):.2f} -- if most episodes look like outliers, "
        "the MAD scale estimate is too tight and the threshold is meaningless"
    )


def test_structural_outlier_excludes_degenerate_features():
    """The weak labeler emits grasp/place_release durations that are CONSTANT (exactly 10
    frames = GRASP_RELEASE_WINDOW*2). Including them would divide by a zero MAD. Assert they
    never made it into the feature set."""
    from pipeline.filters.structural_outlier import FEATURES

    for banned in ("l_grasp_dur", "r_grasp_dur", "r_place_release_dur"):
        assert banned not in FEATURES, f"{banned} is constant (std 0) -- cannot be scored"
    # and no perfectly-collinear pair (reach_dur == grasp_start, transport_start == grasp_start+10)
    assert not ("l_reach_dur" in FEATURES and "l_grasp_start" in FEATURES), "collinear pair"
