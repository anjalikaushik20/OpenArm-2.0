"""Run the weak-label proposer (weak_labels.py) over every episode in
lerobot/aloha_static_coffee and write reports/weak_labels.json. Also reports the
automation rate: how many segment boundaries per arm the bootstrap proposes for free.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.compat import LeRobotDataset
from pipeline.weak_labels import propose_episode, global_spike_thresholds

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

REPO = "lerobot/aloha_static_coffee"

if __name__ == "__main__":
    ds = LeRobotDataset(REPO)
    fps = ds.fps
    cols_to_drop = [c for c in ds.hf_dataset.column_names if c.startswith("observation.images")]
    df = ds.hf_dataset.remove_columns(cols_to_drop).to_pandas()
    S = np.stack(df["observation.state"].to_numpy())
    E = np.stack(df["observation.effort"].to_numpy())
    ep = df["episode_index"].to_numpy()

    accel_thr, torque_thr = global_spike_thresholds(S, E, ep, fps)

    episodes = {}
    n_left_segs, n_right_segs, n_episodes = 0, 0, 0
    for e in sorted(np.unique(ep)):
        mask = ep == e
        result = propose_episode(S[mask], E[mask], accel_thr, torque_thr, fps)
        episodes[int(e)] = result
        n_left_segs += len(result["left_arm"])
        n_right_segs += len(result["right_arm"])
        n_episodes += 1

    total_candidate_failure_frames = sum(len(v["candidate_failure_frames"]) for v in episodes.values())
    coord_counts = {}
    for v in episodes.values():
        phases = {s["phase"] for s in v["coordination"]}
        for p in phases:
            coord_counts[p] = coord_counts.get(p, 0) + 1

    out = {
        "repo": REPO,
        "fps": fps,
        "n_episodes": n_episodes,
        "automation_summary": {
            "mean_left_arm_segments_per_episode": n_left_segs / n_episodes,
            "mean_right_arm_segments_per_episode": n_right_segs / n_episodes,
            "episodes_by_coordination_pattern": coord_counts,
            "of_total_episodes": n_episodes,
            "total_candidate_failure_frames": total_candidate_failure_frames,
        },
        "episodes": episodes,
    }
    (REPORTS / "weak_labels.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {REPORTS / 'weak_labels.json'}")
    print(f"mean segments/episode: left={n_left_segs/n_episodes:.1f} right={n_right_segs/n_episodes:.1f}")
    print(f"coordination pattern counts (episodes containing each phase): {coord_counts}")
    print(f"candidate failure-moment frames (torque-rate spikes): {total_candidate_failure_frames}")
