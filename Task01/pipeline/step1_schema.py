import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.compat import LeRobotDataset


def schema(repo):
    ds = LeRobotDataset(repo)
    info = ds.meta.info
    return {
        "repo": repo,
        "codebase_version": info["codebase_version"],
        "total_episodes": info["total_episodes"],
        "total_frames": info["total_frames"],
        "fps": info["fps"],
        "cameras": [k for k in info["features"] if k.startswith("observation.images")],
        "state_dim": info["features"]["observation.state"]["shape"],
        "action_dim": info["features"]["action"]["shape"],
    }


if __name__ == "__main__":
    results = {}
    for r in ["lerobot/aloha_static_coffee", "lerobot/aloha_sim_insertion_human"]:
        s = schema(r)
        results[r] = s
        print(json.dumps(s, indent=2))

    out = Path(__file__).resolve().parent.parent / "reports" / "schema_recon.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")
