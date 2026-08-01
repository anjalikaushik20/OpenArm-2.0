"""Entrypoint: load -> transform -> gate -> annotate -> write. Every stage is config-driven and
every filter is looked up by name in the registry, so a recipe is just a list of names + params,
not a code branch. Run with:

    python -m pipeline.run --config configs/conservative.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import filters  # noqa: F401  -- registers all filters on import
from pipeline.registry import REGISTRY
from pipeline.stages.load import load_dataset

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def _params(spec):
    return {k: v for k, v in spec.items() if k != "name"}


def run_pipeline(config):
    cameras = tuple(
        c for a in config.get("annotations", []) if a["name"] == "video_quality" for c in a.get("cameras", [])
    ) or ("cam_left_wrist",)

    episodes, fps, quality_thresholds = load_dataset(config["dataset"]["repo_id"], cameras=cameras)

    completion_frames = {}
    if any(t["name"] == "dwell_trim" for t in config.get("transforms", [])):
        cf_path = REPORTS / "completion_frames.json"
        if cf_path.exists():
            raw = json.loads(cf_path.read_text())
            completion_frames = {int(k): v for k, v in raw.items() if not k.startswith("_")}

    episode_reports = {}
    curated = {}

    for ei in sorted(episodes.keys()):
        ep = episodes[ei]
        ep_report = {"episode_index": ei, "transforms": {}, "gates": {}, "annotations": {}}
        n_frames_in = len(ep["state"])

        for t in config.get("transforms", []):
            fn = REGISTRY[t["name"]]
            p = _params(t)
            if t["name"] == "dwell_trim":
                p["completion_frames"] = completion_frames
            ep, r = fn(ep, **p)
            ep_report["transforms"][t["name"]] = r

        keep = True
        dropped_by = None
        for g in config.get("gates", []):
            fn = REGISTRY[g["name"]]
            k, r = fn(ep, **_params(g))
            ep_report["gates"][g["name"]] = r
            if not k and dropped_by is None:
                keep = False
                dropped_by = g["name"]
        ep_report["kept"] = keep
        ep_report["dropped_by"] = dropped_by

        if keep:
            for a in config.get("annotations", []):
                fn = REGISTRY[a["name"]]
                ep, r = fn(ep, **_params(a))
                ep_report["annotations"][a["name"]] = r
            curated[ei] = ep

        ep_report["n_frames_in"] = n_frames_in
        ep_report["n_frames_out"] = len(ep["state"]) if keep else 0
        episode_reports[ei] = ep_report

    summary = _summarize(episode_reports, config)
    return curated, {"config": config, "fps": fps, "episodes": episode_reports, "summary": summary}


def _summarize(episode_reports, config):
    n_in = sum(r["n_frames_in"] for r in episode_reports.values())
    n_out = sum(r["n_frames_out"] for r in episode_reports.values())
    n_episodes_in = len(episode_reports)
    n_episodes_out = sum(1 for r in episode_reports.values() if r["kept"])
    dropped = {ei: r["dropped_by"] for ei, r in episode_reports.items() if not r["kept"]}

    lag_frames_lost = sum(r["transforms"].get("lag_correct", {}).get("frames_lost_to_lag", 0) for r in episode_reports.values())
    trim_frames_lost = sum(r["transforms"].get("dwell_trim", {}).get("frames_trimmed", 0) for r in episode_reports.values())

    return {
        "recipe": config["dataset"].get("out", "unnamed"),
        "episodes_in": n_episodes_in,
        "episodes_out": n_episodes_out,
        "episodes_dropped": dropped,
        "frames_in": int(n_in),
        "frames_out": int(n_out),
        "frames_retained_frac": float(n_out / n_in) if n_in else 0.0,
        "frames_lost_to_lag_correction": int(lag_frames_lost),
        "frames_lost_to_dwell_trim": int(trim_frames_lost),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--write-video", action="store_true",
                         help="Actually decode+re-encode video and write a loadable LeRobotDataset "
                              "to dataset.out. Off by default: the state-level report runs on all "
                              "50 episodes cheaply, video re-encoding is the expensive step.")
    parser.add_argument("--max-write-episodes", type=int, default=10,
                         help="Cap on episodes physically re-encoded, per the plan's guidance to "
                              "process fewer episodes completely rather than many partially.")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    curated, report = run_pipeline(config)

    out_name = Path(args.config).stem
    (REPORTS / f"curation_report_{out_name}.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote reports/curation_report_{out_name}.json")

    if args.write_video:
        from pipeline.stages.write import write_curated_dataset

        write_episode_ids = sorted(curated.keys())[: args.max_write_episodes]
        subset = {ei: curated[ei] for ei in write_episode_ids}
        cameras = tuple(
            c for a in config.get("annotations", []) if a["name"] == "video_quality" for c in a.get("cameras", [])
        ) or ("cam_left_wrist",)
        # Curated datasets live on /data (large, regenerable build output), not in the repo.
        # Absolute paths are used as-is; a relative path stays repo-relative for portability.
        out_root = Path(config["dataset"]["out"])
        if not out_root.is_absolute():
            out_root = ROOT / out_root
        ds = write_curated_dataset(
            subset, report["fps"], out_root, f"local/{Path(config['dataset']['out']).name}", cameras=cameras
        )
        print(f"wrote LeRobotDataset with {len(subset)} episodes to {out_root}")
        print(f"episodes written: {write_episode_ids}")
