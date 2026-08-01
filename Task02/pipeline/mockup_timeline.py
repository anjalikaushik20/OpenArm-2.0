"""Step 3 deliverable: a screenshot mockup of the custom annotator this task recommends —
4 camera panes + speed/gripper/effort traces on one shared, scrubbable timebase. Built from
real episode-0 data (not a fake illustration): the traces are the actual state/effort/weak-label
arrays, and the camera panes are decoded frames at the scrub position shown.
"""
import sys
from pathlib import Path

import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.compat import LeRobotDataset
from pipeline.weak_labels import LEFT_ARM, RIGHT_ARM, motion_phases

SNAPSHOT = Path("/data/akaush39/open_arm/hf_cache/datasets--lerobot--aloha_static_coffee/"
                 "snapshots/b144896feb1f37398a862927b22cd3abdf005a6b")
REPORTS = Path(__file__).resolve().parent.parent / "reports"
FIGS = REPORTS / "figs"
SCRUB_FRAME = 780  # mid right-arm transport of the dripper basket -- an interesting moment
EPISODE = 0
EPISODE_LEN = 1100

CAMERAS = ["cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"]
PHASE_COLORS = {
    "idle": "#888888", "reach": "#4C72B0", "grasp": "#C44E52", "transport": "#55A868",
    "place_release": "#DD8452", "retreat": "#8172B2", "independent": "#cccccc",
    "lead_follow": "#937860", "handoff": "#e377c2",
}


def grab_frame(cam, frame_idx):
    path = SNAPSHOT / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
    target = EPISODE * EPISODE_LEN + frame_idx
    with av.open(str(path)) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i == target:
                return frame.to_ndarray(format="rgb24")
            if i > target:
                break
    return None


if __name__ == "__main__":
    import json
    weak = json.loads((REPORTS / "weak_labels.json").read_text())
    ep = weak["episodes"][str(EPISODE)]

    ds = LeRobotDataset("lerobot/aloha_static_coffee")
    fps = ds.fps
    cols_to_drop = [c for c in ds.hf_dataset.column_names if c.startswith("observation.images")]
    df = ds.hf_dataset.remove_columns(cols_to_drop).to_pandas()
    S = np.stack(df["observation.state"].to_numpy())
    E = np.stack(df["observation.effort"].to_numpy())
    epi = df["episode_index"].to_numpy()
    s0, e0 = S[epi == EPISODE], E[epi == EPISODE]

    _, left_speed = motion_phases(s0, LEFT_ARM, fps)
    _, right_speed = motion_phases(s0, RIGHT_ARM, fps)
    left_grip, right_grip = s0[:, 6], s0[:, 13]
    left_effort_mag = np.linalg.norm(e0[:, :7], axis=1)
    right_effort_mag = np.linalg.norm(e0[:, 7:], axis=1)
    n = len(s0)

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 4, height_ratios=[2, 0.35, 1.6], hspace=0.5, wspace=0.15)

    for i, cam in enumerate(CAMERAS):
        ax = fig.add_subplot(gs[0, i])
        img = grab_frame(cam, SCRUB_FRAME)
        if img is not None:
            ax.imshow(img)
        ax.set_title(cam, fontsize=10)
        ax.axis("off")

    ax_seg = fig.add_subplot(gs[1, :])
    for track_i, (name, segs) in enumerate([("left", ep["left_arm"]), ("right", ep["right_arm"]), ("coord", ep["coordination"])]):
        for s in segs:
            ax_seg.barh(track_i, s["end_frame"] - s["start_frame"] + 1, left=s["start_frame"],
                        color=PHASE_COLORS.get(s["phase"], "#333333"), edgecolor="white", linewidth=0.3)
    ax_seg.set_yticks([0, 1, 2], ["left_arm", "right_arm", "coord"], fontsize=8)
    ax_seg.set_xlim(0, n)
    ax_seg.axvline(SCRUB_FRAME, color="red", linewidth=1.5)
    ax_seg.set_xticks([])

    ax_trace = fig.add_subplot(gs[2, :])
    t = np.arange(n)
    ax_trace.plot(t, left_grip, label="left_gripper", color="#4C72B0")
    ax_trace.plot(t, right_grip, label="right_gripper", color="#DD8452")
    ax_trace.plot(t, left_speed / left_speed.max(), label="left_speed (norm)", color="#55A868", alpha=0.6)
    ax_trace.plot(t, right_speed / right_speed.max(), label="right_speed (norm)", color="#8172B2", alpha=0.6)
    failure_frames = ep["candidate_failure_frames"]
    if failure_frames:
        ax_trace.scatter(failure_frames, [1.05] * len(failure_frames), marker="v", color="red",
                          s=15, label="candidate_failure (torque spike)")
    ax_trace.axvline(SCRUB_FRAME, color="red", linewidth=1.5, label=f"scrub @ frame {SCRUB_FRAME}")
    ax_trace.set_xlim(0, n)
    ax_trace.set_xlabel("frame")
    ax_trace.legend(loc="upper left", fontsize=7, ncol=3)
    ax_trace.set_title("gripper / speed / candidate-failure traces (shared timebase with segment track above)", fontsize=9)

    fig.suptitle(f"Custom annotator mockup — episode {EPISODE}, scrub frame {SCRUB_FRAME}\n"
                 "(4 camera panes + gripper/speed/effort traces + weak-label segments, one shared timeline)",
                 fontsize=11)
    fig.savefig(FIGS / "annotator_mockup.png", dpi=140, bbox_inches="tight")
    print(f"wrote {FIGS / 'annotator_mockup.png'}")
