"""Measure the 180-degree wrist-roll arc for the 0 to 2 fixed-approach experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from act_pipeline.collect_grasp_flips import FIXED_APPROACH_SKILL
from expert_place import CLOSED
from sim import JOINTS

PERIOD_DEG = 180.0
TRAINING_LIMIT_DEG = 20.0
EPISODES = 40


def covering_arc(angles):
    folded = np.sort(np.asarray(angles) % PERIOD_DEG)
    gaps = np.diff(np.append(folded, folded[0] + PERIOD_DEG))
    largest_gap = int(np.argmax(gaps))
    start = folded[(largest_gap + 1) % len(folded)]
    return float(PERIOD_DEG - gaps[largest_gap]), float(start), float(folded[largest_gap])


def check_episodes(folder):
    gripper = JOINTS.index("gripper")
    wrist_roll = JOINTS.index("wrist_roll")
    episodes = sorted(folder.glob("episode_*"))
    if [episode.name for episode in episodes] != [f"episode_{i:03d}" for i in range(EPISODES)]:
        raise ValueError(f"Expected {EPISODES} numbered demonstrations at {folder}")
    rows = []
    for i, episode in enumerate(episodes):
        meta = json.loads((episode / "meta.json").read_text())
        if (meta["face_from"], meta["face_to"], meta.get("fixed_approach")) != (0, 2, True):
            raise ValueError(f"Expected a fixed 0 to 2 grasp at {episode}")
        with np.load(episode / "steps.npz", allow_pickle=False) as data:
            actions, states = data["action"], data["qpos"]
        if actions.shape != states.shape or actions.ndim != 2 or actions.shape[1] != len(JOINTS):
            raise ValueError(f"Invalid joint arrays at {episode}")
        closed_steps = np.flatnonzero(np.isclose(actions[:, gripper], CLOSED, rtol=0, atol=1e-8))
        if not len(closed_steps) or int(closed_steps[0]) != meta["close_step"] or closed_steps[0] == 0:
            raise ValueError(f"Wrong first closing step at {episode}")
        close = int(closed_steps[0])
        roll_deg = float(np.degrees(states[close, wrist_roll]))
        if not np.isfinite(roll_deg):
            raise ValueError(f"Nonfinite wrist roll at {episode}")
        rows.append({
            "episode": i, "close_step": close, "wrist_roll_deg": roll_deg, "folded_deg": roll_deg % PERIOD_DEG,
        })
    arc, start, end = covering_arc([row["wrist_roll_deg"] for row in rows])
    return {
        "dataset_folder": FIXED_APPROACH_SKILL,
        "episodes": len(rows),
        "period_deg": PERIOD_DEG,
        "arc_deg": arc,
        "arc_start_deg": start,
        "arc_end_deg": end,
        "training_limit_deg": TRAINING_LIMIT_DEG,
        "training_allowed": arc <= TRAINING_LIMIT_DEG,
        "measurements": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Root containing data/flip/0_to_2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check_episodes(args.raw / FIXED_APPROACH_SKILL)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrist-roll arc {result['arc_deg']:.3f}°, training allowed: {result['training_allowed']}", flush=True)


if __name__ == "__main__":
    main()
