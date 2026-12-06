"""Collect spread-out grasp demonstrations around the latest 0 to 3 failures."""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from act_pipeline.collect_grasp_targets import TARGET_EPISODES, XY_RADIUS, YAW_RADIUS, target_layout
from act_pipeline.evaluate import SEED, SINGLE_CUBE_FLIP, cube_poses
from expert_flip_grasp import collect_grasp_flip
from expert_place import XY_JITTER, YAW_JITTER, save_episode
from expert_render import deferred_rendering
from sim import CUBES, Sim

FAILED_EPISODES = {SEED: (8,), 341728: (0, 2, 4, 6, 9)}
RETAINED = 46
TOTAL = 70
SPREAD_DIRECTIONS = ((-1, -1, -1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))
NEAR_BASE_DIRECTIONS = ((-1, -1, 1), (-1, 1, 1), (1, -1, -1), (1, 1, -1))
RADII = np.array((XY_JITTER, XY_JITTER, YAW_JITTER))
ATTEMPTS_PER_DIRECTION = 24
TILTED_PICKUP = {
    "pitch_offsets": tuple(map(math.radians, (10, 12, 14, 16, 18, 8, 6, 20, 22))),
    "yaw_offsets": tuple(map(math.radians, (0, -8, 8, -16, 16, -24, 24))),
    "hover_heights": (0.062, 0.073, 0.050),
}
LEVEL_TOUCHDOWN = {"set_pitch": 0.0, "max_pitch_trim": math.radians(22), "tilt_height": 0.092}


def retained_paths(previous):
    """All 40 original episodes and one exact and one varied episode per old target."""
    paths = sorted(previous.glob("episode_*"))
    if [p.name for p in paths] != [f"episode_{i:03d}" for i in range(70)]:
        raise ValueError(f"Expected the previous 70-episode dataset at {previous}")
    retained = paths[:40]
    for episode in TARGET_EPISODES:
        group = []
        for path in paths[40:]:
            meta = json.loads((path / "meta.json").read_text())
            if meta["source_eval_seed"] == SEED and meta["source_eval_episode"] == episode:
                group.append((path, meta))
        exact = [path for path, meta in group if meta["exact_start"]]
        variants = [(path, meta) for path, meta in group if not meta["exact_start"]]
        if len(exact) != 1 or len(variants) != 9:
            raise ValueError(f"Missing demonstrations for original target {episode}")

        def distance(pair):
            _, meta = pair
            xy = np.array(meta["offset_xy_m"]) / XY_RADIUS
            yaw = meta["offset_yaw_rad"] / YAW_RADIUS
            return float(xy @ xy + yaw**2)

        retained.extend((exact[0], max(variants, key=distance)[0]))
    return retained


def failed_starts(evaluations):
    starts = {}
    for seed, episodes in FAILED_EPISODES.items():
        evaluation = evaluations[seed]
        policy = evaluation["policies"][SINGLE_CUBE_FLIP]
        failures = {trial["episode"]: trial for trial in policy["trials"] if not trial["success"]}
        if evaluation["seed"] != seed or policy["cubes_on_table"] != 1 or tuple(sorted(failures)) != episodes:
            raise ValueError(f"Unexpected single-cube failures for seed {seed}")
        starts.update({(seed, episode): failures[episode] for episode in episodes})
    return starts


def grasp_options(seed, episode):
    if seed == 341728 and episode in (6, 9):
        turn = {**LEVEL_TOUCHDOWN, "refine_alignment": episode == 6}
        return TILTED_PICKUP, turn
    return None, None


def wide_episodes(sim, ik_data, starts):
    for (seed, episode), reference in starts.items():
        keyframe, number = target_layout(sim, episode, seed=seed)
        name = CUBES[number]
        if keyframe != reference["base_keyframe"] or cube_poses(sim, (name,)) != reference["initial_poses"]:
            raise ValueError(f"Initial pose for seed {seed}, episode {episode}, differs from the reference")
        pickup, turn = grasp_options(seed, episode)
        rng = np.random.default_rng([seed, episode, 8319])
        directions = NEAR_BASE_DIRECTIONS if (seed, episode) == (341728, 6) else SPREAD_DIRECTIONS
        for direction in directions:
            for attempt in range(ATTEMPTS_PER_DIRECTION):
                scale = 0.75 if attempt == 0 else rng.uniform(0.5, 1.0, size=3)
                offset = RADII * np.asarray(direction) * scale
                xy, yaw = offset[:2], float(offset[2])
                target_layout(sim, episode, xy, yaw, seed=seed)
                cube = sim.data.body(name)
                initial = {"center_m": cube.xpos.tolist(), "quaternion_wxyz": cube.xquat.tolist()}
                result = collect_grasp_flip(sim, ik_data, cube, pickup_options=pickup, turn_options=turn)
                if result is not None:
                    break
            else:
                raise RuntimeError(f"Could not collect seed {seed}, episode {episode}, direction {direction}")
            steps, motion = result
            yield steps, {
                "keyframe": keyframe,
                "cube": number,
                "face_from": 0,
                "face_to": 3,
                "cubes_on_table": 1,
                "initial_pose": initial,
                "source_eval_seed": seed,
                "source_eval_episode": episode,
                "exact_start": False,
                "offset_xy_m": xy.tolist(),
                "offset_yaw_rad": yaw,
                **motion,
            }


def validate_output(out):
    folders = sorted(out.glob("episode_*"))
    if not RETAINED <= len(folders) <= TOTAL or any(p.name != f"episode_{i:03d}" for i, p in enumerate(folders)):
        raise ValueError("Expected the retained episodes in a separate experiment folder")
    targets = []
    for i, path in enumerate(folders[:RETAINED]):
        meta = json.loads((path / "meta.json").read_text())
        if (meta["face_from"], meta["face_to"], meta["motion"], meta["cubes_on_table"]) != (0, 3, "grasp_tilt_set", 1):
            raise ValueError(f"Wrong episode type at {path}")
        if i >= 40:
            targets.append((meta["source_eval_seed"], meta["source_eval_episode"], meta["exact_start"]))
    expected = [(SEED, episode, exact) for episode in TARGET_EPISODES for exact in (True, False)]
    if targets != expected:
        raise ValueError("Expected one exact and one varied retained episode for each of the three targets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for seed in FAILED_EPISODES:
        parser.add_argument(f"--reference-{seed}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Experiment skill folder containing the 46 retained episodes")
    args = parser.parse_args()
    if args.out.resolve() == Path(SINGLE_CUBE_FLIP).resolve():
        parser.error("--out must be a separate experiment folder")
    validate_output(args.out)
    reports = {seed: json.loads(getattr(args, f"reference_{seed}").read_text()) for seed in FAILED_EPISODES}
    starts = failed_starts(reports)
    sim = Sim()
    try:
        ik_data = mujoco.MjData(sim.model)
        with deferred_rendering(sim) as render_steps:
            for i, (steps, meta) in enumerate(wide_episodes(sim, ik_data, starts), RETAINED):
                path = args.out / f"episode_{i:03d}"
                if path.exists():
                    if json.loads((path / "meta.json").read_text()) != meta:
                        raise ValueError(f"Existing episode differs from the planned episode at {path}")
                    continue
                save_episode(args.out, i, render_steps(steps), meta)
                print(f"{path.name}: seed {meta['source_eval_seed']}, episode {meta['source_eval_episode']}", flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
