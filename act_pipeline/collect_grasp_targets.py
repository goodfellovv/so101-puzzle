"""Augment the original grasp dataset around the three failed 0 to 3 layouts."""

import argparse
import json
import math
import shutil
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from act_pipeline.evaluate import SEED, SINGLE_CUBE_FLIP, cube_poses, evaluation_rng, sample_single_cube_layout
from expert_flip_grasp import collect_grasp_flip
from expert_place import save_episode
from expert_render import deferred_rendering
from sim import CUBES, Sim

TARGET_EPISODES = (3, 5, 9)
DEMOS_PER_START = 10
BASE_EPISODES = 40
XY_RADIUS = 0.003
YAW_RADIUS = math.radians(3)
JITTER_ATTEMPTS = 80
OCTANTS = tuple(product((-1, 1), repeat=3))

# Adjust the open approach and the airborne path for the different arm clearances.
PICKUP_OPTIONS = {
    3: {"pitch_offsets": tuple(map(math.radians, (-10, -8, -12, -6, -14)))},
    5: {"pitch_offsets": tuple(map(math.radians, (10, 8, 12, 14, 6))),
        "hover_heights": (0.062, 0.073, 0.050)},
    9: {"edge_offsets": (0.010, 0.0)},
}
TURN_OPTIONS = {
    3: {"align_xz": (0.205, 0.059), "tilt_arc": 0.055},
    5: {"set_pitch": 0.0},
}


def reference_starts(reference):
    policy = reference["policies"][SINGLE_CUBE_FLIP]
    if reference["seed"] != SEED or policy["cubes_on_table"] != 1:
        raise ValueError(f"Expected the original single-cube evaluation with seed {SEED}")
    trials = {trial["episode"]: trial for trial in policy["trials"]}
    starts = {episode: trials[episode] for episode in TARGET_EPISODES}
    if any(trial["success"] for trial in starts.values()):
        raise ValueError("The reference evaluation must contain the three failed grasps")
    return starts


def target_layout(sim, episode, offset_xy=(0.0, 0.0), offset_yaw=0.0, *, seed=SEED):
    rng = evaluation_rng(SINGLE_CUBE_FLIP, seed, episode)
    keyframe, cube_number = sample_single_cube_layout(sim, SINGLE_CUBE_FLIP, rng)
    name = CUBES[cube_number]
    joint = sim.data.joint(f"{name}_free")
    joint.qpos[:2] += offset_xy
    half_angle = offset_yaw / 2
    rotation = np.array((math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)))
    mujoco.mju_mulQuat(joint.qpos[3:], rotation, joint.qpos[3:].copy())
    mujoco.mj_forward(sim.model, sim.data)
    return keyframe, cube_number


def targeted_episodes(sim, ik_data, starts):
    for episode, reference in starts.items():
        offsets = np.random.default_rng([SEED, episode, 30509])
        for variant in range(DEMOS_PER_START):
            exact = variant == 0
            for _ in range(1 if exact else JITTER_ATTEMPTS):
                if exact:
                    offset = np.zeros(3)
                elif variant <= len(OCTANTS):
                    offset = offsets.random(3) * OCTANTS[variant - 1]
                else:
                    offset = offsets.uniform(-1, 1, size=3)
                xy, yaw = offset[:2] * XY_RADIUS, float(offset[2] * YAW_RADIUS)
                keyframe, number = target_layout(sim, episode, xy, yaw)
                name = CUBES[number]
                if exact and (keyframe != reference["base_keyframe"] or
                              cube_poses(sim, (name,)) != reference["initial_poses"]):
                    raise ValueError(f"Initial pose for episode {episode} differs from the reference")
                cube = sim.data.body(name)
                initial = {"center_m": cube.xpos.tolist(), "quaternion_wxyz": cube.xquat.tolist()}
                result = collect_grasp_flip(
                    sim, ik_data, cube, pickup_options=PICKUP_OPTIONS[episode], turn_options=TURN_OPTIONS.get(episode),
                )
                if result is not None:
                    break
            else:
                raise RuntimeError(f"Could not collect episode {episode}, variation {variant}")
            steps, motion = result
            yield steps, {
                "keyframe": keyframe,
                "cube": number,
                "face_from": 0,
                "face_to": 3,
                "cubes_on_table": 1,
                "initial_pose": initial,
                "source_eval_seed": SEED,
                "source_eval_episode": episode,
                "exact_start": exact,
                "offset_xy_m": xy.tolist(),
                "offset_yaw_rad": yaw,
                **motion,
            }


def original_episodes(base):
    paths = sorted(base.glob("episode_*"))
    if [p.name for p in paths] != [f"episode_{i:03d}" for i in range(BASE_EPISODES)]:
        raise ValueError(f"Expected the 40 original grasp episodes at {base}")
    for path in paths:
        meta = json.loads((path / "meta.json").read_text())
        if (meta["face_from"], meta["face_to"], meta["motion"], meta["cubes_on_table"]) != (0, 3, "grasp_tilt_set", 1):
            raise ValueError(f"Wrong episode type at {path}")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-eval", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="Raw folder with the original 40 0 to 3 grasps")
    parser.add_argument("--out", type=Path, required=True, help="New raw 0 to 3 skill folder")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve() == Path(SINGLE_CUBE_FLIP).resolve():
        parser.error("--out must be a new experiment folder")
    starts = reference_starts(json.loads(args.reference_eval.read_text()))
    base_episodes = original_episodes(args.base)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=f".{args.out.name}-", dir=args.out.parent) as temp:
        raw = Path(temp) / args.out.name
        raw.mkdir()
        for episode in base_episodes:
            shutil.copytree(episode, raw / episode.name)
        sim = Sim()
        try:
            ik_data = mujoco.MjData(sim.model)
            with deferred_rendering(sim) as render_steps:
                for index, (steps, meta) in enumerate(targeted_episodes(sim, ik_data, starts), BASE_EPISODES):
                    save_episode(raw, index, render_steps(steps), meta)
                    print(f"episode_{index:03d}: source episode {meta['source_eval_episode']}, "
                          f"exact={meta['exact_start']}", flush=True)
        finally:
            sim.close()
        raw.rename(args.out)


if __name__ == "__main__":
    main()
