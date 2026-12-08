"""Extend the fixed 0 to 2 grasp dataset with 20 separated far starts."""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from act_pipeline.collect_grasp_flips import FIXED_APPROACH_SKILL
from act_pipeline.layout import sample_layout
from expert_flip_grasp import collect_grasp_flip
from expert_place import face_yaw, save_episode, upright
from expert_render import deferred_rendering
from sim import CUBES, Sim

ORIGINAL_EPISODES = 40
COLLECTION_SEED = 5103344
MIN_SPACING_M = 0.010
X_RANGE_M = (0.240, 0.300)
# The outer Y positions use smaller X to keep the vertical approach reachable.
HALF_ZONE_ANCHORS = (
    (0.248, 0.020), (0.270, 0.020), (0.292, 0.022),
    (0.253, 0.052), (0.287, 0.055), (0.249, 0.083),
    (0.278, 0.086), (0.254, 0.115), (0.249, 0.143), (0.248, 0.167),
)
ANCHORS = tuple((x, sign * y) for sign in (-1, 1) for x, y in HALF_ZONE_ANCHORS)


def far_layout(sim, anchor, layout_seed):
    rng = np.random.default_rng(layout_seed)
    keyframe, number = sample_layout(sim, FIXED_APPROACH_SKILL, rng, single_cube=True)
    name = CUBES[number]
    joint = sim.data.joint(f"{name}_free")
    start = sim.model.joint(f"{name}_free").qposadr[0]
    nominal = sim.model.key(keyframe).qpos[start:start + 7]
    displacement = joint.qpos[:2] - nominal[:2]
    joint.qpos[:2] = np.asarray(anchor) + displacement
    mujoco.mj_forward(sim.model, sim.data)
    cube = sim.data.body(name)
    nominal_rotation = np.empty(9)
    mujoco.mju_quat2Mat(nominal_rotation, nominal[3:])
    nominal_yaw = math.atan2(nominal_rotation[3], nominal_rotation[0])
    return keyframe, number, displacement, math.remainder(face_yaw(cube, 0) - nominal_yaw, math.tau)


def collect_far_episode(sim, ik_data, index, centers, limit):
    anchor = ANCHORS[index - ORIGINAL_EPISODES]
    rng = np.random.default_rng([COLLECTION_SEED, index])
    for attempt in range(1, limit + 1):
        layout_seed = int(rng.integers(2**63))
        keyframe, number, offset_xy, offset_yaw = far_layout(sim, anchor, layout_seed)
        cube = sim.data.body(CUBES[number])
        xy = cube.xpos[:2]
        if not X_RANGE_M[0] <= xy[0] <= X_RANGE_M[1]:
            continue
        if any(np.linalg.norm(xy - center) < MIN_SPACING_M for center in centers) or not upright(cube, 0):
            continue
        meta = {
            "keyframe": keyframe,
            "cube": number,
            "face_from": 0,
            "face_to": 2,
            "cubes_on_table": 1,
            "layout_seed": layout_seed,
            "collection_seed": COLLECTION_SEED,
            "layout_attempt": attempt,
            "initial_pose": {"center_m": cube.xpos.tolist(), "quaternion_wxyz": cube.xquat.tolist()},
            "fixed_approach": True,
            "anchor_xy_m": list(anchor),
            "offset_xy_m": offset_xy.tolist(),
            "offset_yaw_rad": offset_yaw,
        }
        result = collect_grasp_flip(sim, ik_data, cube, 0, 2, fixed_approach=True)
        if result is not None:
            steps, motion = result
            return steps, {**meta, **motion}
    raise RuntimeError(f"No successful grasp for far start {index} at {anchor} after {limit} attempts")


def retained_centers(out):
    centers = []
    for index, path in enumerate(sorted(out.glob("episode_*")), ORIGINAL_EPISODES):
        meta = json.loads((path / "meta.json").read_text())
        if (
            index - ORIGINAL_EPISODES >= len(ANCHORS) or path.name != f"episode_{index:03d}"
            or meta.get("collection_seed") != COLLECTION_SEED
            or meta.get("anchor_xy_m") != list(ANCHORS[index - ORIGINAL_EPISODES])
            or not meta.get("fixed_approach")
        ):
            raise ValueError(f"Unexpected episode in far output folder {path}")
        centers.append(np.asarray(meta["initial_pose"]["center_m"][:2]))
    return centers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/flip-0-to-2-fixed-approach-far/new"))
    parser.add_argument("--max-attempts", type=int, default=120, help="Attempt limit for each far anchor")
    args = parser.parse_args()
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")
    out = args.out / FIXED_APPROACH_SKILL
    legacy = Path(__file__).resolve().parents[1] / "data/flip"
    if out.resolve().is_relative_to(legacy.resolve()):
        parser.error("Choose an experiment output outside data/flip")
    out.mkdir(parents=True, exist_ok=True)
    centers = retained_centers(out)
    sim = Sim()
    try:
        ik_data = mujoco.MjData(sim.model)
        with deferred_rendering(sim) as render_steps:
            for index in range(ORIGINAL_EPISODES + len(centers), ORIGINAL_EPISODES + len(ANCHORS)):
                steps, meta = collect_far_episode(sim, ik_data, index, centers, args.max_attempts)
                save_episode(out, index, render_steps(steps), meta)
                center = np.asarray(meta["initial_pose"]["center_m"][:2])
                centers.append(center)
                print(f"{FIXED_APPROACH_SKILL}: saved episode {index:03d} at {center} (attempt {meta['layout_attempt']})",
                      flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
