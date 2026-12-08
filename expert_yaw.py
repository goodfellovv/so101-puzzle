"""Collect clockwise quarter-turns of a cube at its starting position."""

import math

import mujoco
import numpy as np

from expert_place import (
    CUBE_WIDTH,
    attempt_limit,
    can_grasp,
    collect_dataset,
    dataset_parser,
    face_yaw,
    on_table,
    pick_and_set,
    prepare_target_cube,
    reset_scatter,
    table_height,
    top_face,
    yaw_error,
)
from sim import CUBES, ROUNDING_TOLERANCE, YAW_TOLERANCE, Sim


TURN = -math.pi / 2
MAX_CENTER_DRIFT = 0.020


def turn_in_place(sim, ik_data, cube, face):
    yaw_before = face_yaw(cube, face)
    center = cube.xpos.copy()
    center[2] = table_height(sim) + CUBE_WIDTH / 2

    def stays_in_place():
        return (
            top_face(cube) == face
            and np.linalg.norm(cube.xpos[:2] - center[:2]) <= MAX_CENTER_DRIFT + ROUNDING_TOLERANCE
        )

    steps = pick_and_set(sim, ik_data, cube, center, face, turn=TURN, check=stays_in_place)
    if steps is None or not on_table(sim, cube):
        return None
    if yaw_error(face_yaw(cube, face), yaw_before + TURN) > YAW_TOLERANCE + ROUNDING_TOLERANCE:
        return None
    return steps


def collect_episode(sim, ik_data, keyframe, cube_number, *, rng=None):
    rng = np.random.default_rng(rng)
    reset_scatter(sim, keyframe, rng)
    cube = sim.data.body(CUBES[cube_number])
    if prepare_target_cube(sim, cube, rng, turn=True) is None:
        return None
    face = top_face(cube)
    yaw_before = face_yaw(cube, face)
    steps = turn_in_place(sim, ik_data, cube, face)
    if steps is None:
        return None
    return steps, dict(keyframe=keyframe, cube=cube_number, face_up=face, yaw_before=yaw_before)


def main():
    parser = dataset_parser(__doc__, "data/yaw")
    args = parser.parse_args()
    limit = attempt_limit(parser, args)
    sim = Sim()
    try:
        ik_data = mujoco.MjData(sim.model)
        if not can_grasp(sim.model, ik_data):
            return 1
        saved = collect_dataset(sim, ik_data, args.out, args.episodes, limit, collect_episode)
    finally:
        sim.close()
    return 0 if saved == args.episodes else 1


if __name__ == "__main__":
    raise SystemExit(main())
