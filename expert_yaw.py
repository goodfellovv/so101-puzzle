"""Collect clockwise quarter-turns of a cube at its starting position."""

import math

import mujoco
import numpy as np

from expert_flip_grasp import DOWN, FlipIK, cube_between_open_jaws, grasp_waypoints, move_gripper
from expert_place import (
    CLOSED,
    CUBE_WIDTH,
    OPEN,
    attempt_limit,
    can_grasp,
    collect_dataset,
    dataset_parser,
    down_rotation,
    face_yaw,
    has_grasp,
    on_table,
    pick_and_set,
    prepare_target_cube,
    reset_scatter,
    table_height,
    top_face,
    yaw_error,
    yaw_of,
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


def turn_with_centered_wrist(sim, ik_data, cube, face):
    """Use the square's nearest jaw alignment and turn around the held cube center."""
    ik_data.qpos[:] = sim.data.qpos
    ik = FlipIK(sim.model, ik_data)
    start = cube.xpos.copy()
    table = table_height(sim)
    initial_yaw = face_yaw(cube, face)
    site = sim.data.site("gripperframe")
    candidates = []
    for offset in (0.0, DOWN, -DOWN, math.pi):
        jaw_yaw = initial_yaw + offset
        for above, pick, position in grasp_waypoints(
            ik, start, jaw_yaw - DOWN, table, sim.data.ctrl,
            pitch_offsets=(0.,), yaw_offsets=(0.,), edge_offsets=(0.,), openings=(OPEN,),
        ):
            if ik.limits[4, 0] + 0.1 <= pick[4] + TURN <= ik.limits[4, 1] - 0.1:
                candidates.append((above, pick, position))
    if not candidates:
        return None
    above, pick, position = min(candidates, key=lambda candidate: abs(candidate[1][4]))
    steps = []

    def stays_in_place():
        return top_face(cube) == face and np.linalg.norm(cube.xpos[:2] - start[:2]) <= MAX_CENTER_DRIFT

    def steady_on_table():
        return stays_in_place() and on_table(sim, cube) and yaw_error(face_yaw(cube, face), initial_yaw) <= math.radians(4)

    def held():
        return stays_in_place() and has_grasp(sim, cube)

    def held_in_air():
        return held() and not on_table(sim, cube)

    if not move_gripper(sim, steps, above, 17) or not move_gripper(sim, steps, pick, 9, check=steady_on_table):
        return None
    if not move_gripper(sim, steps, pick, 5, check=steady_on_table) or not cube_between_open_jaws(site, cube):
        return None
    if np.linalg.norm(site.xpos - position) > 0.003 or sim.data.joint("gripper").qpos[0] < OPEN - 0.1:
        return None
    closed = pick.copy()
    closed[-1] = CLOSED
    move_gripper(sim, steps, closed, 13, interpolate=False)
    if not held():
        return None
    lift = above.copy()
    lift[-1] = CLOSED
    if not move_gripper(sim, steps, lift, 10, check=held) or not held_in_air():
        return None

    site_rotation = site.xmat.reshape(3, 3)
    cube_offset = site_rotation.T @ (cube.xpos - site.xpos)
    start_jaw_yaw = yaw_of(site_rotation[:, 2])
    angle = math.remainder(initial_yaw + TURN - face_yaw(cube, face), math.tau)
    start_center = cube.xpos.copy()
    turn_center = np.array((*start[:2], start_center[2]))
    action = lift
    for tick in range(1, 33):
        fraction = tick / 32
        blend = fraction**2 * (3 - 2 * fraction)
        jaw_yaw = start_jaw_yaw + blend * angle
        center = start_center + blend * (turn_center - start_center)
        position = center - down_rotation(jaw_yaw) @ cube_offset
        action = ik.pick(position, DOWN, jaw_yaw, CLOSED, action)
        if action is None or not move_gripper(sim, steps, action, 1, check=held_in_air):
            return None
    if not move_gripper(sim, steps, action, 4, check=held_in_air):
        return None

    target_yaw = start_jaw_yaw + angle
    set_center = np.array((*start[:2], table + CUBE_WIDTH / 2 - 0.0004))
    set_position = set_center - down_rotation(target_yaw) @ cube_offset
    lowered = ik.pick(set_position, DOWN, target_yaw, CLOSED, action)
    if lowered is None or not move_gripper(sim, steps, lowered, 12, check=held):
        return None
    if not move_gripper(sim, steps, lowered, 4, check=held) or not on_table(sim, cube):
        return None
    released = lowered.copy()
    released[-1] = OPEN
    move_gripper(sim, steps, released, 10, interpolate=False)
    retreat = action.copy()
    retreat[-1] = OPEN
    if not move_gripper(sim, steps, retreat, 10, check=stays_in_place):
        return None
    if not on_table(sim, cube) or yaw_error(face_yaw(cube, face), initial_yaw + TURN) > YAW_TOLERANCE:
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
