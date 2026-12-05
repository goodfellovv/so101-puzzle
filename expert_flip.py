"""Collect adjacent-face cube flips, including the isolated 0 to 3 grasp."""

import math
from functools import partial
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

from expert_flip_grasp import collect_grasp_flip
from expert_place import (
    CLOSED,
    CUBE_WIDTH,
    OPEN,
    attempt_limit,
    collect_dataset,
    dataset_parser,
    down_rotation,
    hold,
    on_table,
    prepare_target_cube,
    reset_scatter,
    solve_ik,
    table_height,
    top_face,
    upright,
    waypoint_actions,
    yaw_of,
)
from sim import CUBES, FACE_NORMALS, JOINTS, Sim


FLIP_PAIRS = ((0, 2), (0, 3), (0, 4), (0, 5), (2, 1), (3, 1), (4, 1), (5, 1))
UP = np.array((0.0, 0.0, 1.0))
HOVER_HEIGHTS = (0.066, 0.060, 0.054, 0.051)
YAW_OFFSETS = tuple(map(math.radians, (90, -90, 180, 0, 45, -45, 135, -135)))
APPROACH_GAP = 0.010
TIP_DEPTH = 0.009
TIP_SETBACK = 0.001
STROKE_ANGLES = tuple(map(math.radians, (0, 8, 16, 24, 32, 40, 48, 55)))
PUSH_TICKS = 6
RETREAT_LIFTS = (0.012, 0.008, 0.005)
TIP_OVER_NORMAL_Z = 0.8
FALL_TICKS = 12


def closed_tip_offset(model, data):
    """Midpoint of the closed fingertips in gripperframe coordinates."""
    data.joint("gripper").qpos[:] = CLOSED
    mujoco.mj_kinematics(model, data)
    site = data.site("gripperframe")
    fixed = data.geom("fixed_jaw_sph_tip1").xpos
    moving = data.geom("moving_jaw_sph_tip1").xpos
    return site.xmat.reshape(3, 3).T @ ((fixed + moving) / 2 - site.xpos)


def retreat_action(model, ik_data, position, yaw, seed):
    for lift in RETREAT_LIFTS:
        action = solve_ik(model, ik_data, position + lift * UP, yaw, CLOSED, seed)
        if action is not None:
            return action
    return None


def flip_plan(sim, ik_data, cube, face_from, face_to):
    model = sim.model
    rotation = cube.xmat.reshape(3, 3)
    outward = rotation @ FACE_NORMALS[face_to]
    push = np.r_[-outward[:2] / np.linalg.norm(outward[:2]), 0.0]
    start_normal = rotation @ FACE_NORMALS[face_from]
    edge = cube.xpos + (CUBE_WIDTH / 2) * (outward + start_normal)
    start = edge - APPROACH_GAP * push - TIP_DEPTH * UP

    # Push inward on the target face's upper edge, about the opposite bottom edge.
    # The upper edge rises along an arc until the cube tips past its balance point.
    pivot = edge + CUBE_WIDTH * (push - UP)
    stroke = []
    for angle in STROKE_ANGLES:
        sin_angle, cos_angle = math.sin(angle), math.cos(angle)
        travel = CUBE_WIDTH * (sin_angle - cos_angle) - TIP_SETBACK
        height = CUBE_WIDTH * (sin_angle + cos_angle) - TIP_DEPTH
        stroke.append(pivot + travel * push + height * UP)

    table_top = table_height(sim)
    parked = np.array([sim.data.joint(name).qpos[0] for name in JOINTS])
    ik_data.qpos[:] = sim.data.qpos
    tip_offset = closed_tip_offset(model, ik_data)
    for offset, hover in product(YAW_OFFSETS, HOVER_HEIGHTS):
        yaw = yaw_of(outward) + offset
        site_offset = down_rotation(yaw) @ tip_offset
        entry = start - site_offset
        above = entry.copy()
        above[2] = table_top + hover
        approach = [
            (above, yaw, OPEN),
            (above, yaw, CLOSED),
            ((above + entry) / 2, yaw, CLOSED),
            (entry, yaw, CLOSED),
        ]
        points = [tip - site_offset for tip in stroke]
        waypoints = approach + [(point, yaw, CLOSED) for point in points]
        actions = waypoint_actions(model, ik_data, waypoints, parked)
        if actions is None:
            continue
        retreat = retreat_action(model, ik_data, points[-1], yaw, actions[-1])
        if retreat is not None:
            return actions[:len(approach)], list(zip(points, actions[len(approach):])), yaw, retreat
    return None


def park_other_cubes(sim, cube_number):
    """Keep the selected cube on the table and move the others beyond both cameras."""
    offstage_x = 1 + 2 * sim.model.vis.map.zfar * sim.model.stat.extent
    for index, name in enumerate(CUBES):
        if index != cube_number:
            sim.data.joint(f"{name}_free").qpos[0] = offstage_x + index
    mujoco.mj_forward(sim.model, sim.data)


def collect_episode(sim, ik_data, keyframe, cube_number, face_from, face_to, *, rng=None, single_cube=False):
    pair = (face_from, face_to)
    if pair not in FLIP_PAIRS or (single_cube and pair != (0, 3)):
        return None
    rng = np.random.default_rng(rng)
    reset_scatter(sim, keyframe, rng)
    cube = sim.data.body(CUBES[cube_number])
    meta = dict(keyframe=keyframe, cube=cube_number, face_from=face_from, face_to=face_to)
    if single_cube:
        park_other_cubes(sim, cube_number)
        meta["cubes_on_table"] = 1
        meta["initial_pose"] = {"center_m": cube.xpos.tolist(), "quaternion_wxyz": cube.xquat.tolist()}
        if not upright(cube, 0):
            return None
        result = collect_grasp_flip(sim, ik_data, cube)
        if result is None:
            return None
        steps, motion = result
        return steps, {**meta, **motion}
    if face_from != 0 and prepare_target_cube(sim, cube, rng, source_face=face_from) is None:
        return None
    if top_face(cube) != face_from:
        return None
    plan = flip_plan(sim, ik_data, cube, face_from, face_to)
    if plan is None:
        return None
    approach, stroke, yaw, retreat = plan

    steps = []
    for action in approach:
        if not hold(sim, action, steps):
            return None
    for position, action in stroke:
        hold(sim, action, steps, ticks=PUSH_TICKS)
        normal_z = cube.xmat.reshape(3, 3)[2] @ FACE_NORMALS[face_to]
        if normal_z >= TIP_OVER_NORMAL_Z:
            lift = retreat_action(sim.model, ik_data, position, yaw, action)
            if lift is not None:
                retreat = lift
                break

    if not hold(sim, retreat, steps):
        return None
    hold(sim, retreat, steps, ticks=FALL_TICKS)
    if not upright(cube, face_to) or not on_table(sim, cube):
        return None
    return steps, meta


def main():
    parser = dataset_parser(__doc__, "data/flip")
    parser.set_defaults(out=None)
    parser.add_argument("--face-from", type=int)
    parser.add_argument("--face-to", type=int)
    parser.add_argument("--single-cube", action="store_true", help="collect the isolated 0 to 3 grasp experiment")
    args = parser.parse_args()
    limit = attempt_limit(parser, args)
    pair = (args.face_from, args.face_to)
    if pair != (None, None) and pair not in FLIP_PAIRS:
        parser.error("give both faces for a flip from 0 to 2–5 or from 2–5 to 1")
    if args.single_cube and pair != (0, 3):
        parser.error("--single-cube requires --face-from 0 --face-to 3")
    pairs = FLIP_PAIRS if pair == (None, None) else (pair,)
    out = args.out or Path("outputs/flip-0-to-3-grasp/raw/data/flip" if args.single_cube else "data/flip")
    if args.single_cube and (out / "0_to_3").resolve() == Path("data/flip/0_to_3").resolve():
        parser.error("--single-cube needs an output folder separate from data/flip/0_to_3")
    collect = partial(collect_episode, single_cube=args.single_cube)

    sim = Sim()
    try:
        ik_data = mujoco.MjData(sim.model)
        saved = sum(
            collect_dataset(
                sim, ik_data, out / f"{face_from}_to_{face_to}", args.episodes, limit,
                collect, face_from, face_to,
            )
            for face_from, face_to in pairs
        )
    finally:
        sim.close()
    return 0 if saved == args.episodes * len(pairs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
