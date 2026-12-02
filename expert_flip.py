"""Collect episodes that tip a cube from face 0 onto an adjacent face."""

import argparse
import math
from itertools import product
from pathlib import Path
from random import choice, randrange

import mujoco
import numpy as np

from expert_place import (
    ATTEMPTS_PER_EPISODE,
    CLOSED,
    CUBE_WIDTH,
    JOINT_SETTLE,
    JOINT_TOLERANCE,
    MAX_HOLD,
    MIN_HOLD,
    OPEN,
    down_rotation,
    face_zero_up,
    save_episode,
    solve_ik,
    waypoint_actions,
    yaw_of,
)
from sim import CUBES, FACE_NORMALS, JOINTS, KEYFRAMES, MIN_NORMAL_Z, ROUNDING_TOLERANCE, Sim


TARGET_FACES = (2, 3, 4, 5)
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


def flip_plan(sim, ik_data, cube, face_to):
    model = sim.model
    rotation = cube.xmat.reshape(3, 3)
    outward = rotation @ FACE_NORMALS[face_to]
    push = np.r_[-outward[:2] / np.linalg.norm(outward[:2]), 0.0]
    edge = cube.xpos + (CUBE_WIDTH / 2) * (outward + rotation[:, 2])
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

    table_top = sim.data.geom("table").xpos[2] + model.geom("table").size[2]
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


def hold(sim, action, steps, ticks=None):
    """Wait for a free move to settle, or hold a push for a prescribed duration."""
    previous = np.array([sim.data.joint(name).qpos[0] for name in JOINTS])
    for tick in range(MAX_HOLD if ticks is None else ticks):
        frames, qpos, _ = sim.step(action)
        steps.append((frames, action, qpos))
        if ticks is None and tick + 1 >= MIN_HOLD:
            arrived = np.max(np.abs(qpos - action)) <= JOINT_TOLERANCE
            stopped = np.max(np.abs(qpos - previous)) <= JOINT_SETTLE
            if arrived and stopped:
                return True
        previous = qpos
    return ticks is not None


def landed(sim, cube, face_to):
    normal_z = FACE_NORMALS @ cube.xmat.reshape(3, 3)[2]
    target_z = normal_z[face_to]
    if target_z < MIN_NORMAL_Z - ROUNDING_TOLERANCE or np.count_nonzero(normal_z >= target_z) != 1:
        return False

    table = sim.model.geom("table")
    table_pose = sim.data.geom(table.id)
    center_local = table_pose.xmat.reshape(3, 3).T @ (cube.xpos - table_pose.xpos)
    if np.any(np.abs(center_local[:2]) > table.size[:2]):
        return False
    support = {table.id, sim.model.geom(f"{cube.name}_collision").id}
    return any(set(contact.geom) == support for contact in sim.data.contact)


def collect_episode(sim, ik_data, keyframe, cube_number, face_to):
    sim.reset(keyframe)
    cube = sim.data.body(CUBES[cube_number])
    if face_to not in TARGET_FACES or not face_zero_up(cube):
        return None
    plan = flip_plan(sim, ik_data, cube, face_to)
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
    return steps if landed(sim, cube, face_to) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("data/flip"))
    parser.add_argument("--max-attempts", type=int, help="total attempt limit (default: 20 per requested episode)")
    args = parser.parse_args()
    if args.episodes < 1 or (args.max_attempts is not None and args.max_attempts < 1):
        parser.error("--episodes and --max-attempts must be positive")
    limit = args.max_attempts if args.max_attempts is not None else ATTEMPTS_PER_EPISODE * args.episodes

    sim = Sim()
    saved = attempts = index = 0
    try:
        ik_data = mujoco.MjData(sim.model)
        for attempts in range(1, limit + 1):
            keyframe = choice(KEYFRAMES)
            cube = randrange(len(CUBES))
            face_to = choice(TARGET_FACES)
            steps = collect_episode(sim, ik_data, keyframe, cube, face_to)
            if steps is None:
                continue
            args.out.mkdir(parents=True, exist_ok=True)
            while (args.out / f"episode_{index:03d}").exists():
                index += 1
            meta = dict(keyframe=keyframe, cube=cube, face_from=0, face_to=face_to)
            save_episode(args.out, index, steps, meta)
            saved += 1
            index += 1
            if saved == args.episodes:
                break
    finally:
        sim.close()

    print(f"Попыток {attempts}, успешных эпизодов {saved} из {args.episodes}.")
    return 0 if saved == args.episodes else 1


if __name__ == "__main__":
    raise SystemExit(main())
