"""Collect single-cube pick, turn and place episodes from the SO-101 scene."""

import argparse
import json
import math
from itertools import product
from pathlib import Path
from random import choice, randrange, uniform
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image

from sim import (
    CAMERAS,
    CELL_CENTERS,
    CUBES,
    FACE_NORMALS,
    JOINTS,
    KEYFRAMES,
    MIN_NORMAL_Z,
    POSITION_TOLERANCE,
    ROUNDING_TOLERANCE,
    YAW_TOLERANCE,
    Sim,
)


# Gripper actuator ctrlrange in scene/assets/so101/arm.xml, in radians.
OPEN = 1.74533
CLOSED = -0.17453
CUBE_WIDTH = 0.040
GRASP_HEIGHT = 0.009
FIXED_JAW_CLEARANCE = 0.0015
HOVER_HEIGHTS = (0.073, 0.068, 0.062)
RELEASE_BIAS = 0.0014
JOINT_TOLERANCE = 0.008
JOINT_SETTLE = 0.003
MIN_HOLD = 3
MAX_HOLD = 45
ATTEMPTS_PER_EPISODE = 20


def gripper_opening(model, data):
    joint = model.joint("gripper")
    low, high = model.actuator("gripper").ctrlrange
    data.qpos[joint.qposadr[0]] = np.clip(np.clip(OPEN, low, high), *joint.range)
    mujoco.mj_kinematics(model, data)
    fixed = data.geom("fixed_jaw_sph_tip1")
    moving = data.geom("moving_jaw_sph_tip1")
    closing_axis = data.site("gripperframe").xmat.reshape(3, 3)[:, 2]
    tip_radii = model.geom_size[[fixed.id, moving.id], 0].sum()
    return (moving.xpos - fixed.xpos) @ closing_axis - tip_radii


def down_rotation(yaw):
    # Site +X points along the fingers and +Z points from the fixed jaw to the moving jaw.
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(((0.0, -s, c), (0.0, c, s), (-1.0, 0.0, 0.0)))


def solve_ik(model, data, position, yaw, opening, seed):
    """Solve a top-down gripperframe pose on scratch MuJoCo data."""
    joints = [model.joint(name) for name in JOINTS]
    qpos = [joint.qposadr[0] for joint in joints]
    data.qpos[qpos] = 0
    mujoco.mj_kinematics(model, data)
    pan, lift, elbow, wrist, roll = data.xanchor[[joint.id for joint in joints[:-1]]]
    site = data.site("gripperframe")
    neutral = site.xmat.reshape(3, 3)
    # Undo the offset from the wrist roll pivot to the site at the target orientation.
    roll_target = position + down_rotation(yaw) @ neutral.T @ (roll - site.xpos)
    x, y = roll_target[:2] - pan[:2]
    lateral = roll[1] - pan[1]
    if x * x + y * y <= lateral * lateral:
        return None
    radial = math.sqrt(x * x + y * y - lateral * lateral)
    azimuth = math.atan2(y, x) - math.atan2(lateral, radial)
    roll_angle = math.remainder(yaw - azimuth - math.atan2(neutral[1, 2], neutral[2, 2]), math.tau)

    # The three pitch joints share a plane. With the hand pointing down, the
    # wrist-to-roll link is vertical in that plane, leaving a two-link triangle.
    x = radial - (lift[0] - pan[0])
    z = roll_target[2] + (roll[0] - wrist[0]) - lift[2]
    upper = (elbow - lift)[[0, 2]]
    lower = (wrist - elbow)[[0, 2]]
    upper_length = math.hypot(*upper)
    lower_length = math.hypot(*lower)
    cosine = (x * x + z * z - upper_length**2 - lower_length**2) / (2 * upper_length * lower_length)
    if abs(cosine) > 1:
        return None
    bend = math.acos(cosine)
    upper_angle = math.atan2(-upper[1], upper[0])
    lower_angle = math.atan2(-lower[1], lower[0])
    limits = np.array([model.actuator(name).ctrlrange for name in JOINTS])
    arm_root = model.body("base").id
    geom_roots = model.body_rootid[model.geom_bodyid]
    solutions = []
    for angle in (bend, -bend):
        lift_angle = math.atan2(-z, x) - math.atan2(
            lower_length * math.sin(angle), upper_length + lower_length * math.cos(angle)
        ) - upper_angle
        elbow_angle = angle + upper_angle - lower_angle
        wrist_angle = math.pi / 2 - lift_angle - elbow_angle
        action = np.array((-azimuth, lift_angle, elbow_angle, wrist_angle, roll_angle, opening))
        if np.any(action < limits[:, 0]) or np.any(action > limits[:, 1]):
            continue
        data.qpos[qpos] = action
        mujoco.mj_fwdPosition(model, data)
        if not any(contact.dist < 0 and np.all(geom_roots[contact.geom] == arm_root) for contact in data.contact):
            solutions.append(action)
    return min(solutions, key=lambda action: np.linalg.norm(action - seed), default=None)


def has_grasp(sim, cube):
    """Both jaws touch the selected cube."""
    jaw_bodies = {sim.model.body(name).id for name in ("gripper", "moving_jaw_so101_v1")}
    touching = set()
    for contact in sim.data.contact:
        body1, body2 = sim.model.geom_bodyid[contact.geom]
        if body1 == cube.id:
            touching.add(body2)
        if body2 == cube.id:
            touching.add(body1)
    return jaw_bodies <= touching


def waypoint_actions(model, ik_data, waypoints, seed):
    actions = []
    for position, yaw, opening in waypoints:
        action = solve_ik(model, ik_data, position, yaw, opening, seed)
        if action is None or abs(action[4] - seed[4]) > math.pi:
            return None
        actions.append(action)
        seed = action
    return actions


def move(sim, cube, actions, steps):
    for action in actions:
        previous = np.array([sim.data.joint(name).qpos[0] for name in JOINTS])
        closing = action[-1] == CLOSED
        for tick in range(MAX_HOLD):
            frames, qpos, _ = sim.step(action)
            steps.append((frames, action, qpos))
            arm_ready = np.max(np.abs(qpos[:-1] - action[:-1])) <= JOINT_TOLERANCE
            stopped = np.max(np.abs(qpos - previous)) <= JOINT_SETTLE
            if tick + 1 >= MIN_HOLD and arm_ready and stopped:
                # A cube stops the jaws before they reach the empty CLOSED angle.
                if closing and has_grasp(sim, cube):
                    break
                if abs(qpos[-1] - action[-1]) <= JOINT_TOLERANCE:
                    if closing:
                        return False
                    break
            previous = qpos
        else:
            return False
    return True


def yaw_of(axis):
    return math.atan2(axis[1], axis[0])


def face_zero_up(cube):
    normal_z = FACE_NORMALS @ cube.xmat.reshape(3, 3)[2]
    return normal_z.argmax() == 0


def placed(cube, center, target_yaw):
    rotation = cube.xmat.reshape(3, 3)
    yaw_error = math.remainder(yaw_of(rotation[:, 0]) - target_yaw, math.tau)
    return (
        np.linalg.norm(cube.xpos[:2] - center[:2]) <= POSITION_TOLERANCE + ROUNDING_TOLERANCE
        and face_zero_up(cube)
        and rotation[2, 2] >= MIN_NORMAL_Z - ROUNDING_TOLERANCE
        and abs(yaw_error) <= YAW_TOLERANCE + ROUNDING_TOLERANCE
    )


def collect_episode(sim, ik_data, keyframe, cube_number, cell_number, target_yaw):
    sim.reset(keyframe)
    cube = sim.data.body(CUBES[cube_number])
    if not face_zero_up(cube):
        return None

    area = sim.data.body("assembly_area")
    cell_offset = np.array((*CELL_CENTERS[cell_number], 0.0))
    center = area.xpos + area.xmat.reshape(3, 3) @ cell_offset
    center[2] += CUBE_WIDTH / 2
    start = cube.xpos.copy()
    cube_yaw = yaw_of(cube.xmat.reshape(3, 3)[:, 0])
    turn = math.remainder(target_yaw - cube_yaw, math.tau)
    parked = np.array([sim.data.joint(name).qpos[0] for name in JOINTS])
    ik_data.qpos[:] = sim.data.qpos
    # Try each face-aligned approach to this square, with lower hovers as needed.
    for height, offset in product(HOVER_HEIGHTS, (0.0, math.pi / 2, -math.pi / 2, math.pi)):
        pick_yaw = cube_yaw + offset
        pick = start - FIXED_JAW_CLEARANCE * down_rotation(pick_yaw)[:, 2]
        pick[2] += GRASP_HEIGHT
        above_pick = pick.copy()
        above_pick[2] = height
        above_place = center.copy()
        above_place[2] = height
        mid_pick = (above_pick + pick) / 2
        pick_waypoints = [
            (above_pick, pick_yaw, OPEN),
            (mid_pick, pick_yaw, OPEN),
            (pick, pick_yaw, OPEN),
            (pick, pick_yaw, CLOSED),
            (mid_pick, pick_yaw, CLOSED),
            (above_pick, pick_yaw, CLOSED),
        ]
        pick_actions = waypoint_actions(sim.model, ik_data, pick_waypoints, parked)
        if pick_actions is None:
            continue
        transfer = [
            ((above_pick + above_place) / 2, pick_yaw + turn / 2, CLOSED),
            (above_place, pick_yaw + turn, CLOSED),
        ]
        if waypoint_actions(sim.model, ik_data, transfer, pick_actions[-1]) is not None:
            break
    else:
        return None

    steps = []
    if not move(sim, cube, pick_actions, steps) or cube.xpos[2] - start[2] < 0.03:
        return None

    site = sim.data.site("gripperframe")
    site_rotation = site.xmat.reshape(3, 3)
    cube_offset = site_rotation.T @ (cube.xpos - site.xpos)
    current_yaw = yaw_of(site_rotation[:, 2])
    turn = math.remainder(target_yaw - yaw_of(cube.xmat.reshape(3, 3)[:, 0]), math.tau)
    place_yaw = current_yaw + turn
    rotation = down_rotation(place_yaw)
    # Compensate for the small shift toward the moving jaw on release.
    place = center - rotation @ cube_offset - RELEASE_BIAS * rotation[:, 2]
    above_place = place.copy()
    above_place[2] = height
    mid_place = (above_place + place) / 2
    place_waypoints = [
        ((above_pick + above_place) / 2, current_yaw + turn / 2, CLOSED),
        (above_place, place_yaw, CLOSED),
        (mid_place, place_yaw, CLOSED),
        (place, place_yaw, CLOSED),
        (place, place_yaw, OPEN),
        (mid_place, place_yaw, OPEN),
        (above_place, place_yaw, OPEN),
    ]
    place_actions = waypoint_actions(sim.model, ik_data, place_waypoints, pick_actions[-1])
    if place_actions is None or not move(sim, cube, place_actions, steps):
        return None
    return steps if placed(cube, center, target_yaw) else None


def save_episode(out, index, steps, meta):
    destination = out / f"episode_{index:03d}"
    with TemporaryDirectory(dir=out, prefix=".episode_") as temporary:
        episode = Path(temporary) / "episode"
        episode.mkdir()
        for tick, (frames, _, _) in enumerate(steps):
            folder = episode / f"step_{tick:06d}"
            folder.mkdir()
            for camera in CAMERAS:
                Image.fromarray(frames[camera]).save(folder / f"{camera}.png")
        _, actions, qpos = zip(*steps)
        np.savez(episode / "steps.npz", action=np.stack(actions), qpos=np.stack(qpos))
        (episode / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        episode.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("data/place"))
    parser.add_argument("--max-attempts", type=int, help="total attempt limit (default: 20 per requested episode)")
    args = parser.parse_args()
    if args.episodes < 1 or (args.max_attempts is not None and args.max_attempts < 1):
        parser.error("--episodes and --max-attempts must be positive")
    limit = args.max_attempts if args.max_attempts is not None else ATTEMPTS_PER_EPISODE * args.episodes

    sim = Sim()
    saved = attempts = index = 0
    try:
        ik_data = mujoco.MjData(sim.model)
        width = gripper_opening(sim.model, ik_data)
        if width <= CUBE_WIDTH:
            print(f"Губки раскрываются на {width * 1000:.1f} мм, для захвата нужно больше 40 мм.")
        else:
            for attempts in range(1, limit + 1):
                keyframe = choice(KEYFRAMES)
                cube = randrange(len(CUBES))
                cell = randrange(len(CELL_CENTERS))
                target_yaw = uniform(-math.pi, math.pi)
                steps = collect_episode(sim, ik_data, keyframe, cube, cell, target_yaw)
                if steps is None:
                    continue
                args.out.mkdir(parents=True, exist_ok=True)
                while (args.out / f"episode_{index:03d}").exists():
                    index += 1
                meta = dict(keyframe=keyframe, cube=cube, cell=cell, target_yaw=target_yaw)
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
