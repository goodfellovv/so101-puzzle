"""Collect single-cube transfers into cells with the initial orientation held."""

import argparse
import json
import math
from itertools import product
from pathlib import Path
from random import choice, randrange
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image

from expert_render import deferred_rendering
from sim import (
    CAMERAS,
    CELL_CENTERS,
    CUBES,
    FACE_NORMALS,
    FACE_RIGHT,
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
CARDINAL_YAWS = (0.0, math.pi / 2, math.pi, -math.pi / 2)
XY_JITTER = 0.008
YAW_JITTER = math.radians(8)
SETUP_CLEARANCE = 0.001
SETUP_SETTLE_TIME = 0.3
OTHER_CUBE_DRIFT = 0.0001
OTHER_CUBE_MIN_QUAT_DOT = math.cos(math.radians(0.5) / 2)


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


def can_grasp(model, data):
    width = gripper_opening(model, data)
    if width > CUBE_WIDTH:
        return True
    print(f"Губки раскрываются на {width * 1000:.1f} мм, для захвата нужно больше 40 мм.")
    return False


def yaw_of(axis):
    return math.atan2(axis[1], axis[0])


def yaw_error(actual, expected):
    return abs(math.remainder(actual - expected, math.tau))


def face_yaw(cube, face):
    return yaw_of(cube.xmat.reshape(3, 3) @ FACE_RIGHT[face])


def top_face(cube):
    return int(np.argmax(FACE_NORMALS @ cube.xmat.reshape(3, 3)[2]))


def upright(cube, face):
    normal_z = cube.xmat.reshape(3, 3)[2] @ FACE_NORMALS[face]
    return top_face(cube) == face and normal_z >= MIN_NORMAL_Z - ROUNDING_TOLERANCE


def table_height(sim):
    return sim.data.geom("table").xpos[2] + sim.model.geom("table").size[2]


def cell_center(sim, cell):
    area = sim.data.body("assembly_area")
    center = area.xpos + area.xmat.reshape(3, 3) @ np.array((*CELL_CENTERS[cell], 0.0))
    center[2] = table_height(sim) + CUBE_WIDTH / 2
    return center


def on_table(sim, cube):
    table = sim.model.geom("table")
    pose = sim.data.geom(table.id)
    center_local = pose.xmat.reshape(3, 3).T @ (cube.xpos - pose.xpos)
    if np.any(np.abs(center_local[:2]) > table.size[:2]):
        return False
    support = {table.id, sim.model.geom(f"{cube.name}_collision").id}
    return any(set(contact.geom) == support for contact in sim.data.contact)


def prepare_cube(sim, cube, face, yaw):
    """Set one freejoint before the episode and wait for an untouched landing."""
    normal, right = FACE_NORMALS[face], FACE_RIGHT[face]
    # Express the cube in the selected face's right, up and normal axes.
    face_basis = np.stack((right, np.cross(normal, right), normal))
    c, s = math.cos(yaw), math.sin(yaw)
    world_basis = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
    rotation = world_basis @ face_basis
    model, data = sim.model, sim.data
    joint = data.joint(f"{cube.name}_free")
    joint.qpos[2] = table_height(sim) + CUBE_WIDTH / 2 + SETUP_CLEARANCE
    mujoco.mju_mat2Quat(joint.qpos[3:], rotation.ravel())
    joint.qvel[:] = 0
    mujoco.mj_forward(model, data)

    arm_root = model.body("base").id
    geom_roots = model.body_rootid[model.geom_bodyid]
    for _ in range(math.ceil(SETUP_SETTLE_TIME / model.opt.timestep)):
        mujoco.mj_step(model, data)
        roots = geom_roots[data.contact.geom]
        if np.any(np.any(roots == arm_root, axis=1) & np.any(roots == cube.id, axis=1)):
            return False
    mujoco.mj_forward(model, data)
    return upright(cube, face) and on_table(sim, cube)


def reset_scatter(sim, keyframe, rng):
    """Reset and perturb all four cubes before preparing a skill's target cube."""
    sim.reset(keyframe)
    for name in CUBES:
        joint = sim.data.joint(f"{name}_free")
        joint.qpos[:2] += rng.uniform(-XY_JITTER, XY_JITTER, size=2)
        half_angle = rng.uniform(-YAW_JITTER, YAW_JITTER) / 2
        offset = np.array((math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)))
        mujoco.mju_mulQuat(joint.qpos[3:], offset, joint.qpos[3:].copy())
    mujoco.mj_forward(sim.model, sim.data)


def prepare_target_cube(sim, cube, rng, *, source_face=None, turn=False):
    if source_face is not None:
        face, yaw = source_face, face_yaw(cube, 0)
    else:
        face = int(rng.integers(len(FACE_NORMALS)))
        yaw = rng.uniform(-math.pi, math.pi) if turn else rng.choice(CARDINAL_YAWS)
    if prepare_cube(sim, cube, face, yaw):
        return face, yaw
    return None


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


def hold(sim, action, steps, *, cube=None, ticks=None, check=None):
    """Hold until settled, or for a fixed number of ticks during a push."""
    previous = np.array([sim.data.joint(name).qpos[0] for name in JOINTS])
    grasping = cube is not None and action[-1] == CLOSED
    for tick in range(MAX_HOLD if ticks is None else ticks):
        frames, qpos, _ = sim.step(action)
        steps.append((frames, action, qpos))
        if check is not None and not check():
            return False
        if ticks is None and tick + 1 >= MIN_HOLD:
            arm_ready = np.max(np.abs(qpos[:-1] - action[:-1])) <= JOINT_TOLERANCE
            stopped = np.max(np.abs(qpos - previous)) <= JOINT_SETTLE
            if arm_ready and stopped:
                # The cube stops the jaws before they reach the empty CLOSED angle.
                if grasping and has_grasp(sim, cube):
                    return True
                if abs(qpos[-1] - action[-1]) <= JOINT_TOLERANCE:
                    return not grasping
        previous = qpos
    return ticks is not None


def move(sim, cube, actions, steps, check=None):
    return all(hold(sim, action, steps, cube=cube, check=check) for action in actions)


def pick_and_set(sim, ik_data, cube, center, face, turn=0.0, check=None):
    """Grasp, lift, carry and set down a cube, with an optional turn while lifted."""
    start = cube.xpos.copy()
    cube_yaw = face_yaw(cube, face)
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
    if not move(sim, cube, pick_actions, steps, check) or cube.xpos[2] - start[2] < 0.03:
        return None

    site = sim.data.site("gripperframe")
    site_rotation = site.xmat.reshape(3, 3)
    cube_offset = site_rotation.T @ (cube.xpos - site.xpos)
    place_yaw = pick_yaw + turn
    rotation = down_rotation(place_yaw)
    # Compensate for the small shift toward the moving jaw on release.
    place = center - rotation @ cube_offset - RELEASE_BIAS * rotation[:, 2]
    above_place = place.copy()
    above_place[2] = height
    mid_yaw = pick_yaw + turn / 2
    mid_carry = (cube.xpos + center) / 2 - down_rotation(mid_yaw) @ cube_offset
    mid_carry[2] = height
    mid_place = (above_place + place) / 2
    place_waypoints = [
        (mid_carry, mid_yaw, CLOSED),
        (above_place, place_yaw, CLOSED),
        (mid_place, place_yaw, CLOSED),
        (place, place_yaw, CLOSED),
        (place, place_yaw, OPEN),
        (mid_place, place_yaw, OPEN),
        (above_place, place_yaw, OPEN),
    ]
    place_actions = waypoint_actions(sim.model, ik_data, place_waypoints, pick_actions[-1])
    if place_actions is None or not move(sim, cube, place_actions, steps, check):
        return None
    return steps


def collect_episode(sim, ik_data, keyframe, cube_number, cell_number, *, rng=None):
    rng = np.random.default_rng(rng)
    reset_scatter(sim, keyframe, rng)
    cube = sim.data.body(CUBES[cube_number])
    prepared = prepare_target_cube(sim, cube, rng)
    if prepared is None:
        return None
    face, yaw = prepared
    yaw_before = face_yaw(cube, face)
    if yaw_error(yaw_before, yaw) > ROUNDING_TOLERANCE:
        return None

    center = cell_center(sim, cell_number)
    others = [sim.data.body(name) for name in CUBES if name != cube.name]
    other_poses = [(body.xpos.copy(), body.xquat.copy()) for body in others]

    def orientation_and_neighbors_ok():
        return (
            top_face(cube) == face
            and yaw_error(face_yaw(cube, face), yaw_before) <= YAW_TOLERANCE + ROUNDING_TOLERANCE
            and all(
                np.linalg.norm(body.xpos - position) <= OTHER_CUBE_DRIFT
                and abs(body.xquat @ quaternion) >= OTHER_CUBE_MIN_QUAT_DOT
                for body, (position, quaternion) in zip(others, other_poses)
            )
        )

    steps = pick_and_set(sim, ik_data, cube, center, face, check=orientation_and_neighbors_ok)
    if steps is None or not upright(cube, face) or not on_table(sim, cube):
        return None
    if np.linalg.norm(cube.xpos[:2] - center[:2]) > POSITION_TOLERANCE + ROUNDING_TOLERANCE:
        return None
    return steps, dict(keyframe=keyframe, cube=cube_number, cell=cell_number, face_up=face, yaw=yaw)


def save_episode(out, index, steps, meta):
    destination = out / f"episode_{index:03d}"
    with TemporaryDirectory(dir=out, prefix=".episode_") as temporary:
        episode = Path(temporary) / "episode"
        episode.mkdir()
        actions, qpos = [], []
        for tick, (frames, action, joints) in enumerate(steps):
            folder = episode / f"step_{tick:06d}"
            folder.mkdir()
            for camera in CAMERAS:
                Image.fromarray(frames[camera]).save(folder / f"{camera}.png")
            actions.append(action)
            qpos.append(joints)
        np.savez(episode / "steps.npz", action=np.stack(actions), qpos=np.stack(qpos))
        (episode / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        episode.rename(destination)


def dataset_parser(description, out):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path(out))
    parser.add_argument(
        "--max-attempts", type=int, help="attempt limit per folder (20 per requested episode by default)"
    )
    return parser


def attempt_limit(parser, args):
    if args.episodes < 1 or (args.max_attempts is not None and args.max_attempts < 1):
        parser.error("--episodes and --max-attempts must be positive")
    return args.max_attempts if args.max_attempts is not None else ATTEMPTS_PER_EPISODE * args.episodes


def collect_dataset(sim, ik_data, out, episodes, limit, collect, *skill_args):
    out.mkdir(parents=True, exist_ok=True)
    saved = index = 0
    seeds = np.random.default_rng()
    with deferred_rendering(sim) as render_steps:
        for attempts in range(1, limit + 1):
            keyframe = choice(KEYFRAMES)
            cube = randrange(len(CUBES))
            layout_seed = int(seeds.integers(2**63))
            result = collect(sim, ik_data, keyframe, cube, *skill_args, rng=layout_seed)
            if result is None:
                continue
            steps, meta = result
            while (out / f"episode_{index:03d}").exists():
                index += 1
            save_episode(out, index, render_steps(steps), {**meta, "layout_seed": layout_seed})
            saved += 1
            print(f"{out}/episode_{index:03d} ({saved}/{episodes}, попытка {attempts})", flush=True)
            index += 1
            if saved == episodes:
                break
    print(f"{out} — попыток {attempts}, успешных эпизодов {saved} из {episodes}.", flush=True)
    return saved


def main():
    parser = dataset_parser(__doc__, "data/place")
    parser.add_argument("--cell", type=int, choices=range(len(CELL_CENTERS)), help="all four cells by default")
    args = parser.parse_args()
    limit = attempt_limit(parser, args)
    cells = range(len(CELL_CENTERS)) if args.cell is None else (args.cell,)
    sim = Sim()
    try:
        ik_data = mujoco.MjData(sim.model)
        if not can_grasp(sim.model, ik_data):
            return 1
        saved = sum(
            collect_dataset(sim, ik_data, args.out / f"cell_{cell}", args.episodes, limit, collect_episode, cell)
            for cell in cells
        )
    finally:
        sim.close()
    return 0 if saved == args.episodes * len(cells) else 1


if __name__ == "__main__":
    raise SystemExit(main())
