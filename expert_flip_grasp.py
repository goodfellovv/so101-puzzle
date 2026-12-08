"""Pick up a single cube and turn an adjacent face upwards."""

import math
from itertools import product

import mujoco
import numpy as np

from expert_place import (
    CLOSED, CUBE_WIDTH, FIXED_JAW_CLEARANCE, GRASP_HEIGHT, OPEN, down_rotation, face_yaw,
    has_grasp, hold, on_table, table_height, top_face, upright, yaw_error,
)
from sim import FACE_NORMALS, JOINTS

DOWN = math.pi / 2
ALIGN_X, ALIGN_Z = 0.230, 0.073
SET_X, TILT_Z = 0.360, 0.085
TILT_ARC = 0.065
HOVER_HEIGHTS = (0.073, 0.062, 0.050)
PICK_PITCH_OFFSETS = tuple(map(math.radians, (0, 10, -10, 18, -18)))
PICK_YAW_OFFSETS = tuple(map(math.radians, (0, -8, 8, -16, 16)))
CLEARANCE_PITCH_OFFSETS = tuple(map(math.radians, (12, 14, 16, 8, 6, 20, 22, -12, -14, -20)))
CLEARANCE_YAW_OFFSETS = (*PICK_YAW_OFFSETS, -math.radians(24), math.radians(24))


class FlipIK:
    """Solve wrist pitch and roll together with a reachable gripperframe position."""

    def __init__(self, model, data):
        self.model = model
        self.data = data
        joints = [model.joint(name) for name in JOINTS]
        self.qpos = [joint.qposadr[0] for joint in joints]
        self.limits = np.array([model.actuator(name).ctrlrange for name in JOINTS])
        data.qpos[self.qpos] = 0
        mujoco.mj_kinematics(model, data)
        self.pan, self.lift, elbow, self.wrist, roll = data.xanchor[[joint.id for joint in joints[:-1]]].copy()
        site = data.site("gripperframe")
        self.wrist_to_roll = roll - self.wrist
        self.roll_to_site = site.xpos - roll
        self.neutral_yaw = math.atan2(site.xmat[5], site.xmat[8])
        upper = (elbow - self.lift)[[0, 2]]
        lower = (self.wrist - elbow)[[0, 2]]
        self.upper_length, self.lower_length = math.hypot(*upper), math.hypot(*lower)
        self.upper_angle = math.atan2(-upper[1], upper[0])
        self.lower_angle = math.atan2(-lower[1], lower[0])
        self.arm_root = model.body("base").id
        self.table = model.geom("table").id
        self.geom_roots = model.body_rootid[model.geom_bodyid]

    def site_offset(self, pitch, roll):
        c, s = math.cos(roll), math.sin(roll)
        x, y, z = self.wrist_to_roll + np.array((
            self.roll_to_site[0],
            c * self.roll_to_site[1] + s * self.roll_to_site[2],
            -s * self.roll_to_site[1] + c * self.roll_to_site[2],
        ))
        c, s = math.cos(pitch), math.sin(pitch)
        return np.array((c * x + s * z, y, -s * x + c * z))

    def azimuth(self, position, offset):
        x, y = position[:2] - self.pan[:2]
        lateral = self.wrist[1] + offset[1] - self.pan[1]
        radial = math.sqrt(max(0.0, x * x + y * y - lateral * lateral))
        return math.atan2(y, x) - math.atan2(lateral, radial), radial

    def pick(self, position, pitch, yaw, opening, seed):
        # Undo pan before converting the desired top-down jaw axis to wrist roll.
        azimuth = math.atan2(position[1] - self.pan[1], position[0] - self.pan[0])
        for _ in range(6):
            roll = math.remainder(yaw - azimuth - self.neutral_yaw, math.tau)
            offset = self.site_offset(pitch, roll)
            azimuth, radial = self.azimuth(position, offset)
        return self.solve(self.pan[0] + radial, position[2], pitch, roll, opening, seed, azimuth=azimuth)

    def solve(self, x, z, pitch, roll, opening, seed, *, azimuth=0.0):
        offset = self.site_offset(pitch, roll)
        x -= offset[0] + self.lift[0]
        z -= offset[2] + self.lift[2]
        upper, lower = self.upper_length, self.lower_length
        cosine = (x * x + z * z - upper**2 - lower**2) / (2 * upper * lower)
        if abs(cosine) > 1:
            return None
        bend = math.acos(cosine)
        solutions = []
        for angle in (bend, -bend):
            lift = math.atan2(-z, x) - math.atan2(lower * math.sin(angle), upper + lower * math.cos(angle))
            lift -= self.upper_angle
            elbow = angle + self.upper_angle - self.lower_angle
            action = np.array((-azimuth, lift, elbow, pitch - lift - elbow, roll, opening))
            if np.any(action < self.limits[:, 0]) or np.any(action > self.limits[:, 1]):
                continue
            self.data.qpos[self.qpos] = action
            mujoco.mj_fwdPosition(self.model, self.data)
            if not any(self.arm_collision(contact) for contact in self.data.contact):
                solutions.append(action)
        return min(solutions, key=lambda action: np.linalg.norm(action - seed), default=None)

    def arm_collision(self, contact):
        if contact.dist >= -0.0002:
            return False
        roots = self.geom_roots[contact.geom]
        return bool(np.all(roots == self.arm_root) or (self.table in contact.geom and self.arm_root in roots))


def grasp_waypoints(
    ik, start, yaw, table, parked, pitch_offsets=PICK_PITCH_OFFSETS, yaw_offsets=PICK_YAW_OFFSETS, *,
    edge_offsets=(0.0, 0.010), openings=(OPEN, 1.35), grasp_height=GRASP_HEIGHT,
):
    for edge_offset, pitch_offset, yaw_offset in product(edge_offsets, pitch_offsets, yaw_offsets):
        pitch = DOWN + pitch_offset
        jaw_yaw = yaw + DOWN + yaw_offset
        rotation = down_rotation(jaw_yaw)
        pick = start + edge_offset * rotation[:, 1] - FIXED_JAW_CLEARANCE * rotation[:, 2]
        pick[2] += grasp_height
        for opening in openings:
            grip = ik.pick(pick, pitch, jaw_yaw, opening, parked)
            if grip is None:
                continue
            ray = ik.data.site("gripperframe").xmat.reshape(3, 3)[:, 0].copy()
            for height in HOVER_HEIGHTS:
                hover = pick + (table + height - pick[2]) / ray[2] * ray
                above = ik.pick(hover, pitch, jaw_yaw, opening, grip)
                if above is not None and abs(above[4] - grip[4]) < math.pi:
                    yield above, grip, pick
                    break


def move_gripper(sim, steps, target, ticks, *, check=None, interpolate=True):
    start = steps[-1][1] if steps else sim.data.ctrl.copy()
    for index in range(1, ticks + 1):
        fraction = index / ticks
        blend = fraction**2 * (3 - 2 * fraction) if interpolate else 1
        action = start + blend * (target - start)
        action[-1] = target[-1]
        if not hold(sim, action, steps, ticks=1, check=check):
            return False
    return True


def wrist_attitude(ik, site, cube, face):
    cube_normal = cube.xmat.reshape(3, 3) @ FACE_NORMALS[face]
    local_normal = site.xmat.reshape(3, 3).T @ cube_normal
    roll_delta = math.atan2(local_normal[2], local_normal[1])
    pitch = -math.asin(float(np.clip(local_normal[0], -1, 1)))
    return -DOWN - ik.neutral_yaw + roll_delta, pitch, roll_delta


def cube_between_open_jaws(site, cube):
    down, across, closing = site.xmat.reshape(3, 3).T @ (cube.xpos - site.xpos)
    return 0.003 < down < 0.018 and abs(across) < 0.019 and abs(closing) < 0.009


def top_down_grasp_yaw(cube, target_face):
    normal = cube.xmat.reshape(3, 3) @ FACE_NORMALS[target_face]
    return math.atan2(normal[1], normal[0]) - math.pi


def flip_with_grasp(
    sim, ik, cube, above, pick, pick_position, face_from=0, face_to=3, *,
    clearance=False, pickup_hold_ticks=3, side_approach=None,
):
    steps = []
    start = cube.xpos.copy()
    start_yaw = face_yaw(cube, face_from)
    table = table_height(sim)
    site = sim.data.site("gripperframe")

    def unturned_on_table():
        return (
            np.linalg.norm(cube.xpos[:2] - start[:2]) <= 0.0025
            and yaw_error(face_yaw(cube, face_from), start_yaw) <= math.radians(4)
            and upright(cube, face_from) and on_table(sim, cube)
        )

    def grasped():
        return has_grasp(sim, cube)

    def held_in_air():
        return grasped() and not on_table(sim, cube)

    if side_approach is None:
        move_gripper(sim, steps, above, 17)
    else:
        move_gripper(sim, steps, side_approach, 15)
        if not move_gripper(sim, steps, above, 8, check=unturned_on_table):
            return None
    if not move_gripper(sim, steps, pick, 9, check=unturned_on_table):
        return None
    if not move_gripper(sim, steps, pick, pickup_hold_ticks, check=unturned_on_table):
        return None
    # The fingers have descended past the cube's top with the jaws still apart.
    if np.linalg.norm(site.xpos - pick_position) > 0.003 or sim.data.joint("gripper").qpos[0] < pick[-1] - 0.1:
        return None
    legacy = (face_from, face_to) == (0, 3)
    if not legacy and not cube_between_open_jaws(site, cube):
        return None
    close_step = len(steps)
    pickup_rotation = cube.xmat.reshape(3, 3).T @ site.xmat.reshape(3, 3)
    closed = pick.copy()
    closed[-1] = CLOSED
    move_gripper(sim, steps, closed, 13, interpolate=False)
    if not grasped():
        return None

    lift = above.copy()
    lift[-1] = CLOSED
    if not move_gripper(sim, steps, lift, 9, check=grasped) or not held_in_air() or not upright(cube, face_from):
        return None
    lift_step = len(steps) - 1
    lifted_rotation = cube.xmat.reshape(3, 3).T @ site.xmat.reshape(3, 3)
    # Align in the arm's front plane, accounting for the pose of the cube in the jaws.
    roll, end_pitch, roll_delta = wrist_attitude(ik, site, cube, face_to)
    max_pitch_trim = math.radians(22 if clearance else 15)
    if abs(roll_delta) > math.radians(22) or abs(end_pitch) > max_pitch_trim:
        return None
    aligned = ik.solve(ALIGN_X, table + ALIGN_Z, DOWN + end_pitch, roll, CLOSED, lift)
    if aligned is None or not move_gripper(sim, steps, aligned, 17, check=held_in_air):
        return None
    if clearance:
        # Re-measure the held cube after the arm has swung into the turning plane.
        roll, end_pitch, roll_delta = wrist_attitude(ik, site, cube, face_to)
        if abs(roll_delta) > math.radians(22) or abs(end_pitch) > max_pitch_trim:
            return None
        aligned = ik.solve(ALIGN_X, table + ALIGN_Z, DOWN + end_pitch, roll, CLOSED, aligned)
    if aligned is None or not move_gripper(sim, steps, aligned, 3, check=held_in_air):
        return None

    tilt_step = len(steps)
    down_axis = site.xmat.reshape(3, 3)[:, 0].copy()
    tilt_height = 0.092 if clearance else TILT_Z
    action = aligned
    for tick in range(1, 35):
        fraction = tick / 34
        blend = fraction**2 * (3 - 2 * fraction)
        x = ALIGN_X + blend * (SET_X - ALIGN_X)
        z = ALIGN_Z + blend * (tilt_height - ALIGN_Z) + TILT_ARC * math.sin(math.pi * blend)
        pitch = end_pitch + (1 - blend) * DOWN
        action = ik.solve(x, table + z, pitch, roll, CLOSED, action)
        if action is None or not move_gripper(sim, steps, action, 1, check=held_in_air):
            return None
    if not move_gripper(sim, steps, action, 3, check=held_in_air) or not upright(cube, face_to):
        return None
    tilt_end_step = len(steps) - 1
    tilt_cosine = down_axis @ site.xmat.reshape(3, 3)[:, 0]
    wrist_turn = math.degrees(math.acos(float(np.clip(tilt_cosine, -1, 1))))
    if abs(wrist_turn - 90) > 3:
        return None

    # Lower the held cube by its measured height, with a small allowance for table contact.
    set_z = site.xpos[2] + table + CUBE_WIDTH / 2 - cube.xpos[2]
    set_pitch = end_pitch
    if clearance:
        # Level the wrist to clear the table, compensating for the cube's lowest corner.
        set_pitch = 0.0
        ray = site.xmat.reshape(3, 3)[:, 0]
        correction = math.atan2(ray[2], ray[0])
        vertical = np.array((-math.sin(correction), 0.0, math.cos(correction)))
        half_height = CUBE_WIDTH / 2 * np.abs(vertical @ cube.xmat.reshape(3, 3)).sum()
        set_z = table + half_height - vertical @ (cube.xpos - site.xpos) - 0.0004
    lowered = ik.solve(SET_X, set_z, set_pitch, roll, CLOSED, action)
    if lowered is None or not move_gripper(sim, steps, lowered, 11, check=grasped):
        return None
    if not move_gripper(sim, steps, lowered, 3, check=grasped) or not on_table(sim, cube):
        return None
    if not legacy and top_face(cube) != face_to:
        return None
    release_step = len(steps)
    released = lowered.copy()
    released[-1] = OPEN
    move_gripper(sim, steps, released, 8, interpolate=False)
    retreat = ik.solve(SET_X - 0.022, table + 0.049, set_pitch, roll, OPEN, released)
    if retreat is None:
        return None
    if side_approach is None:
        move_gripper(sim, steps, retreat, 9)
        move_gripper(sim, steps, retreat, 4)
    else:
        move_gripper(sim, steps, retreat, 7)
    if not upright(cube, face_to) or not on_table(sim, cube):
        return None
    normal_z = cube.xmat.reshape(3, 3)[2] @ FACE_NORMALS[face_to]
    return steps, {
        "motion": "grasp_tilt_set",
        "close_step": close_step,
        "lift_step": lift_step,
        "pickup_rotation_in_cube": pickup_rotation.tolist(),
        "lifted_rotation_in_cube": lifted_rotation.tolist(),
        "tilt_start_step": tilt_step,
        "tilt_end_step": tilt_end_step,
        "wrist_turn_deg": wrist_turn,
        "release_step": release_step,
        "final_tilt_deg": math.degrees(math.acos(float(np.clip(normal_z, -1, 1)))),
    }


def collect_grasp_flip(sim, ik_data, cube, face_from=0, face_to=3, *, fixed_approach=False):
    if fixed_approach and (face_from, face_to) != (0, 2):
        raise ValueError("The fixed approach is for face 0 to face 2")
    initial = mujoco.MjData(sim.model)
    mujoco.mj_copyData(initial, sim.model, sim.data)
    ik_data.qpos[:] = initial.qpos
    ik = FlipIK(sim.model, ik_data)
    start, table = cube.xpos.copy(), table_height(sim)
    # Point site +Y towards the face that should be lifted to the top by wrist pitch.
    legacy = (face_from, face_to) == (0, 3)
    if legacy:
        yaw = face_yaw(cube, 0)
    else:
        yaw = top_down_grasp_yaw(cube, face_to)
    pickup_options = {}
    if fixed_approach:
        # Keep the same top-down orientation and the same jaw offset in the cube frame.
        pickup_angles = [((0.0,), (0.0,), False)]
        pickup_options = {"edge_offsets": (0.0,), "openings": (OPEN,)}
    else:
        pickup_angles = [(PICK_PITCH_OFFSETS, PICK_YAW_OFFSETS, False)]
    if not legacy and not fixed_approach:
        pickup_angles.append((CLEARANCE_PITCH_OFFSETS, CLEARANCE_YAW_OFFSETS, True))
    for pitch_offsets, yaw_offsets, clearance in pickup_angles:
        waypoints = grasp_waypoints(ik, start, yaw, table, initial.ctrl, pitch_offsets, yaw_offsets, **pickup_options)
        for above, pick, pick_position in waypoints:
            mujoco.mj_copyData(sim.data, sim.model, initial)
            result = flip_with_grasp(
                sim, ik, cube, above, pick, pick_position, face_from, face_to, clearance=clearance,
            )
            if result is not None:
                return result
    return None
