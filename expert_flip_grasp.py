"""Pick up and turn a single cube from face 0 to face 3."""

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
    ik, start, yaw, table, parked, *, edge_offsets=(0.0, 0.010), pitch_offsets=PICK_PITCH_OFFSETS,
    yaw_offsets=PICK_YAW_OFFSETS, hover_heights=HOVER_HEIGHTS,
):
    for edge_offset, pitch_offset, yaw_offset in product(edge_offsets, pitch_offsets, yaw_offsets):
        pitch = DOWN + pitch_offset
        jaw_yaw = yaw + DOWN + yaw_offset
        rotation = down_rotation(jaw_yaw)
        pick = start + edge_offset * rotation[:, 1] - FIXED_JAW_CLEARANCE * rotation[:, 2]
        pick[2] += GRASP_HEIGHT
        for opening in (OPEN, 1.35):
            grip = ik.pick(pick, pitch, jaw_yaw, opening, parked)
            if grip is None:
                continue
            ray = ik.data.site("gripperframe").xmat.reshape(3, 3)[:, 0].copy()
            for height in hover_heights:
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


def attitude_for_flip(ik, site, cube):
    normal = cube.xmat.reshape(3, 3) @ FACE_NORMALS[3]
    local = site.xmat.reshape(3, 3).T @ normal
    roll_delta = math.atan2(local[2], local[1])
    end_pitch = -math.asin(float(np.clip(local[0], -1, 1)))
    return -DOWN - ik.neutral_yaw + roll_delta, end_pitch, roll_delta


def flip_with_grasp(
    sim, ik, cube, above, pick, pick_position, *, align_xz=(ALIGN_X, ALIGN_Z), tilt_arc=TILT_ARC, set_pitch=None,
    max_pitch_trim=math.radians(15), tilt_height=TILT_Z, refine_alignment=False,
):
    steps = []
    start = cube.xpos.copy()
    start_yaw = face_yaw(cube, 0)
    table = table_height(sim)
    site = sim.data.site("gripperframe")

    def unturned_on_table():
        return (
            np.linalg.norm(cube.xpos[:2] - start[:2]) <= 0.0025
            and yaw_error(face_yaw(cube, 0), start_yaw) <= math.radians(4)
            and upright(cube, 0) and on_table(sim, cube)
        )

    def grasped():
        return has_grasp(sim, cube)

    def held_in_air():
        return grasped() and not on_table(sim, cube)

    if not move_gripper(sim, steps, above, 17) or not move_gripper(sim, steps, pick, 9, check=unturned_on_table):
        return None
    if not move_gripper(sim, steps, pick, 3, check=unturned_on_table):
        return None
    # The fingers have descended past the cube's top with the jaws still apart.
    if np.linalg.norm(site.xpos - pick_position) > 0.003 or sim.data.joint("gripper").qpos[0] < pick[-1] - 0.1:
        return None
    close_step = len(steps)
    closed = pick.copy()
    closed[-1] = CLOSED
    move_gripper(sim, steps, closed, 13, interpolate=False)
    if not grasped():
        return None

    lift = above.copy()
    lift[-1] = CLOSED
    if not move_gripper(sim, steps, lift, 9, check=grasped) or not held_in_air() or not upright(cube, 0):
        return None
    lift_step = len(steps) - 1
    # Align in the arm's front plane, accounting for the pose of the cube in the jaws.
    roll, end_pitch, roll_delta = attitude_for_flip(ik, site, cube)
    if abs(roll_delta) > math.radians(22) or abs(end_pitch) > max_pitch_trim:
        return None
    align_x, align_z = align_xz
    aligned = ik.solve(align_x, table + align_z, DOWN + end_pitch, roll, CLOSED, lift)
    if aligned is None or not move_gripper(sim, steps, aligned, 17, check=held_in_air):
        return None
    if not move_gripper(sim, steps, aligned, 3, check=held_in_air):
        return None
    if refine_alignment:
        # A long change of wrist roll can shift the cube slightly in the jaws. Re-measure
        # it while it is still supported by both jaws before starting the 90° turn.
        roll, end_pitch, roll_delta = attitude_for_flip(ik, site, cube)
        if abs(roll_delta) > math.radians(22) or abs(end_pitch) > max_pitch_trim:
            return None
        aligned = ik.solve(align_x, table + align_z, DOWN + end_pitch, roll, CLOSED, aligned)
        if aligned is None or not move_gripper(sim, steps, aligned, 6, check=held_in_air, interpolate=False):
            return None

    tilt_step = len(steps)
    down_axis = site.xmat.reshape(3, 3)[:, 0].copy()
    action = aligned
    for tick in range(1, 35):
        fraction = tick / 34
        blend = fraction**2 * (3 - 2 * fraction)
        x = align_x + blend * (SET_X - align_x)
        z = align_z + blend * (tilt_height - align_z) + tilt_arc * math.sin(math.pi * blend)
        pitch = end_pitch + (1 - blend) * DOWN
        action = ik.solve(x, table + z, pitch, roll, CLOSED, action)
        if action is None or not move_gripper(sim, steps, action, 1, check=held_in_air):
            return None
    if not move_gripper(sim, steps, action, 3, check=held_in_air) or not upright(cube, 3):
        return None
    tilt_end_step = len(steps) - 1
    tilt_cosine = down_axis @ site.xmat.reshape(3, 3)[:, 0]
    wrist_turn = math.degrees(math.acos(float(np.clip(tilt_cosine, -1, 1))))
    if abs(wrist_turn - 90) > 3:
        return None

    # Lower the held cube by its measured height, with a small allowance for table contact.
    set_z = site.xpos[2] + table + CUBE_WIDTH / 2 - cube.xpos[2]
    if set_pitch is None:
        set_pitch = end_pitch
    else:
        # A horizontal wrist can clear the table after an inclined pickup. Account for the
        # rotated cube's bottom corner so the jaws still open only upon table contact.
        ray = site.xmat.reshape(3, 3)[:, 0]
        correction = set_pitch - math.atan2(-ray[2], ray[0])
        vertical = np.array((-math.sin(correction), 0.0, math.cos(correction)))
        half_height = CUBE_WIDTH / 2 * np.abs(vertical @ cube.xmat.reshape(3, 3)).sum()
        set_z = table + half_height - vertical @ (cube.xpos - site.xpos) - 0.0004
    lowered = ik.solve(SET_X, set_z, set_pitch, roll, CLOSED, action)
    if lowered is None or not move_gripper(sim, steps, lowered, 11, check=grasped):
        return None
    if not move_gripper(sim, steps, lowered, 3, check=grasped) or top_face(cube) != 3 or not on_table(sim, cube):
        return None
    release_step = len(steps)
    released = lowered.copy()
    released[-1] = OPEN
    move_gripper(sim, steps, released, 8, interpolate=False)
    retreat = ik.solve(SET_X - 0.022, table + 0.049, set_pitch, roll, OPEN, released)
    if retreat is None:
        return None
    move_gripper(sim, steps, retreat, 9)
    move_gripper(sim, steps, retreat, 4)
    if not upright(cube, 3) or not on_table(sim, cube):
        return None
    normal_z = cube.xmat.reshape(3, 3)[2] @ FACE_NORMALS[3]
    return steps, {
        "motion": "grasp_tilt_set",
        "close_step": close_step,
        "lift_step": lift_step,
        "tilt_start_step": tilt_step,
        "tilt_end_step": tilt_end_step,
        "wrist_turn_deg": wrist_turn,
        "release_step": release_step,
        "final_tilt_deg": math.degrees(math.acos(float(np.clip(normal_z, -1, 1)))),
    }


def collect_grasp_flip(sim, ik_data, cube, *, pickup_options=None, turn_options=None):
    initial = mujoco.MjData(sim.model)
    mujoco.mj_copyData(initial, sim.model, sim.data)
    ik_data.qpos[:] = initial.qpos
    ik = FlipIK(sim.model, ik_data)
    start, yaw, table = cube.xpos.copy(), face_yaw(cube, 0), table_height(sim)
    for above, pick, pick_position in grasp_waypoints(ik, start, yaw, table, initial.ctrl.copy(), **(pickup_options or {})):
        mujoco.mj_copyData(sim.data, sim.model, initial)
        result = flip_with_grasp(sim, ik, cube, above, pick, pick_position, **(turn_options or {}))
        if result is not None:
            return result
    return None
