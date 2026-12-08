"""Reset a single cube into a physically supported grasp for a narrow skill."""

import math

import mujoco
import numpy as np

from act_pipeline.grasp_metrics import angle_deg, opposing_jaw_contact
from expert_flip import park_other_cubes
from expert_flip_grasp import DOWN, FlipIK
from expert_place import CLOSED, XY_JITTER, YAW_JITTER, down_rotation, face_yaw, on_table, table_height, top_face, upright, yaw_error
from expert_yaw import MAX_CENTER_DRIFT, TURN
from sim import CUBES, FACE_NORMALS, FACE_RIGHT, KEYFRAMES, ROUNDING_TOLERANCE, YAW_TOLERANCE

# Seat the cube at a fixed depth that keeps the pitch stable throughout the turn.
HELD_CENTER_IN_WRIST = np.array((0.014, 0.0, -0.00059))
HELD_FINGER_ANGLE = 0.3005
HELD_CENTER_HEIGHT = 0.065
HELD_REFERENCE_PITCH = math.radians(1)
SETTLE_TICKS = 8


def face_axes(face):
    normal = FACE_NORMALS[face]
    right = FACE_RIGHT[face]
    return np.column_stack((right, np.cross(normal, right), normal))


def wrist_in_top_face(cube, site, face):
    top = cube.xmat.reshape(3, 3) @ face_axes(face)
    return top.T @ site.xmat.reshape(3, 3)


def held_reference(jaw_yaw_offset):
    c, s = math.cos(HELD_REFERENCE_PITCH), math.sin(HELD_REFERENCE_PITCH)
    pitch = np.array(((c, 0., s), (0., 1., 0.), (-s, 0., c)))
    return down_rotation(jaw_yaw_offset) @ pitch


def held_angle_error(cube, site, face, reference):
    relative = wrist_in_top_face(cube, site, face)
    return angle_deg((np.trace(reference.T @ relative) - 1) / 2)


def in_jaws(sim, cube):
    site = sim.data.site("gripperframe")
    return opposing_jaw_contact(sim, cube, site.xmat.reshape(3, 3)[:, 2])


class HeldYaw:
    """Track the signed turn and the continuous two-jaw grasp."""

    def __init__(self, sim, cube, face):
        self.sim, self.cube, self.face = sim, cube, face
        self.start_center = cube.xpos.copy()
        self.previous_yaw = face_yaw(cube, face)
        self.accumulated_yaw = 0.0
        self.max_drift = 0.0
        self.face_preserved = top_face(cube) == face
        self.kept_in_grasp = in_jaws(sim, cube) and not on_table(sim, cube)

    def update(self):
        self.face_preserved &= top_face(self.cube) == self.face
        self.kept_in_grasp &= in_jaws(self.sim, self.cube) and not on_table(self.sim, self.cube)
        self.max_drift = max(self.max_drift, float(np.linalg.norm(self.cube.xpos - self.start_center)))
        yaw = face_yaw(self.cube, self.face)
        self.accumulated_yaw += math.remainder(yaw - self.previous_yaw, math.tau)
        self.previous_yaw = yaw

    def result(self):
        error = abs(self.accumulated_yaw - TURN)
        return {
            "success": bool(self.face_preserved and self.kept_in_grasp
                            and self.max_drift <= MAX_CENTER_DRIFT + ROUNDING_TOLERANCE
                            and error <= YAW_TOLERANCE + ROUNDING_TOLERANCE),
            "face_preserved": bool(self.face_preserved),
            "kept_in_grasp": bool(self.kept_in_grasp),
            "clockwise_rotation_deg": math.degrees(-self.accumulated_yaw),
            "yaw_error_deg": math.degrees(error),
            "max_center_drift_m": self.max_drift,
            "center_error_m": float(np.linalg.norm(self.cube.xpos - self.start_center)),
        }


def sample_held_layout(sim, rng, *, jaw_yaw_offset=0.0):
    """Settle a pose using actuator forces and the ordinary MuJoCo jaw contacts."""
    ik_data = mujoco.MjData(sim.model)
    ik = FlipIK(sim.model, ik_data)
    site = sim.data.site("gripperframe")
    reference = held_reference(jaw_yaw_offset)
    for _ in range(100):
        keyframe = KEYFRAMES[int(rng.integers(len(KEYFRAMES)))]
        number = int(rng.integers(len(CUBES)))
        sim.reset(keyframe)
        park_other_cubes(sim, number)
        cube = sim.data.body(CUBES[number])
        nominal = cube.xpos[:2].copy()
        center = np.array((*nominal, table_height(sim) + HELD_CENTER_HEIGHT))
        center[:2] += rng.uniform(-XY_JITTER, XY_JITTER, size=2)
        yaw = rng.uniform(-YAW_JITTER, YAW_JITTER)
        face = int(rng.integers(len(FACE_NORMALS)))
        jaw_yaw = yaw + jaw_yaw_offset
        position = center - down_rotation(jaw_yaw) @ HELD_CENTER_IN_WRIST
        # Put the IK scratch cube away from the arm. It is seated between the
        # jaws only after the wrist position and its collision checks are known.
        ik_data.qpos[:] = sim.data.qpos
        action = ik.pick(position, DOWN, jaw_yaw, HELD_FINGER_ANGLE, sim.data.ctrl.copy())
        if action is None:
            continue
        sim.data.qpos[ik.qpos] = action
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1))) @ face_axes(face).T
        joint = sim.data.joint(f"{cube.name}_free")
        joint.qpos[:3] = center
        mujoco.mju_mat2Quat(joint.qpos[3:], rotation.ravel())
        joint.qvel[:] = 0
        action[-1] = CLOSED
        sim.data.ctrl[:] = action
        mujoco.mj_forward(sim.model, sim.data)
        for _ in range(SETTLE_TICKS):
            sim.step(action)
        shift = cube.xpos[:2] - nominal
        observed_yaw = face_yaw(cube, face)
        if (not in_jaws(sim, cube) or on_table(sim, cube) or not upright(cube, face)
                or np.max(np.abs(shift)) > XY_JITTER or yaw_error(observed_yaw, 0) > YAW_JITTER
                or held_angle_error(cube, site, face, reference) > 1):
            continue
        return keyframe, number, {
            "face_up": face, "initial_yaw_rad": observed_yaw, "nominal_yaw_rad": 0.0,
            "jitter_xy_m": shift.tolist(), "jitter_yaw_deg": math.degrees(observed_yaw),
            "initial_pose": {"center_m": cube.xpos.tolist(), "quaternion_wxyz": cube.xquat.tolist()},
        }
    raise RuntimeError("Could not initialize a supported single-cube grasp")
