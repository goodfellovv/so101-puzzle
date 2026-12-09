"""Carry a held cube to a fixed wrist pose and turn it there."""

import math

import numpy as np

from act_pipeline.grasp_metrics import angle_deg
from act_pipeline.held_layout import HeldYaw, in_jaws
from expert_flip_grasp import DOWN, move_gripper
from expert_place import CLOSED, XY_JITTER, YAW_JITTER, down_rotation, face_yaw, on_table, top_face, yaw_of
from expert_yaw import TURN
from sim import ROUNDING_TOLERANCE, YAW_TOLERANCE

CARRY_TICKS = 44
STAGING_SETTLE_TICKS = 13
TURN_TICKS = 42


def pose_error(site, position, yaw):
    rotation = site.xmat.reshape(3, 3)
    return (
        float(np.linalg.norm(site.xpos - position)),
        angle_deg((np.trace(down_rotation(yaw).T @ rotation) - 1) / 2),
    )


class StagedYaw(HeldYaw):
    """Score a held turn after the wrist passes the configured staging pose."""

    def __init__(self, sim, cube, face, position, yaw):
        super().__init__(sim, cube, face)
        self.site = sim.data.site("gripperframe")
        self.position = np.asarray(position)
        self.yaw = yaw
        self.best_staging_error = math.inf
        self.staging_yaw = None
        self.staging_errors = (None, None)

    def update(self):
        super().update()
        if not self.kept_in_grasp or abs(self.accumulated_yaw) > YAW_JITTER + YAW_TOLERANCE:
            return
        distance, rotation = pose_error(self.site, self.position, self.yaw)
        rotation_limit = math.degrees(YAW_TOLERANCE)
        error = distance / XY_JITTER + rotation / rotation_limit
        if distance <= XY_JITTER and rotation <= rotation_limit and error < self.best_staging_error:
            self.best_staging_error = error
            self.staging_yaw = self.accumulated_yaw
            self.staging_errors = distance, rotation

    def result(self):
        result = super().result()
        reached = self.staging_yaw is not None
        after_staging = None if not reached else self.accumulated_yaw - self.staging_yaw
        tolerance_deg = math.degrees(YAW_TOLERANCE + ROUNDING_TOLERANCE)
        result.update(
            staged=reached,
            staging_position_error_m=self.staging_errors[0],
            staging_orientation_error_deg=self.staging_errors[1],
            clockwise_from_staging_deg=None if not reached else math.degrees(-after_staging),
        )
        result["success"] = bool(
            result["face_preserved"] and result["kept_in_grasp"] and reached
            and result["yaw_error_deg"] <= tolerance_deg
            and abs(after_staging - TURN) <= YAW_TOLERANCE + ROUNDING_TOLERANCE
        )
        return result


def blend_values(ticks):
    for tick in range(1, ticks + 1):
        fraction = tick / ticks
        yield fraction**2 * (3 - 2 * fraction)


def staged_turn_controls(sim, ik, cube, position, jaw_yaw, horizon):
    site = sim.data.site("gripperframe")
    face = top_face(cube)
    initial_yaw = face_yaw(cube, face)
    action = sim.data.ctrl.copy()
    ik.data.qpos[:] = sim.data.qpos
    steps = []

    def held():
        return in_jaws(sim, cube) and not on_table(sim, cube) and top_face(cube) == face

    def follow(poses):
        nonlocal action
        for point, yaw in poses:
            target = ik.pick(point, DOWN, yaw, CLOSED, action)
            if target is None or abs(target[4] - action[4]) > math.pi:
                return False
            action = target
            if not move_gripper(sim, steps, action, 1, check=held):
                return False
        return True

    if not move_gripper(sim, steps, action, 6, check=held):
        return None
    wrist_start = site.xpos.copy()
    yaw_start = yaw_of(site.xmat.reshape(3, 3)[:, 2])
    delta = math.remainder(jaw_yaw - yaw_start, math.tau)
    carry = ((wrist_start + t * (position - wrist_start), yaw_start + t * delta) for t in blend_values(CARRY_TICKS))
    if not follow(carry) or not move_gripper(sim, steps, action, STAGING_SETTLE_TICKS, check=held):
        return None

    turn_start = len(steps)
    center = cube.xpos.copy()
    rotation = site.xmat.reshape(3, 3)
    offset = rotation.T @ (center - site.xpos)
    yaw_start = yaw_of(rotation[:, 2])
    # Split the small carry alignment across the two yaw tolerances. The
    # turn is within five degrees of 90 both from here and for the whole episode.
    alignment = math.remainder(initial_yaw - face_yaw(cube, face), math.tau)
    yaw_path = (yaw_start + t * (TURN + alignment / 2) for t in blend_values(TURN_TICKS))
    if not follow((center - down_rotation(yaw) @ offset, yaw) for yaw in yaw_path):
        return None
    if not move_gripper(sim, steps, action, horizon - len(steps), check=held):
        return None
    return (
        np.stack([action for _, action, _ in steps]),
        np.stack([qpos for _, _, qpos in steps]),
        {"turn_start_step": turn_start, "staging_position_m": position.tolist()},
    )
