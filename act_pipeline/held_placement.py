"""Carry a cube from a settled grasp to the center of one cell."""

import math

import numpy as np

from act_pipeline.held_layout import in_jaws
from expert_flip_grasp import DOWN, move_gripper
from expert_place import (
    CLOSED, CUBE_WIDTH, OPEN, RELEASE_BIAS, cell_center, down_rotation, face_yaw, on_table, top_face, yaw_error, yaw_of,
)
from sim import POSITION_TOLERANCE, ROUNDING_TOLERANCE, YAW_TOLERANCE

DIAGNOSTIC_TOLERANCE = 0.008


def placement_result(sim, cube, cell, face, initial_yaw):
    distance = float(np.linalg.norm(cube.xpos[:2] - cell_center(sim, cell)[:2]))
    error = yaw_error(face_yaw(cube, face), initial_yaw)
    same_face = top_face(cube) == face
    supported = on_table(sim, cube)
    released = not in_jaws(sim, cube) and sim.data.joint("gripper").qpos[0] > 0.6
    placed = same_face and supported and released and error <= YAW_TOLERANCE + ROUNDING_TOLERANCE
    return {
        "success": bool(placed and distance <= POSITION_TOLERANCE + ROUNDING_TOLERANCE),
        "success_at_8_mm": bool(placed and distance <= DIAGNOSTIC_TOLERANCE + ROUNDING_TOLERANCE),
        "same_face": bool(same_face),
        "on_table": bool(supported),
        "released": bool(released),
        "yaw_error_deg": math.degrees(error),
        "center_error_m": distance,
    }


def place_controls(sim, ik, cube, cell, horizon):
    site = sim.data.site("gripperframe")
    yaw = yaw_of(site.xmat.reshape(3, 3)[:, 2])
    rotation = down_rotation(yaw)
    destination = cell_center(sim, cell)
    above_center = destination.copy()
    above_center[2] = cube.xpos[2]
    ik.data.qpos[:] = sim.data.qpos
    action = sim.data.ctrl.copy()
    steps = []

    def held_in_air():
        return in_jaws(sim, cube) and not on_table(sim, cube)

    def held_or_supported():
        return in_jaws(sim, cube) or on_table(sim, cube)

    def cartesian(target, ticks, check):
        nonlocal action
        start = site.xpos.copy()
        for tick in range(1, ticks + 1):
            fraction = tick / ticks
            blend = fraction**2 * (3 - 2 * fraction)
            point = start + blend * (target - start)
            next_action = ik.pick(point, DOWN, yaw, CLOSED, action)
            if next_action is None or abs(next_action[4] - action[4]) > math.pi:
                return False
            action = next_action
            if not move_gripper(sim, steps, action, 1, check=check):
                return False
        return True

    if not move_gripper(sim, steps, action, 6, check=held_in_air):
        return None
    offset = site.xmat.reshape(3, 3).T @ (cube.xpos - site.xpos)
    above = above_center - rotation @ offset
    if not cartesian(above, 42, held_in_air) or not move_gripper(sim, steps, action, 5, check=held_in_air):
        return None
    retreat = action.copy()
    retreat[-1] = OPEN

    # Compensate for the measured hold offset and for the lowest corner of the cube.
    offset = site.xmat.reshape(3, 3).T @ (cube.xpos - site.xpos)
    half_height = CUBE_WIDTH / 2 * np.abs(cube.xmat.reshape(3, 3)[2]).sum()
    destination[2] += half_height - CUBE_WIDTH / 2 - 0.0007
    lower = destination - rotation @ offset - RELEASE_BIAS * rotation[:, 2]
    if not cartesian(lower, 22, held_or_supported) or not move_gripper(sim, steps, action, 10, check=held_or_supported):
        return None
    if not on_table(sim, cube):
        return None

    release_step = len(steps)
    released = action.copy()
    released[-1] = OPEN
    move_gripper(sim, steps, released, 10, interpolate=False)
    move_gripper(sim, steps, retreat, 12)
    move_gripper(sim, steps, retreat, horizon - len(steps))
    return (np.stack([command for _, command, _ in steps]),
            np.stack([qpos for _, _, qpos in steps]), {"release_step": release_step})
