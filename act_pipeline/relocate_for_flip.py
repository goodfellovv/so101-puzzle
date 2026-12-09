"""Move a single far cube closer before applying the 0-to-2 policy."""

import math
from itertools import product

import mujoco
import numpy as np

from act_pipeline.grasp_metrics import opposing_jaw_contact
from act_pipeline.layout import NEAR_LIMIT_X_M
from expert_flip_grasp import DOWN, FlipIK, cube_between_open_jaws, grasp_waypoints, move_gripper
from expert_place import CLOSED, CUBE_WIDTH, OPEN, face_yaw, on_table, table_height, upright, yaw_error
from sim import CUBES, YAW_TOLERANCE, Sim

DESTINATION_X = 0.196
CARRY_HEIGHT = 0.079
APPROACH_TILTS = tuple(map(math.radians, (0, -10, -18, -24, -30, -36, -42)))


def _resting_near(sim, cube, face, yaw):
    return (
        cube.xpos[0] < NEAR_LIMIT_X_M and upright(cube, face) and on_table(sim, cube)
        and yaw_error(face_yaw(cube, face), yaw) <= YAW_TOLERANCE
    )


def _try_transfer(sim, cube, face, ik, above, pick, position, steps):
    site = sim.data.site("gripperframe")
    start = cube.xpos.copy()
    initial_yaw = face_yaw(cube, face)
    table = table_height(sim)

    def undisturbed():
        return (
            upright(cube, face) and on_table(sim, cube)
            and np.linalg.norm(cube.xpos[:2] - start[:2]) <= 0.0015
            and yaw_error(face_yaw(cube, face), initial_yaw) <= math.radians(3)
        )

    def held():
        return upright(cube, face) and opposing_jaw_contact(sim, cube, site.xmat.reshape(3, 3)[:, 2])

    def airborne():
        return held() and not on_table(sim, cube)

    azimuth = -pick[0]
    radial = np.array((math.cos(azimuth), math.sin(azimuth), 0.))
    pitch, roll = pick[1:4].sum(), pick[4]
    pickup_x = float(radial @ (position - ik.pan) + ik.pan[0])

    def wrist(x, z, opening, previous):
        return ik.solve(x, z, pitch, roll, opening, previous, azimuth=azimuth)

    if not move_gripper(sim, steps, above, 20, check=undisturbed):
        return False
    if not move_gripper(sim, steps, pick, 15, check=undisturbed):
        return False
    if not move_gripper(sim, steps, pick, 5, check=undisturbed) or not cube_between_open_jaws(site, cube):
        return False
    closed = pick.copy()
    closed[-1] = CLOSED
    move_gripper(sim, steps, closed, 16, interpolate=False)
    if not held():
        return False

    # Keep pan, pitch and roll fixed while drawing the cube in along the arm plane.
    level = table + CARRY_HEIGHT
    approach_ray = site.xmat.reshape(3, 3)[:, 0]
    raised = wrist(pickup_x - 0.032 * (radial @ approach_ray), level, CLOSED, closed)
    if raised is None or not move_gripper(sim, steps, raised, 19, check=held) or not airborne():
        return False
    near_x = pickup_x - (start[0] - DESTINATION_X) / radial[0]
    carried = wrist(near_x, level, CLOSED, raised)
    if carried is None or not move_gripper(sim, steps, carried, 26, check=airborne):
        return False
    lower_z = site.xpos[2] + table + CUBE_WIDTH / 2 - cube.xpos[2] - 0.0003
    lowered = wrist(near_x, lower_z, CLOSED, carried)
    if lowered is None or not move_gripper(sim, steps, lowered, 17, check=held):
        return False
    if not move_gripper(sim, steps, lowered, 5, check=held) or not on_table(sim, cube):
        return False
    released = lowered.copy()
    released[-1] = OPEN
    move_gripper(sim, steps, released, 10, interpolate=False)
    retreat = wrist(near_x - 0.014, level, OPEN, released)
    return retreat is not None and move_gripper(sim, steps, retreat, 19) and _resting_near(sim, cube, face, initial_yaw)


def _plan(sim, cube_name, face):
    # Work on an independent copy so that an unreachable pickup leaves the scene intact.
    trial = Sim(render=False)
    mujoco.mj_copyData(trial.data, trial.model, sim.data)
    cube = trial.data.body(cube_name)
    settling = []
    move_gripper(trial, settling, trial.data.ctrl.copy(), 8)
    initial = mujoco.MjData(trial.model)
    mujoco.mj_copyData(initial, trial.model, trial.data)
    scratch = mujoco.MjData(trial.model)
    scratch.qpos[:] = initial.qpos
    ik = FlipIK(trial.model, scratch)
    start, yaw, table = cube.xpos.copy(), face_yaw(cube, face), table_height(trial)

    for offset, height in product((0., -DOWN, DOWN, math.pi), (0.008, 0.010, 0.007, 0.012)):
        options = grasp_waypoints(
            ik, start, yaw + offset - DOWN, table, initial.ctrl, pitch_offsets=APPROACH_TILTS,
            yaw_offsets=(0.,), edge_offsets=(0.,), openings=(OPEN, 1.35), grasp_height=height,
        )
        for above, pick, position in options:
            mujoco.mj_copyData(trial.data, trial.model, initial)
            steps = settling.copy()
            if _try_transfer(trial, cube, face, ik, above, pick, position, steps):
                return [action for _, action, _ in steps]
    return None


def transfer_to_working_x(sim, cube, face):
    """Use the verified transfer motion to reach the working X while preserving pose."""
    if not upright(cube, face):
        return False
    yaw = face_yaw(cube, face)
    actions = _plan(sim, cube.name, face)
    if actions is None:
        return False
    for action in actions:
        sim.step(action, render=False)
    return _resting_near(sim, cube, face, yaw)


def relocate_for_flip_0_to_2(sim, cube_number, *, face=0):
    """Move a far cube into range while preserving its current top face and yaw."""
    cube = sim.data.body(CUBES[cube_number])
    if cube.xpos[0] < NEAR_LIMIT_X_M:
        return upright(cube, face)
    return transfer_to_working_x(sim, cube, face)
