"""Use physical grasps to connect tabletop and held ACT skills."""

import math
from itertools import product

import mujoco
import numpy as np

from act_pipeline.held_layout import HELD_CENTER_HEIGHT, HELD_CENTER_IN_WRIST, in_jaws
from act_pipeline.relocate_for_flip import transfer_to_working_x
from act_pipeline.staged_yaw import blend_values
from expert_flip_grasp import DOWN, FlipIK, cube_between_open_jaws, move_gripper
from expert_place import (
    CLOSED, CUBE_WIDTH, OPEN, down_rotation, face_yaw, on_table, table_height, top_face, upright, yaw_error, yaw_of,
)
from sim import YAW_TOLERANCE, Sim


class Handoffs:
    """Verify scripted jaw motions on a copy before issuing live commands."""

    def __init__(self, sim):
        self.sim = sim
        self.probe = Sim(render=False)
        self.site = self.probe.data.site("gripperframe")
        self.ik = FlipIK(self.probe.model, mujoco.MjData(self.probe.model))

    def _copy_state(self):
        mujoco.mj_copyData(self.probe.data, self.probe.model, self.sim.data)
        self.ik.data.qpos[:] = self.probe.data.qpos

    def _apply(self, steps):
        for _, action, _ in steps:
            self.sim.step(action, render=False)

    def _line(self, steps, destination, pitch, yaw, opening, ticks, check):
        start = self.site.xpos.copy()
        action = self.probe.data.ctrl.copy()
        for fraction in blend_values(ticks):
            point = start + fraction * (destination - start)
            target = self.ik.pick(point, pitch, yaw, opening, action)
            if target is None or abs(target[4] - action[4]) > math.pi:
                return False
            if not move_gripper(self.probe, steps, target, 1, check=check):
                return False
            action = target
        return move_gripper(self.probe, steps, action, 6, check=check)

    def _pickup(self, name, face, preferred_yaw):
        cube = self.probe.data.body(name)
        for depth, opening in product((0.014, 0.012, 0.010, 0.008), (OPEN, 1.35)):
            self._copy_state()
            initial = cube.xpos.copy()
            yaw = face_yaw(cube, face)
            # Any of the four side pairs gives the same geometry for a top-down hold.
            jaw_yaw = yaw + round(math.remainder(preferred_yaw - yaw, math.tau) / DOWN) * DOWN
            wrist_offset = HELD_CENTER_IN_WRIST.copy()
            wrist_offset[0] = depth
            pick = initial - down_rotation(jaw_yaw) @ wrist_offset
            hover = pick.copy()
            hover[2] = table_height(self.probe) + HELD_CENTER_HEIGHT + depth
            steps = []

            def resting():
                return (upright(cube, face) and on_table(self.probe, cube)
                        and np.linalg.norm(cube.xpos[:2] - initial[:2]) <= 0.002
                        and yaw_error(face_yaw(cube, face), yaw) <= YAW_TOLERANCE)

            def held():
                return in_jaws(self.probe, cube) and top_face(cube) == face

            above = self.ik.pick(hover, DOWN, jaw_yaw, opening, self.probe.data.ctrl)
            if above is None or not move_gripper(self.probe, steps, above, 32, check=resting):
                continue
            if not self._line(steps, pick, DOWN, jaw_yaw, opening, 20, resting):
                continue
            if not cube_between_open_jaws(self.site, cube):
                continue
            close = self.probe.data.ctrl.copy()
            close[-1] = CLOSED
            move_gripper(self.probe, steps, close, 16, interpolate=False)
            if not held() or not self._line(steps, hover, DOWN, jaw_yaw, CLOSED, 22, held):
                continue
            if (upright(cube, face) and not on_table(self.probe, cube)
                    and yaw_error(face_yaw(cube, face), yaw) <= YAW_TOLERANCE):
                self._apply(steps)
                return True
        return False

    def set_down(self, cube):
        """Release a held cube vertically at its current XY."""
        face = top_face(cube)
        if on_table(self.sim, cube) and not in_jaws(self.sim, cube):
            return upright(cube, face)
        if not in_jaws(self.sim, cube):
            return False

        self._copy_state()
        probe_cube = self.probe.data.body(cube.name)
        yaw = face_yaw(probe_cube, face)
        jaw_yaw = yaw_of(self.site.xmat.reshape(3, 3)[:, 2])
        pitch = float(self.probe.data.qpos[self.ik.qpos[1:4]].sum())
        hover = self.site.xpos.copy()
        lower = hover.copy()
        half_height = CUBE_WIDTH / 2 * np.abs(probe_cube.xmat.reshape(3, 3)[2]).sum()
        lower[2] += table_height(self.probe) + half_height - probe_cube.xpos[2] - 0.0007

        def held():
            return in_jaws(self.probe, probe_cube) or on_table(self.probe, probe_cube)

        steps = []
        if not self._line(steps, lower, pitch, jaw_yaw, CLOSED, 24, held):
            return False
        action = self.probe.data.ctrl.copy()
        action[-1] = OPEN
        move_gripper(self.probe, steps, action, 12, interpolate=False)
        if not self._line(steps, hover, pitch, jaw_yaw, OPEN, 22, None):
            return False
        if (not on_table(self.probe, probe_cube) or not upright(probe_cube, face)
                or yaw_error(face_yaw(probe_cube, face), yaw) > YAW_TOLERANCE):
            return False
        self._apply(steps)
        return True

    def prepare_held(self, cube, preferred_yaw):
        """Physically pick up a cube with the absolute jaw axis used by the ACT."""
        face = top_face(cube)
        if in_jaws(self.sim, cube):
            site = self.sim.data.site("gripperframe")
            jaw_yaw = yaw_of(site.xmat.reshape(3, 3)[:, 2])
            if (not on_table(self.sim, cube) and upright(cube, face)
                    and yaw_error(jaw_yaw, preferred_yaw) <= YAW_TOLERANCE):
                return True
            if not self.set_down(cube):
                return False
        if not on_table(self.sim, cube) or not upright(cube, face):
            return False
        if self._pickup(cube.name, face, preferred_yaw):
            return True
        if not transfer_to_working_x(self.sim, cube, face):
            return False
        return self._pickup(cube.name, face, preferred_yaw)

    def park_arm(self, cube, keyframe):
        """Return to the scatter arm pose with the cube supported on the table."""
        if not self.set_down(cube):
            return False
        action = self.sim.model.key(keyframe).ctrl.copy()
        if np.array_equal(self.sim.data.ctrl, action):
            return True
        self._copy_state()
        probe_cube = self.probe.data.body(cube.name)
        face = top_face(probe_cube)
        yaw = face_yaw(probe_cube, face)
        xy = probe_cube.xpos[:2].copy()

        def resting():
            return (upright(probe_cube, face) and on_table(self.probe, probe_cube)
                    and np.linalg.norm(probe_cube.xpos[:2] - xy) <= 0.002
                    and yaw_error(face_yaw(probe_cube, face), yaw) <= YAW_TOLERANCE)

        steps = []
        if not move_gripper(self.probe, steps, action, 36, check=resting):
            return False
        self._apply(steps)
        return True
