"""MuJoCo environment for the SO-101 puzzle scene."""

import math
from pathlib import Path
from random import choice

import mujoco
import numpy as np


SCENE_PATH = Path(__file__).resolve().parent / "scene" / "scene.xml"
CAMERAS = ("top", "wrist")
WIDTH, HEIGHT = 640, 480
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CUBES = ("cube_0", "cube_1", "cube_2", "cube_3")
KEYFRAMES = ("scatter_0", "scatter_1", "scatter_2", "scatter_3")
FRAME_DURATION = 1 / 30

# Offsets from assembly_area in top camera order, starting at the upper left.
CELL_CENTERS = (
    (-0.0205, 0.0205), (0.0205, 0.0205),
    (-0.0205, -0.0205), (0.0205, -0.0205),
)
POSITION_TOLERANCE = 0.002
YAW_TOLERANCE = math.radians(5)
MIN_NORMAL_Z = math.cos(math.radians(3))
ROUNDING_TOLERANCE = 1e-12

# Outward normals and plate +X axes in cube coordinates, in scene face order.
FACE_NORMALS = np.array(((0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)))
FACE_RIGHT = np.array(((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (-1, 0, 0), (1, 0, 0)))


class Sim:
    def __init__(self, *, render=True):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
        self.data = mujoco.MjData(self.model)
        self._actuators = [self.model.actuator(name).id for name in JOINTS]
        self._joint_qpos = [self.model.joint(name).qposadr[0] for name in JOINTS]
        self._cubes = {name: self.data.body(name) for name in CUBES}
        self._assembly = self.data.body("assembly_area")
        self._goal = None
        self._renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH) if render else None

    def reset(self, keyframe=None, goal=None):
        """Set a named scatter layout, or pick one randomly if omitted.

        Give the goal as four (cube number, face number, yaw) triples in
        CELL_CENTERS order. Yaw is the angle in radians from world +X to the
        face's local +X axis projected onto world XY.
        """
        if keyframe is None:
            keyframe = choice(KEYFRAMES)
        if keyframe not in KEYFRAMES:
            raise ValueError("Expected a keyframe name from scatter_0 through scatter_3")

        target = None
        if goal is not None:
            target = []
            for cube, face, yaw in goal:
                if cube not in range(len(CUBES)) or face not in range(len(FACE_NORMALS)):
                    raise ValueError("Expected a cube number from 0 to 3 and a face number from 0 to 5")
                if not math.isfinite(yaw):
                    raise ValueError("Expected a finite yaw in radians")
                target.append((int(cube), int(face), float(yaw)))
            if len(target) != len(CELL_CENTERS):
                raise ValueError("Expected one goal entry per cell")

        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key(keyframe).id)
        mujoco.mj_forward(self.model, self.data)
        self._goal = target

    def step(self, action, *, render=True):
        """Apply six joint targets in radians and return (frames, qpos, (poses, success)).

        Frames are RGB arrays keyed by camera name. Poses are keyed by cube
        name and contain a world position (x, y, z) and quaternion (w, x, y, z).
        Pass render=False to advance physics with no camera reads.
        """
        action = np.asarray(action, dtype=float)
        if action.shape != (len(JOINTS),) or not np.isfinite(action).all():
            raise ValueError("Expected six finite joint targets in radians")
        self.data.ctrl[self._actuators] = action

        physics_step = self.model.opt.timestep
        end_time = self.data.time + FRAME_DURATION
        mujoco.mj_step(self.model, self.data, nstep=int(FRAME_DURATION / physics_step))
        # A shorter final substep reaches the 30 Hz boundary exactly.
        remaining = end_time - self.data.time
        if remaining > 0.0:
            try:
                self.model.opt.timestep = remaining
                mujoco.mj_step(self.model, self.data)
            finally:
                self.model.opt.timestep = physics_step
        # Refresh poses and both cameras at the integrated joint positions.
        mujoco.mj_forward(self.model, self.data)

        qpos = self.data.qpos[self._joint_qpos].copy()
        poses = {name: (cube.xpos.copy(), cube.xquat.copy()) for name, cube in self._cubes.items()}
        frames = self.render_frames() if render else {}
        return frames, qpos, (poses, self._is_success())

    def render_frames(self):
        frames = {}
        if self._renderer is not None:
            for camera in CAMERAS:
                self._renderer.update_scene(self.data, camera=camera)
                frames[camera] = self._renderer.render().copy()
        return frames

    def _is_success(self):
        if self._goal is None:
            return False

        area_xy = self._assembly.xpos[:2]
        area_rotation = self._assembly.xmat.reshape(3, 3)[:2, :2]
        for offset, (cube_number, face, target_yaw) in zip(CELL_CENTERS, self._goal):
            cube = self._cubes[CUBES[cube_number]]
            center_xy = area_xy + area_rotation @ offset
            if np.linalg.norm(cube.xpos[:2] - center_xy) > POSITION_TOLERANCE + ROUNDING_TOLERANCE:
                return False

            rotation = cube.xmat.reshape(3, 3)
            normal_z = FACE_NORMALS @ rotation[2]
            if normal_z.argmax() != face or normal_z[face] < MIN_NORMAL_Z - ROUNDING_TOLERANCE:
                return False

            right = rotation @ FACE_RIGHT[face]
            yaw = math.atan2(right[1], right[0])
            yaw_error = math.remainder(yaw - target_yaw, math.tau)
            if abs(yaw_error) > YAW_TOLERANCE + ROUNDING_TOLERANCE:
                return False

        return True

    def close(self):
        if self._renderer is not None:
            self._renderer.close()


if __name__ == "__main__":
    from PIL import Image

    sim = Sim()
    try:
        sim.reset()
        action = sim.data.ctrl.copy()
        sim.step(action)
        frames, _, (poses, success) = sim.step(action)
        for camera, frame in frames.items():
            Image.fromarray(frame).save(f"{camera}.png")
        for name, (position, quaternion) in poses.items():
            print(name, position, quaternion)
        print("success", success)
    finally:
        sim.close()
