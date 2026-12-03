"""Capture the Sim poses first and render accepted demonstrations."""

from contextlib import contextmanager

import mujoco

from sim import CAMERAS


class PoseRecorder:
    def update_scene(self, data, *, camera):
        self.qpos = data.qpos

    def render(self):
        # Sim.step copies this value after each camera update.
        return self.qpos


@contextmanager
def deferred_rendering(sim):
    """Keep the physics and expert checks on Sim.step while deferring image draws."""
    renderer = sim._renderer
    render_data = mujoco.MjData(sim.model)

    def render_steps(steps):
        for poses, action, qpos in steps:
            render_data.qpos[:] = poses[CAMERAS[0]]
            mujoco.mj_forward(sim.model, render_data)
            frames = {}
            for camera in CAMERAS:
                renderer.update_scene(render_data, camera=camera)
                frames[camera] = renderer.render().copy()
            yield frames, action, qpos

    sim._renderer = PoseRecorder()
    try:
        yield render_steps
    finally:
        sim._renderer = renderer
