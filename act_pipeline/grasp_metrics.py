"""Measure the pickup orientation and the airborne turn of a single cube."""

import math

import numpy as np

from expert_place import on_table, upright
from sim import FACE_NORMALS


def angle_deg(cosine):
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def wrist_in_cube(cube, site):
    return cube.xmat.reshape(3, 3).T @ site.xmat.reshape(3, 3)


def opposing_jaw_contact(sim, cube, axis):
    """Check active jaw contacts on opposite sides of the cube center."""
    cube_geom = sim.model.geom(f"{cube.name}_collision").id
    moving_jaw = sim.model.body("moving_jaw_so101_v1").id
    fixed_contact = moving_contact = False
    for contact in sim.data.contact:
        if contact.efc_address < 0 or cube_geom not in contact.geom:
            continue
        other = int(contact.geom[1] if contact.geom[0] == cube_geom else contact.geom[0])
        side = (contact.pos - cube.xpos) @ axis
        if side < 0 and (sim.model.geom(other).name or "").startswith("fixed_jaw_"):
            fixed_contact = True
        if side > 0 and sim.model.geom_bodyid[other] == moving_jaw:
            moving_contact = True
    return fixed_contact and moving_contact


class GraspTurn:
    def __init__(self, sim, cube, source_face, target_face):
        self.sim = sim
        self.cube = cube
        self.site = sim.data.site("gripperframe")
        self.source = source_face
        self.target = target_face
        self.source_axis = None
        self.wrist_turn_deg = None
        self.grasp_ticks = 0
        self.airborne_grasp_ticks = 0

    def update(self):
        rotation = self.site.xmat.reshape(3, 3)
        grasp = opposing_jaw_contact(self.sim, self.cube, rotation[:, 2])
        self.grasp_ticks += grasp
        if not grasp or on_table(self.sim, self.cube):
            self.source_axis = None
            return
        self.airborne_grasp_ticks += 1
        if self.source_axis is None and upright(self.cube, self.source):
            self.source_axis = rotation[:, 0].copy()
        if self.wrist_turn_deg is None and self.source_axis is not None and upright(self.cube, self.target):
            self.wrist_turn_deg = angle_deg(self.source_axis @ rotation[:, 0])

    def result(self):
        supported = on_table(self.sim, self.cube)
        tilt = angle_deg(self.cube.xmat.reshape(3, 3)[2] @ FACE_NORMALS[self.target])
        return {
            "goal_reached": bool(upright(self.cube, self.target) and supported),
            "tilt_deg": tilt,
            "on_table": supported,
            "flipped_in_grasp": self.wrist_turn_deg is not None,
            "grasp_ticks": int(self.grasp_ticks),
            "airborne_grasp_ticks": int(self.airborne_grasp_ticks),
            "wrist_turn_in_grasp_deg": self.wrist_turn_deg,
        }
