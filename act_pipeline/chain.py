"""Evaluate the accepted ACT chain on ten unseen single-cube layouts."""

import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import torch
from huggingface_hub import snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from act_pipeline.evaluate import initial_observation, observation
from act_pipeline.grasp_metrics import GraspTurn, angle_deg
from act_pipeline.held_layout import held_angle_error, held_reference, in_jaws
from act_pipeline.layout import NEAR_LIMIT_X_M, sample_layout
from expert_place import (
    JOINT_TOLERANCE, XY_JITTER, YAW_JITTER, cell_center, face_yaw, on_table, top_face, upright, yaw_error,
)
from sim import (
    CELL_CENTERS, CUBES, FACE_NORMALS, FACE_RIGHT, JOINTS, KEYFRAMES,
    POSITION_TOLERANCE, ROUNDING_TOLERANCE, YAW_TOLERANCE, Sim,
)

SEED = 25120850
EPISODES = 10
PASS_COUNT = 7
HORIZON = 145
TEMPORAL_ENSEMBLE = 0.01
QUARTER = math.pi / 2
SLOT_ALIGNMENT = math.cos(QUARTER / 2)
MODEL_REPO = "goodfellovv/so101-puzzle-act"
MODEL_REVISION = "218407999b59877a336a83b638439308b7efe69c"

FLIP_SKILLS = {face: f"data/flip/0_to_{face}" for face in (2, 3)}
YAW_SKILL = "data/yaw"
PLACE_SKILLS = tuple(f"data/place/cell_{cell}" for cell in range(len(CELL_CENTERS)))
EXPERIMENTS = {
    FLIP_SKILLS[2]: "flip_0_to_2_relative_grasp_20261208",
    FLIP_SKILLS[3]: "flip_0_to_3_grasp_wide_jitter",
    YAW_SKILL: "yaw_clockwise_90_staged_b_20261209",
    PLACE_SKILLS[0]: "place_cell_0_held_b_20261208",
    PLACE_SKILLS[1]: "place_cell_1_held_a_20261208",
    PLACE_SKILLS[2]: "place_cell_2_held_a_20261208",
    PLACE_SKILLS[3]: "place_cell_3_held_a_eval25120840_20261209",
}
WEIGHT_HASHES = {
    FLIP_SKILLS[2]: "b944557e688f2f3f34a33b7c4bca8eb013c2f06afa669ec16936768485944877",
    FLIP_SKILLS[3]: "19a0e7a1372eb5ba9e2b8db635add9fd58b244cc98689b4219ee3f0c14eab66a",
    YAW_SKILL: "7af3d061e6db42b487a5628b91174bd876efd8bfd336df6787a22a2945548248",
    PLACE_SKILLS[0]: "d4c4553c7b716b313fdb5d537e7e6772cf69ae4653e4eb0fd66ac5ac0e40db25",
    PLACE_SKILLS[1]: "f14f9d6068d866fd420362f3e65f6f5f4a2f5bb0726d28be903419b5bbb512a1",
    PLACE_SKILLS[2]: "693cd47682a83185abaaeb1099fccb27479996e8b2965f7b1084de46747cc60c",
    PLACE_SKILLS[3]: "eaa65b0545f82eed832f76a7d0791ed9172a26af70f9cb2cd92120a78c7a83ab",
}

TURN_TO_SLOT = "поворот к грани 2 или 3"
FLIP = "переворот"
TURN_PICTURE = "доворот картинки"
PLACE = "постановка"


def checkpoint_folder(skill):
    return f"experiments/{EXPERIMENTS[skill]}/{skill}"


def download_checkpoints(models):
    files = ("source.json", "config.json", "model.safetensors", "policy_preprocessor*", "policy_postprocessor*")
    snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir=models, token=False,
                      allow_patterns=[f"{checkpoint_folder(skill)}/{file}" for skill in EXPERIMENTS for file in files])


class Policies:
    def __init__(self, models, device):
        self.models = models
        self.device = device

    @lru_cache(maxsize=2)
    def load(self, skill):
        path = self.models / checkpoint_folder(skill)
        source = json.loads((path / "source.json").read_text())
        if source["dataset_folder"] != skill:
            raise ValueError(f"Expected {skill} in {path}")
        with (path / "model.safetensors").open("rb") as weights:
            if hashlib.file_digest(weights, "sha256").hexdigest() != WEIGHT_HASHES[skill]:
                raise ValueError(f"Expected the accepted weights in {path}")
        config = PreTrainedConfig.from_pretrained(path, cli_overrides=[
            f"--device={self.device}", "--n_action_steps=1", f"--temporal_ensemble_coeff={TEMPORAL_ENSEMBLE}",
        ])
        policy = ACTPolicy.from_pretrained(path, config=config, strict=True)
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=config, pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )
        return policy, preprocessor, postprocessor, tuple(source["image_size"])

    @torch.inference_mode()
    def run(self, sim, skill, *, after_step=None):
        policy, preprocessor, postprocessor, size = self.load(skill)
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()
        frames, qpos = initial_observation(sim)
        for tick in range(HORIZON):
            batch = preprocessor(observation(frames, qpos, size))
            action = postprocessor(policy.select_action(batch)).squeeze(0).numpy()
            frames, qpos, _ = sim.step(action, render=tick + 1 < HORIZON)
            if after_step is not None:
                after_step()


def pose(cube):
    face = top_face(cube)
    return {
        "face_up": face,
        "yaw_deg": math.degrees(face_yaw(cube, face)),
        "center_m": cube.xpos.tolist(),
        "quaternion_wxyz": cube.xquat.tolist(),
    }


def resting_on_table(sim, cube):
    if on_table(sim, cube):
        return True
    if sim.data.time != 0:
        return False
    # The accepted scatter reset places the cube exactly on the surface.
    # MuJoCo starts reporting support contacts when stepping that layout.
    table = sim.model.geom("table")
    surface = sim.data.geom(table.id)
    axes = surface.xmat.reshape(3, 3)
    center = axes.T @ (cube.xpos - surface.xpos)
    cube_geom = sim.model.geom(f"{cube.name}_collision")
    rotation = sim.data.geom(cube_geom.id).xmat.reshape(3, 3)
    half_height = np.abs(axes[:, 2] @ rotation) @ cube_geom.size
    return (np.all(np.abs(center[:2]) <= table.size[:2])
            and abs(center[2] - half_height - table.size[2]) <= ROUNDING_TOLERANCE)


def final_score(sim, cube, face, yaw, cell):
    center_error = float(np.linalg.norm(cube.xpos[:2] - cell_center(sim, cell)[:2]))
    yaw_err = yaw_error(face_yaw(cube, face), yaw)
    supported = resting_on_table(sim, cube)
    return {
        "success": bool(upright(cube, face) and supported and yaw_err <= YAW_TOLERANCE + ROUNDING_TOLERANCE
                        and center_error <= POSITION_TOLERANCE + ROUNDING_TOLERANCE),
        "on_table": bool(supported),
        "tilt_deg": angle_deg(cube.xmat.reshape(3, 3)[2] @ FACE_NORMALS[face]),
        "yaw_error_deg": math.degrees(yaw_err) if top_face(cube) == face else None,
        "center_error_mm": center_error * 1000,
    }


def flip_route(cube, goal_face):
    """Freeze the current face's right/left directions as the two flip slots."""
    face = top_face(cube)
    rotation = cube.xmat.reshape(3, 3)
    right = (rotation @ FACE_RIGHT[face])[:2]
    right /= np.linalg.norm(right)
    if FACE_NORMALS[face] @ FACE_NORMALS[goal_face] == -1:
        # Expose an adjacent face first so the opposite face becomes reachable.
        side = 1 if cube.xpos[0] < NEAR_LIMIT_X_M else -1
        goal_face = int(np.argmax(FACE_NORMALS @ (side * FACE_RIGHT[face])))
    return goal_face, right


class Chain:
    def __init__(self, sim, policies, keyframe, cube_number):
        self.sim, self.policies = sim, policies
        self.keyframe = keyframe
        self.cube = sim.data.body(CUBES[cube_number])
        self.steps = []

    def record(self, stage, success, **details):
        self.steps.append({"stage": stage, "success": bool(success), "pose": pose(self.cube), **details})
        return success

    def require_start(self, stage, skill):
        """Check the accepted skill's entrance conditions without advancing physics."""
        sim, cube = self.sim, self.cube
        observed = {
            **pose(cube),
            "on_table": bool(resting_on_table(sim, cube)),
            "in_jaws": in_jaws(sim, cube),
            "upright": bool(upright(cube, top_face(cube))),
        }
        expected = {"upright": True}
        checks = {"upright": observed["upright"]}
        if skill in FLIP_SKILLS.values():
            joints = [sim.model.joint(name).qposadr[0] for name in JOINTS]
            parked = sim.model.key(self.keyframe).qpos[joints]
            qpos = sim.data.qpos[joints]
            joint_error = float(np.max(np.abs(qpos - parked)))
            observed.update(joints_rad=qpos.tolist(), parked_joint_error_rad=joint_error)
            expected.update(on_table=True, in_jaws=False, face_up=0, parked_joints_rad=parked.tolist(),
                            parked_joint_tolerance_rad=JOINT_TOLERANCE)
            checks.update(on_table=observed["on_table"], jaws_free=not observed["in_jaws"],
                          face_0_up=observed["face_up"] == 0, arm_parked=joint_error <= JOINT_TOLERANCE)
            if skill == FLIP_SKILLS[2]:
                expected["x_strictly_below_m"] = NEAR_LIMIT_X_M
                checks["x_in_near_zone"] = cube.xpos[0] < NEAR_LIMIT_X_M
        else:
            jaw_offset = QUARTER if skill in (YAW_SKILL, PLACE_SKILLS[0]) else 0.0
            site = sim.data.site("gripperframe")
            wrist_error = held_angle_error(cube, site, observed["face_up"], held_reference(jaw_offset))
            yaw_err = yaw_error(face_yaw(cube, observed["face_up"]), 0.0)
            address = int(sim.model.joint(f"{cube.name}_free").qposadr[0])
            xy_offset = min(float(np.max(np.abs(cube.xpos[:2] - sim.model.key(key).qpos[address:address + 2])))
                            for key in KEYFRAMES)
            observed.update(wrist_position_m=site.xpos.tolist(), held_wrist_error_deg=wrist_error,
                            held_start_xy_offset_m=xy_offset)
            expected.update(on_table=False, in_jaws=True, yaw_center_deg=0, yaw_jitter_deg=math.degrees(YAW_JITTER),
                            xy_jitter_m=XY_JITTER, jaw_yaw_offset_deg=math.degrees(jaw_offset),
                            held_wrist_tolerance_deg=1)
            checks.update(airborne=not observed["on_table"], in_jaws=observed["in_jaws"],
                          held_start_yaw=yaw_err <= YAW_JITTER + ROUNDING_TOLERANCE,
                          held_start_xy=xy_offset <= XY_JITTER + ROUNDING_TOLERANCE, held_wrist=wrist_error <= 1)

        mismatches = [name for name, valid in checks.items() if not valid]
        if mismatches:
            previous = next((step["skill"] for step in reversed(self.steps) if "skill" in step), "initial_layout")
            return self.record(stage, False, reason="start_state_mismatch", previous=previous, next_skill=skill,
                               observed=observed, expected=expected, mismatches=mismatches)
        return True

    def turn(self, stage):
        if not self.require_start(stage, YAW_SKILL):
            return False
        face = top_face(self.cube)
        before = pose(self.cube)
        previous_yaw = face_yaw(self.cube, face)
        accumulated = 0.0
        face_preserved = kept_in_grasp = True

        def measure():
            nonlocal previous_yaw, accumulated, face_preserved, kept_in_grasp
            yaw = face_yaw(self.cube, face)
            accumulated += math.remainder(yaw - previous_yaw, math.tau)
            previous_yaw = yaw
            face_preserved &= top_face(self.cube) == face
            kept_in_grasp &= in_jaws(self.sim, self.cube)

        self.policies.run(self.sim, YAW_SKILL, after_step=measure)
        error = abs(accumulated + QUARTER)
        turn = {
            "success": face_preserved and kept_in_grasp and error <= YAW_TOLERANCE + ROUNDING_TOLERANCE,
            "face_preserved": face_preserved,
            "kept_in_grasp": kept_in_grasp,
            "clockwise_rotation_deg": math.degrees(-accumulated),
            "yaw_error_deg": math.degrees(error),
        }
        return self.record(stage, turn["success"], skill=YAW_SKILL, before=before, turn=turn)

    def flip(self, target_face, slot):
        skill = FLIP_SKILLS[slot]
        if not self.require_start(FLIP, skill):
            return False
        before = pose(self.cube)
        monitor = GraspTurn(self.sim, self.cube, 0, target_face)
        self.policies.run(self.sim, skill, after_step=monitor.update)
        result = monitor.result()
        return self.record(FLIP, result["goal_reached"], skill=skill, before=before,
                           target_face=target_face, flip=result)

    def solve(self, goal_face, goal_yaw, cell):
        while top_face(self.cube) != goal_face:
            target, right = flip_route(self.cube, goal_face)
            for quarter in range(4):
                normal = (self.cube.xmat.reshape(3, 3) @ FACE_NORMALS[target])[:2]
                alignment = float(normal @ right)
                if abs(alignment) >= SLOT_ALIGNMENT:
                    slot = 2 if alignment > 0 else 3
                    break
                if quarter == 3:
                    return self.record(TURN_TO_SLOT, False, reason="target_side_outside_slot", target_face=target)
                if not self.turn(TURN_TO_SLOT):
                    return False
            if not self.flip(target, slot):
                return False

        current_yaw = face_yaw(self.cube, goal_face)
        quarters = round(math.remainder(current_yaw - goal_yaw, math.tau) / QUARTER) % 4
        for _ in range(quarters):
            if not self.turn(TURN_PICTURE):
                return False
        if yaw_error(face_yaw(self.cube, goal_face), goal_yaw) > YAW_TOLERANCE + ROUNDING_TOLERANCE:
            return self.record(TURN_PICTURE, False, reason="target_yaw_outside_tolerance")

        skill = PLACE_SKILLS[cell]
        if not self.require_start(PLACE, skill):
            return False
        before = pose(self.cube)
        self.policies.run(self.sim, skill)
        result = final_score(self.sim, self.cube, goal_face, goal_yaw, cell)
        return self.record(PLACE, result["success"], skill=skill, before=before)


def evaluate(sim, policies, seed, output, episodes=range(1, EPISODES + 1)):
    trials = []
    results = {
        "seed": seed,
        "episodes": EPISODES,
        "pass_count": PASS_COUNT,
        "cubes_on_table": 1,
        "horizon_steps": HORIZON,
        "temporal_ensemble_coeff": TEMPORAL_ENSEMBLE,
        "checkpoint_repo": MODEL_REPO,
        "checkpoint_revision": MODEL_REVISION,
        "checkpoints": {skill: {"path": checkpoint_folder(skill), "sha256": WEIGHT_HASHES[skill]}
                        for skill in EXPERIMENTS},
        "runtime": {"device": policies.device, "torch": torch.__version__, "mujoco": mujoco.__version__},
        "trials": trials,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    for episode in episodes:
        rng = np.random.default_rng([seed, episode - 1])
        keyframe, number = sample_layout(sim, FLIP_SKILLS[3], rng, single_cube=True)
        face, yaw_index, cell = int(rng.integers(1, 6)), int(rng.integers(4)), int(rng.integers(len(CELL_CENTERS)))
        yaw = yaw_index * QUARTER
        chain = Chain(sim, policies, keyframe, number)
        if not upright(chain.cube, 0) or not resting_on_table(sim, chain.cube):
            raise RuntimeError(f"Layout {episode} must start with face 0 on the table")
        initial = pose(chain.cube)
        print(f"{episode}/{EPISODES}: {chain.cube.name} at {keyframe} -> {face}, {yaw_index * 90}°, {cell}", flush=True)
        success = chain.solve(face, yaw, cell)
        score = final_score(sim, chain.cube, face, yaw, cell)
        trials.append({
            "episode": episode, "keyframe": keyframe, "cube": chain.cube.name,
            "goal": {"face": face, "yaw_deg": yaw_index * 90, "cell": cell},
            "initial": initial, "final": pose(chain.cube), "steps": chain.steps, "sim_time_s": sim.data.time,
            **score, "success": bool(success), "failed_stage": None if success else chain.steps[-1]["stage"],
        })
        results["successes"] = sum(trial["success"] for trial in trials)
        results["passed"] = len(trials) == EPISODES and results["successes"] >= PASS_COUNT
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(output)
        print("  " + ("успех" if success else f"сбой — {trials[-1]['failed_stage']}"), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True, help="Local root of the accepted model export")
    parser.add_argument("--download", action="store_true", help="Download the pinned accepted checkpoints")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--episode", type=int, choices=range(1, EPISODES + 1), action="append",
                        help="Run an individual episode or repeat to select several")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    if args.download:
        download_checkpoints(args.models)
    sim = Sim()
    try:
        episodes = sorted(set(args.episode)) if args.episode else range(1, EPISODES + 1)
        result = evaluate(sim, Policies(args.models, args.device), args.seed, args.output, episodes)
    finally:
        sim.close()
    print(f"{result['successes']}/{len(result['trials'])}, passed={result['passed']}")


if __name__ == "__main__":
    main()
