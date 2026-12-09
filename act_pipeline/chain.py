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

from act_pipeline.chain_motion import Handoffs
from act_pipeline.evaluate import initial_observation, observation
from act_pipeline.grasp_metrics import GraspTurn, angle_deg
from act_pipeline.layout import NEAR_LIMIT_X_M, sample_layout
from act_pipeline.relocate_for_flip import relocate_for_flip_0_to_2
from act_pipeline.staged_yaw import StagedYaw
from expert_place import cell_center, face_yaw, on_table, top_face, upright, yaw_error
from sim import (
    CELL_CENTERS, CUBES, FACE_NORMALS, FACE_RIGHT, POSITION_TOLERANCE, ROUNDING_TOLERANCE, YAW_TOLERANCE, Sim,
)

SEED = 25120850
EPISODES = 10
PASS_COUNT = 7
HORIZON = 145
TEMPORAL_ENSEMBLE = 0.01
QUARTER = math.pi / 2
STAGING_POSITION = (0.205, 0.0, 0.076)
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

RELOCATE = "перенос ближе"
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


def final_score(sim, cube, face, yaw, cell):
    center_error = float(np.linalg.norm(cube.xpos[:2] - cell_center(sim, cell)[:2]))
    yaw_err = yaw_error(face_yaw(cube, face), yaw)
    supported = on_table(sim, cube)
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
    normal = (rotation @ FACE_NORMALS[goal_face])[:2]
    alignment = float(normal @ right)
    yaw_first = abs(alignment) < SLOT_ALIGNMENT
    if yaw_first:
        alignment = float(np.array((normal[1], -normal[0])) @ right)
    return goal_face, 2 if alignment > 0 else 3, yaw_first, right


class Chain:
    def __init__(self, sim, policies, keyframe, cube_number):
        self.sim, self.policies = sim, policies
        self.keyframe, self.cube_number = keyframe, cube_number
        self.cube = sim.data.body(CUBES[cube_number])
        self.handoffs = Handoffs(sim)
        self.steps = []

    def record(self, stage, success, **details):
        self.steps.append({"stage": stage, "success": bool(success), "pose": pose(self.cube), **details})
        return success

    def turn(self, stage):
        face = top_face(self.cube)
        if not self.handoffs.prepare_held(self.cube, QUARTER):
            return self.record(stage, False, reason="pickup_for_yaw")
        before = pose(self.cube)
        monitor = StagedYaw(self.sim, self.cube, face, STAGING_POSITION, QUARTER)
        self.policies.run(self.sim, YAW_SKILL, after_step=monitor.update)
        turn = monitor.result()
        # The route only uses the new quadrant here. Record the original individual-skill score as well.
        advanced_quarter = abs(turn["clockwise_rotation_deg"] - 90) < 45
        success = turn["kept_in_grasp"] and turn["face_preserved"] and advanced_quarter
        return self.record(stage, success, skill=YAW_SKILL, before=before, turn=turn)

    def flip(self, target_face, slot, source):
        if slot == 2 and self.cube.xpos[0] >= NEAR_LIMIT_X_M:
            if not self.handoffs.set_down(self.cube):
                return self.record(RELOCATE, False, reason="set_down_before_transfer")
            before = pose(self.cube)
            relocated = relocate_for_flip_0_to_2(self.sim, self.cube_number, face=source)
            if not self.record(RELOCATE, relocated, before=before):
                return False
        if not self.handoffs.park_arm(self.cube, self.keyframe):
            return self.record(FLIP, False, reason="tabletop_start", slot=slot, target_face=target_face)
        if slot == 2 and self.cube.xpos[0] >= NEAR_LIMIT_X_M:
            return self.record(RELOCATE, False, reason="x_outside_near_zone_after_park")
        before = pose(self.cube)
        skill = FLIP_SKILLS[slot]
        monitor = GraspTurn(self.sim, self.cube, source, target_face)
        self.policies.run(self.sim, skill, after_step=monitor.update)
        result = monitor.result()
        return self.record(FLIP, result["goal_reached"], skill=skill, before=before,
                           target_face=target_face, flip=result)

    def solve(self, goal_face, goal_yaw, cell):
        while top_face(self.cube) != goal_face:
            source = top_face(self.cube)
            target, slot, yaw_first, right = flip_route(self.cube, goal_face)
            if yaw_first:
                if not self.turn(TURN_TO_SLOT):
                    return False
                if not self.handoffs.set_down(self.cube):
                    return self.record(TURN_TO_SLOT, False, reason="set_down_after_yaw")
                normal = (self.cube.xmat.reshape(3, 3) @ FACE_NORMALS[target])[:2]
                slot_sign = 1 if slot == 2 else -1
                aligned = slot_sign * (normal @ right) >= SLOT_ALIGNMENT
                if not aligned:
                    return self.record(TURN_TO_SLOT, False, reason="target_side_outside_slot",
                                       target_face=target, slot=slot)
            if not self.flip(target, slot, source):
                return False

        current_yaw = face_yaw(self.cube, goal_face)
        quarters = round(math.remainder(current_yaw - goal_yaw, math.tau) / QUARTER) % 4
        for _ in range(quarters):
            if not self.turn(TURN_PICTURE):
                return False
        if yaw_error(face_yaw(self.cube, goal_face), goal_yaw) > YAW_TOLERANCE + ROUNDING_TOLERANCE:
            return self.record(TURN_PICTURE, False, reason="target_yaw_outside_tolerance")

        if not self.handoffs.prepare_held(self.cube, QUARTER if cell == 0 else 0.0):
            return self.record(PLACE, False, reason="pickup_for_placement")
        skill = PLACE_SKILLS[cell]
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
        for _ in range(8):
            sim.step(sim.data.ctrl.copy(), render=False)
        chain = Chain(sim, policies, keyframe, number)
        if not upright(chain.cube, 0) or not on_table(sim, chain.cube):
            raise RuntimeError(f"Layout {episode} must start with face 0 on the table")
        initial = pose(chain.cube)
        print(f"{episode}/{EPISODES}: {chain.cube.name} at {keyframe} -> {face}, {yaw_index * 90}°, {cell}", flush=True)
        success = chain.solve(face, yaw, cell)
        score = final_score(sim, chain.cube, face, yaw, cell)
        trials.append({
            "episode": episode, "keyframe": keyframe, "cube": chain.cube.name,
            "goal": {"face": face, "yaw_deg": yaw_index * 90, "cell": cell},
            "initial": initial, "final": pose(chain.cube), "steps": chain.steps,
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
