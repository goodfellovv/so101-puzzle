"""Run each ACT checkpoint on 10 new SO-101 puzzle layouts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from PIL import Image

from act_pipeline import CAMERA_KEYS, SKILLS, STATE_KEY
from act_pipeline.grasp_metrics import GraspTurn
from act_pipeline.held_layout import HeldYaw, sample_held_layout
from act_pipeline.held_placement import DIAGNOSTIC_TOLERANCE, placement_result
from act_pipeline.layout import flip_faces, sample_layout
from act_pipeline.staged_yaw import StagedYaw
from expert_place import (
    XY_JITTER, YAW_JITTER, cell_center, face_yaw, on_table, top_face, upright, yaw_error,
)
from expert_yaw import MAX_CENTER_DRIFT, TURN
from sim import (
    CUBES, FACE_NORMALS, JOINTS,
    POSITION_TOLERANCE, ROUNDING_TOLERANCE, YAW_TOLERANCE, Sim,
)

EPISODES = 10
SEED = 341727


def cube_poses(sim, names=CUBES):
    poses = {}
    for name in names:
        body = sim.data.body(name)
        face = top_face(body)
        poses[name] = {"center_m": body.xpos.tolist(), "face_up": face, "yaw_rad": face_yaw(body, face)}
    return poses


def score(sim, skill, initial, *, require_support=False):
    cell_xy = None
    if skill.startswith("data/place/"):
        cell = int(skill.rsplit("_", 1)[-1])
        cell_xy = cell_center(sim, cell)[:2]

    results = {}
    for name, pose in initial.items():
        cube = sim.data.body(name)
        face = pose["face_up"]
        if skill.startswith("data/flip/"):
            source, target = flip_faces(skill)
            if face != source:
                continue
            normal_z = cube.xmat.reshape(3, 3)[2] @ FACE_NORMALS[target]
            tilt = math.degrees(math.acos(float(np.clip(normal_z, -1.0, 1.0))))
            supported = on_table(sim, cube)
            results[name] = {
                "success": bool(upright(cube, target) and supported),
                "tilt_deg": tilt,
                "on_table": bool(supported),
            }
        else:
            same_face = top_face(cube) == face
            if skill == "data/yaw":
                target_yaw = pose["yaw_rad"] + TURN
                target_xy = pose["center_m"][:2]
                tolerance = MAX_CENTER_DRIFT
            else:
                target_yaw = pose["yaw_rad"]
                target_xy = cell_xy
                tolerance = POSITION_TOLERANCE
            error = yaw_error(face_yaw(cube, face), target_yaw)
            distance = np.linalg.norm(cube.xpos[:2] - target_xy)
            supported = on_table(sim, cube)
            orientation_ok = same_face and error <= YAW_TOLERANCE + ROUNDING_TOLERANCE
            ready = orientation_ok and (supported or not require_support)
            results[name] = {
                "success": bool(ready and distance <= tolerance + ROUNDING_TOLERANCE),
                "same_face": same_face,
                "yaw_error_deg": math.degrees(error),
                "center_error_m": float(distance),
                "on_table": supported,
            }
            if cell_xy is not None:
                results[name]["success_at_8_mm"] = bool(
                    ready and distance <= DIAGNOSTIC_TOLERANCE + ROUNDING_TOLERANCE,
                )
    return results


def observation(frames, qpos, size):
    batch = {STATE_KEY: torch.from_numpy(qpos.astype(np.float32))}
    for camera, key in CAMERA_KEYS.items():
        frame = frames[camera]
        if frame.shape[:2] != size[::-1]:
            frame = np.array(Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR))
        batch[key] = torch.from_numpy(frame).permute(2, 0, 1).float() / 255
    return batch


def initial_observation(sim):
    qpos = np.array([sim.data.joint(name).qpos[0] for name in JOINTS])
    return sim.render_frames(), qpos


@torch.inference_mode()
def rollout(
    sim, policy, preprocessor, postprocessor, skill, size, horizon, rng, *,
    single_cube=False, max_start_x=None, jaw_yaw_offset=None, staging_position_m=None,
):
    names = CUBES
    turn = None
    held_yaw = None
    carried_cube = None
    if single_cube:
        if jaw_yaw_offset is None:
            keyframe, cube_number = sample_layout(sim, skill, rng, single_cube=True, max_start_x=max_start_x)
        else:
            keyframe, cube_number, _ = sample_held_layout(sim, rng, jaw_yaw_offset=jaw_yaw_offset)
        names = (CUBES[cube_number],)
        if skill.startswith("data/flip/"):
            turn = GraspTurn(sim, sim.data.body(names[0]), *flip_faces(skill))
        elif skill == "data/yaw" and jaw_yaw_offset is not None:
            cube = sim.data.body(names[0])
            face = top_face(cube)
            if staging_position_m is None:
                held_yaw = HeldYaw(sim, cube, face)
            else:
                held_yaw = StagedYaw(sim, cube, face, staging_position_m, jaw_yaw_offset)
        else:
            carried_cube = sim.data.body(names[0])
    else:
        keyframe = sample_layout(sim, skill, rng)
    initial = cube_poses(sim, names)
    face_preserved = True
    max_drift = 0.0
    accumulated_yaw = 0.0
    if carried_cube is not None:
        start_xy = carried_cube.xpos[:2].copy()
        start_face = top_face(carried_cube)
        previous_yaw = face_yaw(carried_cube, start_face)
    frames, qpos = initial_observation(sim)
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()
    for _ in range(horizon):
        batch = preprocessor(observation(frames, qpos, size))
        action = postprocessor(policy.select_action(batch)).squeeze(0).numpy()
        frames, qpos, _ = sim.step(action)
        if turn is not None:
            turn.update()
        if held_yaw is not None:
            held_yaw.update()
        if carried_cube is not None:
            face_preserved &= top_face(carried_cube) == start_face
            if skill == "data/yaw":
                max_drift = max(max_drift, float(np.linalg.norm(carried_cube.xpos[:2] - start_xy)))
                current_yaw = face_yaw(carried_cube, start_face)
                accumulated_yaw += math.remainder(current_yaw - previous_yaw, math.tau)
                previous_yaw = current_yaw
    if held_yaw is not None:
        by_cube = {names[0]: held_yaw.result()}
    elif carried_cube is not None and jaw_yaw_offset is not None:
        cell = int(skill.rsplit("_", 1)[-1])
        pose = initial[carried_cube.name]
        by_cube = {carried_cube.name: placement_result(sim, carried_cube, cell, pose["face_up"], pose["yaw_rad"])}
    else:
        by_cube = score(sim, skill, initial, require_support=single_cube)
    if carried_cube is not None:
        result = by_cube[carried_cube.name]
        result["face_preserved"] = face_preserved
        result["success"] &= face_preserved
        if skill == "data/yaw":
            result["max_center_drift_m"] = max_drift
            result["clockwise_rotation_deg"] = math.degrees(-accumulated_yaw)
            result["success"] &= (max_drift <= MAX_CENTER_DRIFT + ROUNDING_TOLERANCE
                                  and abs(accumulated_yaw - TURN) <= YAW_TOLERANCE + ROUNDING_TOLERANCE)
        else:
            result["success_at_8_mm"] &= face_preserved
    trial = {
        "success": any(result["success"] for result in by_cube.values()),
        "base_keyframe": keyframe,
        "initial_poses": initial,
        "final_poses": cube_poses(sim, names),
        "by_cube": by_cube,
    }
    if turn is not None:
        trial.update(turn.result())
    if skill.startswith("data/place/"):
        trial["success_at_8_mm"] = any(result["success_at_8_mm"] for result in by_cube.values())
    return trial


def evaluate_skill(
    sim, skill, checkpoint, device, seed, *, horizon_steps=None, single_cube=False, temporal_ensemble_coeff=None,
    max_start_x=None, jaw_yaw_offset=None, staging_position_m=None,
):
    source = json.loads((checkpoint / "source.json").read_text())
    if source["dataset_folder"] != skill:
        raise ValueError(f"Wrong checkpoint for {skill}: {checkpoint}")
    size = tuple(source["image_size"])
    horizon = horizon_steps if horizon_steps is not None else math.ceil(1.25 * (source["max_episode_steps"] + 1))
    overrides = [f"--device={device}"]
    if temporal_ensemble_coeff is not None:
        overrides.extend(["--n_action_steps=1", f"--temporal_ensemble_coeff={temporal_ensemble_coeff}"])
    config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=overrides)
    policy = ACTPolicy.from_pretrained(checkpoint, config=config, strict=True)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    trials = []
    for episode in range(EPISODES):
        rng = np.random.default_rng([seed, SKILLS.index(skill), episode])
        trial = rollout(
            sim, policy, preprocessor, postprocessor, skill, size, horizon, rng,
            single_cube=single_cube, max_start_x=max_start_x, jaw_yaw_offset=jaw_yaw_offset,
            staging_position_m=staging_position_m,
        )
        trials.append({"episode": episode, **trial})
        print(f"{skill}: {episode + 1}/{EPISODES}, success={trial['success']}", flush=True)
    result = {
        "dataset_folder": skill,
        "successes": sum(trial["success"] for trial in trials),
        "episodes": EPISODES,
        "horizon_steps": horizon,
        "trials": trials,
    }
    if jaw_yaw_offset is not None:
        result.update(cubes_in_scene=1, start_held=True, jaw_yaw_offset_deg=math.degrees(jaw_yaw_offset),
                      accepted=result["successes"] >= 7)
        if staging_position_m is not None:
            result.update(
                staging_position_m=staging_position_m,
                staged_trials=sum(next(iter(trial["by_cube"].values()))["staged"] for trial in trials),
            )
    elif single_cube:
        result.update(cubes_on_table=1, max_start_x_m=max_start_x)
    if single_cube and skill.startswith("data/flip/"):
        result["flips_in_grasp"] = sum(trial["flipped_in_grasp"] for trial in trials)
        result["successful_grasp_flips"] = sum(trial["success"] and trial["flipped_in_grasp"] for trial in trials)
        result["accepted"] = result["successes"] >= 7 and 2 * result["successful_grasp_flips"] >= result["successes"]
    if skill.startswith("data/place/"):
        result["successes_at_8_mm"] = sum(trial["success_at_8_mm"] for trial in trials)
    if temporal_ensemble_coeff is not None:
        result.update(n_action_steps=config.n_action_steps, temporal_ensemble_coeff=config.temporal_ensemble_coeff)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--horizon-steps", type=int, help="Reuse a previous evaluation horizon")
    parser.add_argument("--skill", action="append", choices=SKILLS, help="Repeat to select specific folders")
    parser.add_argument("--single-cube", action="store_true", help="Use one cube for selected skills")
    parser.add_argument("--temporal-ensemble-coeff", type=float, help="Predict a new chunk at every step and average")
    parser.add_argument("--dataset-audit", "--grasp-audit", type=Path, help="Use the seed and zone of a replayed dataset")
    args = parser.parse_args()
    if args.horizon_steps is not None and args.horizon_steps < 1:
        parser.error("--horizon-steps must be positive")
    if args.single_cube and not args.skill:
        parser.error("--single-cube requires one or more skills")
    if args.temporal_ensemble_coeff is not None and (
        not math.isfinite(args.temporal_ensemble_coeff) or args.temporal_ensemble_coeff < 0
    ):
        parser.error("--temporal-ensemble-coeff must be finite and nonnegative")
    max_start_x = None
    jaw_yaw_offset = None
    staging_position_m = None
    if args.dataset_audit is not None:
        audit = json.loads(args.dataset_audit.read_text())
        if args.skill != [audit["skill"]] or audit["episodes"] != 40 or audit["replayed"] != 40:
            parser.error("--dataset-audit requires the corresponding set of 40 replayed demonstrations")
        if not args.single_cube or args.seed != audit["evaluation_seed"] or args.seed == audit["collection_seed"]:
            parser.error("Use the predeclared held-out seed with --single-cube")
        if args.horizon_steps != 145 or args.temporal_ensemble_coeff != 0.01:
            parser.error("Use horizon 145 and temporal averaging 0.01 for the dataset evaluation")
        max_start_x = audit["max_start_x_m"]
        if audit.get("start_held"):
            if audit["skill"] != "data/yaw" and not audit["skill"].startswith("data/place/"):
                parser.error("A held layout requires a compatible skill")
            jaw_yaw_offset = math.radians(audit["jaw_yaw_offset_deg"])
        staging_position_m = audit.get("staging_position_m")
        if staging_position_m is not None and (
            audit["skill"] != "data/yaw" or jaw_yaw_offset is None
            or np.shape(staging_position_m) != (3,) or not np.isfinite(staging_position_m).all()
        ):
            parser.error("A staging pose requires a held yaw layout and three finite coordinates")
    torch.set_num_threads(1)
    results = {
        "seed": args.seed, "xy_jitter_m": XY_JITTER, "yaw_jitter_deg": math.degrees(YAW_JITTER),
        "policies": {},
    }
    sim = Sim()
    try:
        for skill in args.skill or SKILLS:
            results["policies"][skill] = evaluate_skill(
                sim, skill, args.models / skill, args.device, args.seed, horizon_steps=args.horizon_steps,
                single_cube=args.single_cube, temporal_ensemble_coeff=args.temporal_ensemble_coeff, max_start_x=max_start_x,
                jaw_yaw_offset=jaw_yaw_offset, staging_position_m=staging_position_m,
            )
    finally:
        sim.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
