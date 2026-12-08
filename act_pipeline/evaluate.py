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
from act_pipeline.layout import flip_faces, sample_layout
from expert_place import (
    XY_JITTER, YAW_JITTER, face_yaw, on_table, top_face, upright, yaw_error,
)
from sim import (
    CELL_CENTERS, CUBES, FACE_NORMALS, JOINTS,
    POSITION_TOLERANCE, ROUNDING_TOLERANCE, YAW_TOLERANCE, Sim,
)

EPISODES = 10
SEED = 341727
YAW_CENTER_TOLERANCE = 0.020


def cube_poses(sim, names=CUBES):
    poses = {}
    for name in names:
        body = sim.data.body(name)
        face = top_face(body)
        poses[name] = {"center_m": body.xpos.tolist(), "face_up": face, "yaw_rad": face_yaw(body, face)}
    return poses


def score(sim, skill, initial):
    cell_xy = None
    if skill.startswith("data/place/"):
        cell = int(skill.rsplit("_", 1)[-1])
        area = sim.data.body("assembly_area")
        cell_xy = area.xpos[:2] + area.xmat.reshape(3, 3)[:2, :2] @ CELL_CENTERS[cell]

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
                target_yaw = pose["yaw_rad"] - math.pi / 2
                target_xy = pose["center_m"][:2]
                tolerance = YAW_CENTER_TOLERANCE
            else:
                target_yaw = pose["yaw_rad"]
                target_xy = cell_xy
                tolerance = POSITION_TOLERANCE
            error = yaw_error(face_yaw(cube, face), target_yaw)
            distance = np.linalg.norm(cube.xpos[:2] - target_xy)
            results[name] = {
                "success": bool(same_face and error <= YAW_TOLERANCE + ROUNDING_TOLERANCE
                                and distance <= tolerance + ROUNDING_TOLERANCE),
                "same_face": same_face,
                "yaw_error_deg": math.degrees(error),
                "center_error_m": float(distance),
            }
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
def rollout(sim, policy, preprocessor, postprocessor, skill, size, horizon, rng, *, single_cube=False, max_start_x=None):
    names = CUBES
    turn = None
    if single_cube:
        keyframe, cube_number = sample_layout(sim, skill, rng, single_cube=True, max_start_x=max_start_x)
        names = (CUBES[cube_number],)
        if skill.startswith("data/flip/"):
            turn = GraspTurn(sim, sim.data.body(names[0]), *flip_faces(skill))
    else:
        keyframe = sample_layout(sim, skill, rng)
    initial = cube_poses(sim, names)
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
    by_cube = score(sim, skill, initial)
    trial = {
        "success": any(result["success"] for result in by_cube.values()),
        "base_keyframe": keyframe,
        "initial_poses": initial,
        "final_poses": cube_poses(sim, names),
        "by_cube": by_cube,
    }
    if turn is not None:
        trial.update(turn.result())
    return trial


def evaluate_skill(
    sim, skill, checkpoint, device, seed, *, horizon_steps=None, single_cube=False, temporal_ensemble_coeff=None,
    max_start_x=None,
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
            single_cube=single_cube, max_start_x=max_start_x,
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
    if single_cube:
        result.update(cubes_on_table=1, max_start_x_m=max_start_x)
    if single_cube and skill.startswith("data/flip/"):
        result["flips_in_grasp"] = sum(trial["flipped_in_grasp"] for trial in trials)
        result["successful_grasp_flips"] = sum(trial["success"] and trial["flipped_in_grasp"] for trial in trials)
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
    parser.add_argument("--single-cube", action="store_true", help="Keep one cube on the table for selected flips")
    parser.add_argument("--temporal-ensemble-coeff", type=float, help="Predict a new chunk at every step and average")
    parser.add_argument("--grasp-audit", type=Path, help="Use the predeclared seed and zone of a replayed grasp dataset")
    args = parser.parse_args()
    if args.horizon_steps is not None and args.horizon_steps < 1:
        parser.error("--horizon-steps must be positive")
    if args.single_cube and (not args.skill or any(not skill.startswith("data/flip/") for skill in args.skill)):
        parser.error("--single-cube requires one or more flip skills")
    if args.temporal_ensemble_coeff is not None and (
        not math.isfinite(args.temporal_ensemble_coeff) or args.temporal_ensemble_coeff < 0
    ):
        parser.error("--temporal-ensemble-coeff must be finite and nonnegative")
    max_start_x = None
    if args.grasp_audit is not None:
        audit = json.loads(args.grasp_audit.read_text())
        if args.skill != [audit["skill"]] or audit["episodes"] != 40 or audit["replayed"] != 40:
            parser.error("--grasp-audit requires the corresponding set of 40 replayed grasps")
        if not args.single_cube or args.seed != audit["evaluation_seed"] or args.seed == audit["collection_seed"]:
            parser.error("Use the predeclared held-out seed with --single-cube")
        if args.horizon_steps != 145 or args.temporal_ensemble_coeff != 0.01:
            parser.error("Use horizon 145 and temporal averaging 0.01 for the grasp evaluation")
        max_start_x = audit["max_start_x_m"]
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
            )
    finally:
        sim.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
