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
from expert_flip import park_other_cubes
from expert_place import (
    XY_JITTER, YAW_JITTER, face_yaw, has_grasp, on_table, prepare_target_cube, reset_scatter, top_face, upright,
    yaw_error,
)
from sim import (
    CELL_CENTERS, CUBES, FACE_NORMALS, JOINTS, KEYFRAMES,
    POSITION_TOLERANCE, ROUNDING_TOLERANCE, YAW_TOLERANCE, Sim,
)

EPISODES = 10
SEED = 341727
YAW_CENTER_TOLERANCE = 0.020
SINGLE_CUBE_FLIP = "data/flip/0_to_3"


def flip_faces(skill):
    return tuple(map(int, skill.rsplit("/", 1)[-1].split("_to_")))


def sample_layout(sim, skill, rng):
    source_face = flip_faces(skill)[0] if skill.startswith("data/flip/") else None
    for _ in range(100):
        keyframe = KEYFRAMES[int(rng.integers(len(KEYFRAMES)))]
        reset_scatter(sim, keyframe, rng)
        if source_face == 0:
            return keyframe

        cube = sim.data.body(CUBES[int(rng.integers(len(CUBES)))])
        if prepare_target_cube(sim, cube, rng, source_face=source_face, turn=skill == "data/yaw") is not None:
            return keyframe
    raise RuntimeError(f"Could not sample a valid starting layout for {skill}")


def evaluation_rng(skill, seed, episode):
    return np.random.default_rng([seed, SKILLS.index(skill), episode])


def sample_single_cube_layout(sim, skill, rng):
    keyframe = sample_layout(sim, skill, rng)
    cube_number = int(rng.integers(len(CUBES)))
    park_other_cubes(sim, cube_number)
    return keyframe, cube_number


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
    frames = {}
    for camera in CAMERA_KEYS:
        sim._renderer.update_scene(sim.data, camera=camera)
        frames[camera] = sim._renderer.render().copy()
    qpos = np.array([sim.data.joint(name).qpos[0] for name in JOINTS])
    return frames, qpos


@torch.inference_mode()
def rollout(sim, policy, preprocessor, postprocessor, skill, size, horizon, rng, *, single_cube=False):
    names = CUBES
    cube = None
    if single_cube:
        keyframe, cube_number = sample_single_cube_layout(sim, skill, rng)
        names = (CUBES[cube_number],)
        cube = sim.data.body(names[0])
    else:
        keyframe = sample_layout(sim, skill, rng)
    initial = cube_poses(sim, names)
    frames, qpos = initial_observation(sim)
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()
    lifted_face_zero = False
    flipped_in_grasp = False
    for _ in range(horizon):
        batch = preprocessor(observation(frames, qpos, size))
        action = postprocessor(policy.select_action(batch)).squeeze(0).numpy()
        frames, qpos, _ = sim.step(action)
        if cube is not None:
            if has_grasp(sim, cube) and not on_table(sim, cube):
                lifted_face_zero |= top_face(cube) == 0
                flipped_in_grasp |= lifted_face_zero and upright(cube, 3)
            else:
                lifted_face_zero = False
    by_cube = score(sim, skill, initial)
    trial = {
        "success": any(result["success"] for result in by_cube.values()),
        "base_keyframe": keyframe,
        "initial_poses": initial,
        "final_poses": cube_poses(sim, names),
        "by_cube": by_cube,
    }
    if single_cube:
        trial["flipped_in_grasp"] = bool(flipped_in_grasp)
    return trial


def evaluate_skill(
    sim, skill, checkpoint, device, seed, *, horizon_steps=None, single_cube=False, temporal_ensemble_coeff=None,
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
        rng = evaluation_rng(skill, seed, episode)
        trial = rollout(sim, policy, preprocessor, postprocessor, skill, size, horizon, rng, single_cube=single_cube)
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
        result.update(cubes_on_table=1, flips_in_grasp=sum(trial["flipped_in_grasp"] for trial in trials))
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
    parser.add_argument("--single-cube", action="store_true", help="Keep one cube on the table for the 0 to 3 flip")
    parser.add_argument("--temporal-ensemble-coeff", type=float, help="Predict a new chunk at every step and average")
    args = parser.parse_args()
    if args.horizon_steps is not None and args.horizon_steps < 1:
        parser.error("--horizon-steps must be positive")
    if args.single_cube and args.skill != [SINGLE_CUBE_FLIP]:
        parser.error(f"--single-cube requires --skill {SINGLE_CUBE_FLIP}")
    if args.temporal_ensemble_coeff is not None and (
        not math.isfinite(args.temporal_ensemble_coeff) or args.temporal_ensemble_coeff < 0
    ):
        parser.error("--temporal-ensemble-coeff must be finite and nonnegative")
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
                single_cube=args.single_cube, temporal_ensemble_coeff=args.temporal_ensemble_coeff,
            )
    finally:
        sim.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
