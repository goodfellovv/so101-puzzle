"""Run each ACT checkpoint on 10 new SO-101 puzzle layouts."""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from PIL import Image

from act_pipeline import CAMERA_KEYS, SKILLS, STATE_KEY
from expert_place import CARDINAL_YAWS, face_yaw, on_table, prepare_cube, top_face, upright, yaw_error
from sim import (
    CELL_CENTERS, CUBES, FACE_NORMALS, JOINTS, KEYFRAMES,
    POSITION_TOLERANCE, ROUNDING_TOLERANCE, YAW_TOLERANCE, Sim,
)

EPISODES = 10
SEED = 341727
XY_JITTER = 0.008
YAW_JITTER = math.radians(8)
YAW_CENTER_TOLERANCE = 0.020


def flip_faces(skill):
    return tuple(map(int, skill.rsplit("/", 1)[-1].split("_to_")))


def sample_layout(sim, skill, rng):
    source_face = flip_faces(skill)[0] if skill.startswith("data/flip/") else None
    for _ in range(100):
        keyframe = KEYFRAMES[int(rng.integers(len(KEYFRAMES)))]
        sim.reset(keyframe)
        for name in CUBES:
            joint = sim.data.joint(f"{name}_free")
            joint.qpos[:2] += rng.uniform(-XY_JITTER, XY_JITTER, size=2)
            half_angle = rng.uniform(-YAW_JITTER, YAW_JITTER) / 2
            offset = np.array((math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)))
            mujoco.mju_mulQuat(joint.qpos[3:], offset, joint.qpos[3:].copy())
        mujoco.mj_forward(sim.model, sim.data)
        if source_face == 0:
            return keyframe

        cube = sim.data.body(CUBES[int(rng.integers(len(CUBES)))])
        if source_face is not None:
            face, yaw = source_face, face_yaw(cube, 0)
        else:
            face = int(rng.integers(len(FACE_NORMALS)))
            yaw = rng.uniform(-math.pi, math.pi) if skill == "data/yaw" else rng.choice(CARDINAL_YAWS)
        if prepare_cube(sim, cube, face, yaw):
            return keyframe
    raise RuntimeError(f"Could not sample a valid starting layout for {skill}")


def cube_poses(sim):
    poses = {}
    for name in CUBES:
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
def rollout(sim, policy, preprocessor, postprocessor, skill, size, horizon, rng):
    keyframe = sample_layout(sim, skill, rng)
    initial = cube_poses(sim)
    frames, qpos = initial_observation(sim)
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()
    for _ in range(horizon):
        batch = preprocessor(observation(frames, qpos, size))
        action = postprocessor(policy.select_action(batch)).squeeze(0).numpy()
        frames, qpos, _ = sim.step(action)
    by_cube = score(sim, skill, initial)
    return {
        "success": any(result["success"] for result in by_cube.values()),
        "base_keyframe": keyframe,
        "initial_poses": initial,
        "final_poses": cube_poses(sim),
        "by_cube": by_cube,
    }


def evaluate_skill(sim, skill, checkpoint, device, seed):
    source = json.loads((checkpoint / "source.json").read_text())
    if source["dataset_folder"] != skill:
        raise ValueError(f"Wrong checkpoint for {skill}: {checkpoint}")
    size = tuple(source["image_size"])
    horizon = math.ceil(1.25 * (source["max_episode_steps"] + 1))
    config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=[f"--device={device}"])
    policy = ACTPolicy.from_pretrained(checkpoint, config=config, strict=True)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    trials = []
    for episode in range(EPISODES):
        rng = np.random.default_rng([seed, SKILLS.index(skill), episode])
        trial = rollout(sim, policy, preprocessor, postprocessor, skill, size, horizon, rng)
        trials.append({"episode": episode, **trial})
        print(f"{skill}: {episode + 1}/{EPISODES}, success={trial['success']}", flush=True)
    return {
        "dataset_folder": skill,
        "successes": sum(trial["success"] for trial in trials),
        "episodes": EPISODES,
        "horizon_steps": horizon,
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skill", action="append", choices=SKILLS, help="Repeat to select specific folders")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = {
        "seed": args.seed, "xy_jitter_m": XY_JITTER, "yaw_jitter_deg": math.degrees(YAW_JITTER),
        "policies": {},
    }
    sim = Sim()
    try:
        for skill in args.skill or SKILLS:
            results["policies"][skill] = evaluate_skill(sim, skill, args.models / skill, args.device, args.seed)
    finally:
        sim.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
