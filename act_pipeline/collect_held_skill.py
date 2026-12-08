"""Collect and replay narrow skills that start with the cube held."""

import argparse
import json
import math
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from act_pipeline import SKILLS
from act_pipeline.collect_relative_grasp import EPISODES, ROTATION_LIMIT_DEG, render_dataset
from act_pipeline.collect_strict_flip import spaced
from act_pipeline.held_layout import HeldYaw, held_angle_error, held_reference, in_jaws, sample_held_layout
from act_pipeline.held_placement import place_controls, placement_result
from expert_flip_grasp import DOWN, FlipIK, move_gripper
from expert_place import (
    CLOSED, OPEN, XY_JITTER, YAW_JITTER, down_rotation, face_yaw, on_table, top_face, yaw_error, yaw_of,
)
from expert_yaw import TURN
from sim import CUBES, JOINTS, YAW_TOLERANCE, Sim

YAW_SKILL = "data/yaw"
HELD_SKILLS = (YAW_SKILL, *(skill for skill in SKILLS if skill.startswith("data/place/")))
HORIZON = 145
TURN_TICKS = 46


def start_episode(sim, seed, jaw_yaw_offset):
    keyframe, number, meta = sample_held_layout(sim, np.random.default_rng(seed), jaw_yaw_offset=jaw_yaw_offset)
    cube = sim.data.body(CUBES[number])
    return cube, {**meta, "keyframe": keyframe, "cube": number, "layout_seed": seed,
                  "jaw_yaw_offset_deg": math.degrees(jaw_yaw_offset), "start_held": True}


def turn_controls(sim, ik, cube):
    site = sim.data.site("gripperframe")
    rotation = site.xmat.reshape(3, 3).copy()
    center = cube.xpos.copy()
    offset = rotation.T @ (center - site.xpos)
    initial_wrist_yaw = yaw_of(rotation[:, 2])
    ik.data.qpos[:] = sim.data.qpos
    action = sim.data.ctrl.copy()
    steps = []

    def held_in_air():
        return in_jaws(sim, cube) and not on_table(sim, cube)

    if not move_gripper(sim, steps, action, 6, check=held_in_air):
        return None
    for tick in range(1, TURN_TICKS + 1):
        fraction = tick / TURN_TICKS
        yaw = initial_wrist_yaw + TURN * fraction**2 * (3 - 2 * fraction)
        position = center - down_rotation(yaw) @ offset
        target = ik.pick(position, DOWN, yaw, CLOSED, action)
        if target is None or abs(target[4] - action[4]) > math.pi:
            return None
        action = target
        if not move_gripper(sim, steps, action, 1, check=held_in_air):
            return None
    if not move_gripper(sim, steps, action, HORIZON - len(steps), check=held_in_air):
        return None
    return np.stack([action for _, action, _ in steps]), np.stack([qpos for _, _, qpos in steps]), {}


def replay(sim, skill, episode, _max_start_x, verification, *, render=False):
    actions, states, meta = episode
    jaw_yaw_offset = math.radians(meta["jaw_yaw_offset_deg"])
    cube, initial = start_episode(sim, meta["layout_seed"], jaw_yaw_offset)
    for field in ("keyframe", "cube", "face_up"):
        if initial[field] != meta[field]:
            raise ValueError(f"Replay layout differs at {field}")
    np.testing.assert_allclose(cube.xpos, meta["initial_pose"]["center_m"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(cube.xquat, meta["initial_pose"]["quaternion_wxyz"], rtol=0, atol=1e-8)
    if actions.shape != states.shape or actions.shape != (HORIZON, len(JOINTS)) or not np.isfinite(actions).all():
        raise ValueError("Invalid held skill commands")
    site = sim.data.site("gripperframe")
    reference = held_reference(jaw_yaw_offset)
    if skill == YAW_SKILL:
        yield from replay_yaw(sim, cube, site, initial["face_up"], reference, actions, verification, render)
    else:
        cell = int(skill.rsplit("_", 1)[-1])
        yield from replay_place(sim, cube, site, initial["face_up"], reference, cell,
                                meta["release_step"], actions, verification, render)


def replay_yaw(sim, cube, site, face, reference, actions, verification, render):
    if not np.all(actions[:, -1] == CLOSED):
        raise ValueError("The yaw expert must keep its grip")

    tracker = HeldYaw(sim, cube, face)
    max_error = held_angle_error(cube, site, face, reference)
    for tick, action in enumerate(actions):
        frames, qpos, _ = sim.step(action)
        tracker.update()
        if not tracker.kept_in_grasp or not tracker.face_preserved:
            raise ValueError(f"Lost the source face or grasp at step {tick}")
        error = held_angle_error(cube, site, tracker.face, reference)
        if error > ROTATION_LIMIT_DEG:
            raise ValueError(f"Held orientation shifted {error:.4f} degrees at step {tick}")
        max_error = max(max_error, error)
        if render:
            yield frames, action, qpos
    verification.update(tracker.result(), max_held_error_deg=max_error)
    if not verification["success"]:
        raise ValueError("Replay did not make a clockwise quarter turn in place")


def replay_place(sim, cube, site, face, reference, cell, release_step, actions, verification, render):
    if not 0 < release_step < len(actions):
        raise ValueError("Invalid placement release step")
    if not np.all(actions[:release_step, -1] == CLOSED) or not np.all(actions[release_step:, -1] == OPEN):
        raise ValueError("Expected one release after carrying the cube")
    initial_yaw = face_yaw(cube, face)
    max_error = held_angle_error(cube, site, face, reference)
    for tick, action in enumerate(actions):
        if tick == release_step and not on_table(sim, cube):
            raise ValueError("Cube was airborne before the expert opened the jaws")
        frames, qpos, _ = sim.step(action)
        if top_face(cube) != face or yaw_error(face_yaw(cube, face), initial_yaw) > YAW_TOLERANCE:
            raise ValueError(f"Cube orientation changed at step {tick}")
        if tick < release_step and not on_table(sim, cube):
            if not in_jaws(sim, cube):
                raise ValueError(f"Lost the airborne grasp at step {tick}")
            error = held_angle_error(cube, site, face, reference)
            if error > ROTATION_LIMIT_DEG:
                raise ValueError(f"Held orientation shifted {error:.4f} degrees at step {tick}")
            max_error = max(max_error, error)
        if render:
            yield frames, action, qpos
    verification.update(placement_result(sim, cube, cell, face, initial_yaw), max_held_error_deg=max_error)
    if not verification["success"]:
        raise ValueError("Replay did not place the cube within two millimeters")


def plan(args):
    out = args.out / "plan"
    if out.exists():
        raise FileExistsError(out)
    jaw_yaw_offset = math.pi / 2 if args.opposite else 0.0
    rng = np.random.default_rng(args.collection_seed)
    sim = Sim(render=False)
    ik = FlipIK(sim.model, mujoco.MjData(sim.model))
    candidates = []
    cell = None if args.skill == YAW_SKILL else int(args.skill.rsplit("_", 1)[-1])
    for attempt in range(1, args.attempts + 1):
        seed = int(rng.integers(2**63))
        if seed == args.evaluation_seed:
            continue
        cube, meta = start_episode(sim, seed, jaw_yaw_offset)
        motion = turn_controls(sim, ik, cube) if cell is None else place_controls(sim, ik, cube, cell, HORIZON)
        if motion is None:
            continue
        verification = {}
        actions, states, details = motion
        meta.update(details)
        episode = actions, states, meta
        try:
            for _ in replay(sim, args.skill, episode, None, verification):
                pass
        except ValueError:
            continue
        if verification["max_held_error_deg"] <= 0.995:
            meta.update(layout_attempt=attempt, replay=verification, steps=HORIZON)
            candidates.append(episode)
    if len(candidates) < EPISODES:
        raise RuntimeError(f"Only {len(candidates)} valid demonstrations for {args.skill} from {args.attempts} starts")

    selected = list(islice(spaced(candidates), EPISODES))
    rows = [meta for _, _, meta in selected]
    xy = np.array([row["initial_pose"]["center_m"][:2] for row in rows])
    yaws = [row["jitter_yaw_deg"] for row in rows]
    summary = {
        "skill": args.skill, "start_held": True, "opposite": args.opposite, "max_start_x_m": None,
        "jaw_yaw_offset_deg": math.degrees(jaw_yaw_offset),
        "held_reference_in_top_face": held_reference(jaw_yaw_offset).tolist(),
        "collection_seed": args.collection_seed, "evaluation_seed": args.evaluation_seed,
        "episodes": len(selected), "replayed": len(selected), "attempts": args.attempts,
        "xy_jitter_m": XY_JITTER, "yaw_jitter_deg": math.degrees(YAW_JITTER),
        "xy_min_m": xy.min(axis=0).tolist(), "xy_max_m": xy.max(axis=0).tolist(),
        "yaw_jitter_range_deg": [min(yaws), max(yaws)],
        "keyframe_cube_counts": dict(Counter(f"{m['keyframe']}/{m['cube']}" for m in rows)),
        "max_held_error_deg": max(m["replay"]["max_held_error_deg"] for m in rows),
        "max_yaw_error_deg": max(m["replay"]["yaw_error_deg"] for m in rows),
        "frames_per_camera": len(selected) * HORIZON,
    }
    center_metric = "max_center_drift_m" if cell is None else "center_error_m"
    summary[center_metric] = max(m["replay"][center_metric] for m in rows)
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".plan-", dir=args.out) as temp:
        staged = Path(temp) / "plan"
        staged.mkdir()
        for index, (action, qpos, meta) in enumerate(selected):
            folder = staged / f"episode_{index:03d}"
            folder.mkdir()
            np.savez(folder / "steps.npz", action=action, qpos=qpos)
            (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        (staged / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(out)
    print(json.dumps(summary, indent=2), flush=True)


def main(default_skill=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("plan")
    collect.add_argument("--skill", choices=HELD_SKILLS, default=default_skill, required=default_skill is None)
    collect.add_argument("--out", type=Path, required=True)
    collect.add_argument("--collection-seed", type=int, required=True)
    collect.add_argument("--evaluation-seed", type=int, required=True)
    collect.add_argument("--attempts", type=int, default=128)
    collect.add_argument("--opposite", action="store_true")
    render = sub.add_parser("render")
    render.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "render":
        render_dataset(args.out, replay_episode=replay)
    else:
        if args.collection_seed == args.evaluation_seed:
            parser.error("The collection and evaluation seeds must differ")
        plan(args)


if __name__ == "__main__":
    main()
