"""Collect, replay and render one-cube yaw and placement demonstrations."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from act_pipeline import SKILLS
from act_pipeline.layout import sample_layout
from expert_place import cell_center, face_yaw, on_table, pick_and_set, save_episode, top_face, yaw_error
from expert_yaw import MAX_CENTER_DRIFT, TURN, turn_in_place, turn_with_centered_wrist
from sim import CUBES, POSITION_TOLERANCE, ROUNDING_TOLERANCE, YAW_TOLERANCE, Sim

TRANSPORT_SKILLS = tuple(skill for skill in SKILLS if not skill.startswith("data/flip/"))
EPISODES = 40
HORIZON = 145


def start_episode(sim, skill, layout_seed):
    rng = np.random.default_rng(layout_seed)
    keyframe, number = sample_layout(sim, skill, rng, single_cube=True)
    cube = sim.data.body(CUBES[number])
    face = top_face(cube)
    yaw = face_yaw(cube, face)
    assert on_table(sim, cube)
    table = sim.data.geom("table")
    half_extent = sim.model.geom("table").size[:2]
    if sum(np.all(np.abs(sim.data.body(name).xpos[:2] - table.xpos[:2]) < half_extent) for name in CUBES) != 1:
        raise ValueError(f"Layout {layout_seed} does not have one cube on the table")
    meta = {
        "layout_seed": layout_seed, "keyframe": keyframe, "cube": number, "face_up": face,
        "initial_yaw_rad": yaw, "cubes_on_table": 1,
        "initial_pose": {"center_m": cube.xpos.tolist(), "quaternion_wxyz": cube.xquat.tolist()},
    }
    if skill == "data/yaw":
        meta.update(target_xy_m=cube.xpos[:2].tolist(), target_yaw_rad=yaw + TURN, center_tolerance_m=MAX_CENTER_DRIFT)
    else:
        cell = int(skill.rsplit("_", 1)[-1])
        meta.update(cell=cell, target_xy_m=cell_center(sim, cell)[:2].tolist(), target_yaw_rad=yaw,
                    center_tolerance_m=POSITION_TOLERANCE)
    return cube, meta


def measure(sim, cube, meta):
    center_error = float(np.linalg.norm(cube.xpos[:2] - meta["target_xy_m"]))
    error = yaw_error(face_yaw(cube, meta["face_up"]), meta["target_yaw_rad"])
    same_face = top_face(cube) == meta["face_up"]
    supported = on_table(sim, cube)
    return {
        "center_error_m": center_error, "yaw_error_deg": math.degrees(error), "same_face": same_face,
        "on_table": supported,
        "success": bool(same_face and supported and error <= YAW_TOLERANCE + ROUNDING_TOLERANCE
                        and center_error <= meta["center_tolerance_m"] + ROUNDING_TOLERANCE),
    }


def sample_episode(sim, ik_data, skill, layout_seed, *, centered_wrist=False):
    cube, meta = start_episode(sim, skill, layout_seed)
    face = meta["face_up"]
    if skill == "data/yaw":
        expert = turn_with_centered_wrist if centered_wrist else turn_in_place
        steps = expert(sim, ik_data, cube, face)
    else:
        def preserve_orientation():
            return (top_face(cube) == face
                    and yaw_error(face_yaw(cube, face), meta["initial_yaw_rad"]) <= YAW_TOLERANCE + ROUNDING_TOLERANCE)

        steps = pick_and_set(sim, ik_data, cube, cell_center(sim, meta["cell"]), face, check=preserve_orientation)
    if steps is None or len(steps) > HORIZON or not measure(sim, cube, meta)["success"]:
        return None
    actions = np.stack([action for _, action, _ in steps])
    states = np.stack([qpos for _, _, qpos in steps])
    return actions, states, meta


def replay(sim, skill, actions, meta, result, *, render=False):
    cube, observed = start_episode(sim, skill, meta["layout_seed"])
    if any(observed[key] != meta[key] for key in ("keyframe", "cube", "face_up")):
        raise ValueError("Replay layout differs from the planned layout")
    for key in ("center_m", "quaternion_wxyz"):
        np.testing.assert_allclose(observed["initial_pose"][key], meta["initial_pose"][key], rtol=0, atol=1e-8)
    max_drift = 0.0
    for tick in range(HORIZON):
        action = actions[min(tick, len(actions) - 1)]
        frames, qpos, _ = sim.step(action)
        if top_face(cube) != meta["face_up"]:
            raise ValueError("The cube changed face during replay")
        if skill == "data/yaw":
            max_drift = max(max_drift, float(np.linalg.norm(cube.xpos[:2] - meta["target_xy_m"])))
        if render and tick < len(actions):
            yield frames, action, qpos
    result.update(measure(sim, cube, meta))
    if skill == "data/yaw":
        result["max_center_drift_m"] = max_drift
    if not result["success"] or max_drift > MAX_CENTER_DRIFT + ROUNDING_TOLERANCE:
        raise ValueError("Replay missed the requested pose tolerance")


def spaced_candidates(candidates):
    """Use separated positions and a spread of cube orientations."""
    xy = np.array([meta["initial_pose"]["center_m"][:2] for _, _, meta in candidates])
    yaw = np.array([meta["initial_yaw_rad"] for _, _, meta in candidates])
    face = np.eye(6)[[meta["face_up"] for _, _, meta in candidates]]
    features = np.column_stack((xy, 0.02 * np.cos(yaw), 0.02 * np.sin(yaw), 0.01 * face))
    nearest = np.full(len(candidates), np.inf)
    for _ in candidates:
        index = int(np.argmax(nearest))
        yield candidates[index]
        nearest = np.minimum(nearest, ((features - features[index]) ** 2).sum(axis=1))
        nearest[index] = -np.inf


def plan_dataset(args):
    out = args.out / "plan"
    if out.exists():
        raise FileExistsError(out)
    rng = np.random.default_rng([args.collection_seed, SKILLS.index(args.skill)])
    sim = Sim(render=False)
    ik_data = mujoco.MjData(sim.model)
    candidates = []
    for _ in range(args.attempts):
        seed = int(rng.integers(2**63))
        if seed != args.evaluation_seed:
            episode = sample_episode(sim, ik_data, args.skill, seed, centered_wrist=args.centered_wrist)
            if episode is not None:
                candidates.append(episode)
    print(f"{args.skill}: {len(candidates)} valid expert trajectories from {args.attempts} starts", flush=True)
    if len(candidates) < EPISODES:
        raise RuntimeError(f"{args.skill}: need at least {EPISODES} candidates")

    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".plan-", dir=args.out) as temp:
        staged = Path(temp) / "plan"
        staged.mkdir()
        selected = []
        for actions, states, meta in spaced_candidates(candidates):
            result = {}
            try:
                for _ in replay(sim, args.skill, actions, meta, result):
                    pass
            except ValueError as error:
                print(f"Rejected layout {meta['layout_seed']}: {error}", flush=True)
                continue
            folder = staged / f"episode_{len(selected):03d}"
            folder.mkdir()
            row = {**meta, "steps": len(actions), "replay": result}
            np.savez(folder / "steps.npz", action=actions, qpos=states)
            (folder / "meta.json").write_text(json.dumps(row, indent=2) + "\n")
            selected.append(row)
            if len(selected) == EPISODES:
                break
        if len(selected) != EPISODES:
            raise RuntimeError(f"{args.skill}: only {len(selected)} replayed trajectories")
        centers = np.array([row["initial_pose"]["center_m"][:2] for row in selected])
        summary = {
            "skill": args.skill, "collection_seed": args.collection_seed, "evaluation_seed": args.evaluation_seed,
            "episodes": EPISODES, "replayed": EPISODES, "max_start_x_m": None,
            "centered_wrist": args.centered_wrist,
            "frames_per_camera": sum(row["steps"] for row in selected), "evaluation_horizon": HORIZON,
            "xy_min_m": centers.min(axis=0).tolist(), "xy_max_m": centers.max(axis=0).tolist(),
            "max_replay_center_error_m": max(row["replay"]["center_error_m"] for row in selected),
            "max_replay_yaw_error_deg": max(row["replay"]["yaw_error_deg"] for row in selected),
        }
        (staged / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(out)
    print(json.dumps(summary, indent=2), flush=True)


def render_dataset(out):
    plan = out / "plan"
    skill = json.loads((plan / "audit.json").read_text())["skill"]
    raw = out / "raw" / skill
    raw.mkdir(parents=True, exist_ok=True)
    sim = Sim()
    try:
        for index in range(EPISODES):
            folder = plan / f"episode_{index:03d}"
            meta = json.loads((folder / "meta.json").read_text())
            destination = raw / folder.name
            if destination.exists():
                if json.loads((destination / "meta.json").read_text()) != meta:
                    raise ValueError(f"Existing episode differs from plan: {destination}")
                continue
            with np.load(folder / "steps.npz", allow_pickle=False) as data:
                actions = data["action"]
            save_episode(raw, index, replay(sim, skill, actions, meta, {}, render=True), meta)
            print(f"{skill}: rendered {index + 1}/{EPISODES}", flush=True)
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("--skill", required=True, choices=TRANSPORT_SKILLS)
    plan.add_argument("--collection-seed", type=int, required=True)
    plan.add_argument("--evaluation-seed", type=int, required=True)
    plan.add_argument("--attempts", type=int, default=128)
    plan.add_argument("--centered-wrist", action="store_true", help="Use the nearest jaw alignment for yaw")
    render = sub.add_parser("render")
    render.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "render":
        render_dataset(args.out)
        return
    if args.collection_seed == args.evaluation_seed:
        parser.error("The collection and evaluation seeds must differ")
    if args.centered_wrist and args.skill != "data/yaw":
        parser.error("--centered-wrist applies to yaw")
    plan_dataset(args)


if __name__ == "__main__":
    main()
