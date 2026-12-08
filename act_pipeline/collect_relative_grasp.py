"""Plan, replay and render fixed relative grasps for single-cube ACT flips."""

import argparse
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from act_pipeline import SKILLS
from act_pipeline.collect_grasp_flips import GRASP_SKILLS
from act_pipeline.grasp_metrics import GraspTurn, angle_deg, opposing_jaw_contact, wrist_in_cube
from act_pipeline.layout import NEAR_LIMIT_X_M, flip_faces, sample_layout
from expert_flip_grasp import DOWN, FlipIK, cube_between_open_jaws, flip_with_grasp, grasp_waypoints, top_down_grasp_yaw
from expert_place import (
    CLOSED, OPEN, XY_JITTER, YAW_JITTER, down_rotation, face_yaw, on_table,
    save_episode, table_height, top_face, upright,
)
from sim import CUBES, JOINTS, Sim

EPISODES = 40
ROTATION_LIMIT_DEG = 1.0


def start_episode(sim, skill, layout_seed, max_start_x):
    rng = np.random.default_rng(layout_seed)
    keyframe, number = sample_layout(sim, skill, rng, single_cube=True, max_start_x=max_start_x)
    cube = sim.data.body(CUBES[number])
    nominal = sim.model.key(keyframe).qpos[sim.model.joint(f"{cube.name}_free").qposadr[0]:][:7]
    nominal_rotation = np.empty(9)
    mujoco.mju_quat2Mat(nominal_rotation, nominal[3:])
    source, target = flip_faces(skill)
    nominal_yaw = math.atan2(nominal_rotation[3], nominal_rotation[0])
    delta_xy = cube.xpos[:2] - nominal[:2]
    delta_yaw = math.remainder(face_yaw(cube, source) - nominal_yaw, math.tau)
    if np.max(np.abs(delta_xy)) > XY_JITTER + 1e-8 or abs(delta_yaw) > YAW_JITTER + 1e-8:
        raise ValueError(f"Layout {layout_seed} exceeds XY or yaw jitter")
    table = sim.data.geom("table")
    half_extent = sim.model.geom("table").size[:2]
    cubes_present = sum(np.all(np.abs(sim.data.body(name).xpos[:2] - table.xpos[:2]) < half_extent) for name in CUBES)
    if cubes_present != 1 or not upright(cube, source):
        raise ValueError(f"Layout {layout_seed} has the wrong starting state")
    metadata = {
        "layout_seed": layout_seed, "keyframe": keyframe, "cube": number,
        "face_from": source, "face_to": target, "cubes_on_table": 1,
        "initial_pose": {"center_m": cube.xpos.tolist(), "quaternion_wxyz": cube.xquat.tolist()},
        "jitter_xy_m": delta_xy.tolist(), "jitter_yaw_deg": math.degrees(delta_yaw),
    }
    return cube, metadata


def sample_grasp(sim, ik, skill, layout_seed, settings):
    cube, meta = start_episode(sim, skill, layout_seed, settings["max_start_x_m"])
    ik.data.qpos[:] = sim.data.qpos
    source, target = flip_faces(skill)
    yaw = top_down_grasp_yaw(cube, target)
    offset = math.radians(settings["yaw_offset_deg"])
    reference = cube.xmat.reshape(3, 3).T @ down_rotation(yaw + DOWN + offset)
    waypoints = grasp_waypoints(
        ik, cube.xpos.copy(), yaw, table_height(sim), sim.data.ctrl.copy(),
        pitch_offsets=(0.,), yaw_offsets=(offset,), edge_offsets=(0.,), openings=(OPEN,),
        grasp_height=settings.get("grasp_height_m", 0.009),
    )
    for above, pick, position in waypoints:
        side_approach = None
        if settings.get("opposite"):
            ik.data.qpos[ik.qpos] = above
            mujoco.mj_kinematics(ik.model, ik.data)
            side = ik.data.site("gripperframe").xpos + np.asarray(settings["side_approach_offset_m"])
            side_approach = ik.pick(side, DOWN, yaw + DOWN + offset, OPEN, above)
            if side_approach is None or abs(side_approach[4] - above[4]) >= math.pi:
                continue
        result = flip_with_grasp(
            sim, ik, cube, above, pick, position, source, target,
            clearance=settings["clearance"], pickup_hold_ticks=5, side_approach=side_approach,
        )
        if result is None:
            return None
        steps, motion = result
        error = angle_deg((np.trace(reference.T @ motion["pickup_rotation_in_cube"]) - 1) / 2)
        if error > ROTATION_LIMIT_DEG:
            return None
        actions = np.stack([action for _, action, _ in steps])
        states = np.stack([state for _, _, state in steps])
        return actions, states, {**meta, **motion, "pickup_error_deg": error}
    return None


def replay(sim, skill, episode, max_start_x, verification, *, render=False, held_rotations=None):
    actions, states, meta = episode
    cube, initial = start_episode(sim, skill, meta["layout_seed"], max_start_x)
    if any(initial[key] != meta[key] for key in ("keyframe", "cube", "face_from", "face_to")):
        raise ValueError("Replay layout differs from the planned layout")
    if not np.allclose(cube.xpos, meta["initial_pose"]["center_m"], rtol=0, atol=1e-8):
        raise ValueError("Replay cube center differs from the planned center")
    if not np.allclose(cube.xquat, meta["initial_pose"]["quaternion_wxyz"], rtol=0, atol=1e-8):
        raise ValueError("Replay cube orientation differs from the planned orientation")
    if actions.shape != states.shape or actions.shape != (len(states), len(JOINTS)) or not np.isfinite(actions).all():
        raise ValueError("Invalid replay controls")

    close, lift, start, end, release = (meta[key] for key in (
        "close_step", "lift_step", "tilt_start_step", "tilt_end_step", "release_step",
    ))
    expected_gripper = np.full(len(actions), OPEN)
    expected_gripper[close:release] = CLOSED
    if not 0 < close < lift < start <= end < release < len(actions) or not np.array_equal(actions[:, -1], expected_gripper):
        raise ValueError("Expected an open descent, a single closure and a release after the tilt")

    turn = GraspTurn(sim, cube, meta["face_from"], meta["face_to"])
    reference = meta.get("held_reference_in_cube")
    max_held_error = 0.0
    for tick, (action, state) in enumerate(zip(actions, states, strict=True)):
        if tick == close:
            if not (on_table(sim, cube) and upright(cube, turn.source) and cube_between_open_jaws(turn.site, cube)):
                raise ValueError("Jaws did not descend around the cube before closure")
            if reference is None:
                np.testing.assert_allclose(wrist_in_cube(cube, turn.site), meta["pickup_rotation_in_cube"], rtol=0, atol=1e-7)
        if tick == release and not (on_table(sim, cube) and top_face(cube) == turn.target):
            raise ValueError("Cube was not set down on the target face before release")
        frames, qpos, _ = sim.step(action)
        if reference is None and held_rotations is None:
            np.testing.assert_allclose(qpos, state, rtol=0, atol=1e-7)
        turn.update()
        if tick == lift and reference is None:
            np.testing.assert_allclose(wrist_in_cube(cube, turn.site), meta["lifted_rotation_in_cube"], rtol=0, atol=1e-7)
        airborne = lift <= tick < release and not on_table(sim, cube)
        if lift <= tick <= end and not airborne:
            raise ValueError(f"Cube was supported during the turn at step {tick}")
        if airborne and (tick <= end or reference is not None or held_rotations is not None):
            closing_axis = turn.site.xmat.reshape(3, 3)[:, 2]
            if not opposing_jaw_contact(sim, cube, closing_axis):
                raise ValueError(f"Lost the airborne grasp at step {tick}")
            relative = wrist_in_cube(cube, turn.site)
            if held_rotations is not None:
                held_rotations.append(relative)
            if reference is not None:
                error = angle_deg((np.trace(np.asarray(reference).T @ relative) - 1) / 2)
                if error > ROTATION_LIMIT_DEG:
                    raise ValueError(f"Held orientation changed by {error:.4f} degrees at step {tick}")
                max_held_error = max(max_held_error, error)
        if tick == start - 1:
            wrist_axis = turn.site.xmat.reshape(3, 3)[:, 0].copy()
        if tick == end:
            wrist_turn = angle_deg(wrist_axis @ turn.site.xmat.reshape(3, 3)[:, 0])
            if abs(wrist_turn - 90) > 3 or not upright(cube, turn.target):
                raise ValueError(f"Incomplete quarter turn at step {tick}")
        if render:
            yield frames, action, qpos
    verification.update(turn.result())
    if reference is not None:
        verification["max_held_error_deg"] = max_held_error
    if not verification["goal_reached"] or not verification["flipped_in_grasp"]:
        raise ValueError("Replay did not end with a verified grasp flip")


def diverse_grasps(candidates):
    """Spread starts over XY while keeping both measured pickup rotations within one degree."""
    positions = np.array([meta["initial_pose"]["center_m"][:2] for _, _, meta in candidates])
    yaws = np.radians([meta["jitter_yaw_deg"] for _, _, meta in candidates])
    spread = ((positions[:, None] - positions[None, :]) ** 2).sum(axis=2)
    spread += (0.03 * (yaws[:, None] - yaws[None, :])) ** 2
    compatible = np.ones(spread.shape, dtype=bool)
    for field in ("pickup_rotation_in_cube", "lifted_rotation_in_cube"):
        rotations = np.array([meta[field] for _, _, meta in candidates]).reshape(-1, 9)
        compatible &= (rotations @ rotations.T - 1) / 2 >= math.cos(math.radians(ROTATION_LIMIT_DEG))
    available = np.ones(len(candidates), dtype=bool)
    spread_from_selected = np.full(len(candidates), np.inf)
    index = int(np.argmax(compatible.sum(axis=1)))
    while available.any():
        yield candidates[index]
        available &= compatible[index]
        available[index] = False
        spread_from_selected = np.minimum(spread_from_selected, spread[index])
        index = int(np.argmax(np.where(available, spread_from_selected, -np.inf)))


def describe_selection(episodes):
    starts = np.array([meta["initial_pose"]["center_m"] for meta in episodes])
    yaw = np.array([meta["jitter_yaw_deg"] for meta in episodes])
    errors = {}
    for name in ("pickup_rotation_in_cube", "lifted_rotation_in_cube"):
        rotations = [np.asarray(meta[name]) for meta in episodes]
        errors[name] = max(angle_deg((np.trace(a.T @ b) - 1) / 2) for a, b in combinations(rotations, 2))
    return {
        "relative_rotation_span_deg": errors,
        "xy_min_m": starts[:, :2].min(axis=0).tolist(), "xy_max_m": starts[:, :2].max(axis=0).tolist(),
        "yaw_jitter_range_deg": [float(yaw.min()), float(yaw.max())],
        "near_episodes": int((starts[:, 0] < NEAR_LIMIT_X_M).sum()),
        "far_episodes": int((starts[:, 0] >= NEAR_LIMIT_X_M).sum()),
        "keyframe_cube_counts": dict(Counter(f"{m['keyframe']}/{m['cube']}" for m in episodes)),
        "max_final_tilt_deg": max(m["replay"]["tilt_deg"] for m in episodes),
    }


def plan_dataset(args):
    out = args.out / "plan"
    if out.exists():
        raise FileExistsError(out)
    settings = {
        "skill": args.skill, "collection_seed": args.collection_seed, "evaluation_seed": args.evaluation_seed,
        "yaw_offset_deg": args.yaw_offset_deg, "clearance": args.clearance,
        "max_start_x_m": NEAR_LIMIT_X_M if args.near_only else None,
    }
    rng = np.random.default_rng([args.collection_seed, SKILLS.index(args.skill)])
    sim = Sim(render=False)
    ik = FlipIK(sim.model, mujoco.MjData(sim.model))
    candidates = []
    for attempt in range(1, args.attempts + 1):
        seed = int(rng.integers(2**63))
        if seed == args.evaluation_seed:
            continue
        result = sample_grasp(sim, ik, args.skill, seed, settings)
        if result is not None:
            result[2]["layout_attempt"] = attempt
            candidates.append(result)
    print(f"{args.skill}: {len(candidates)} valid expert trajectories from {args.attempts} starts", flush=True)
    if len(candidates) < EPISODES:
        raise RuntimeError(f"{args.skill}: need at least {EPISODES} candidates")

    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".plan-", dir=args.out) as temp:
        staged = Path(temp) / "plan"
        staged.mkdir()
        selected = []
        for episode in diverse_grasps(candidates):
            verification = {}
            try:
                for _ in replay(sim, args.skill, episode, settings["max_start_x_m"], verification):
                    pass
            except ValueError as error:
                print(f"Reject layout {episode[2]['layout_seed']} on replay: {error}", flush=True)
                continue
            actions, states, meta = episode
            row = {**meta, **settings, "replay": verification}
            folder = staged / f"episode_{len(selected):03d}"
            folder.mkdir()
            np.savez(folder / "steps.npz", action=actions, qpos=states)
            (folder / "meta.json").write_text(json.dumps(row, indent=2) + "\n")
            selected.append(row)
            if len(selected) == EPISODES:
                break
        if len(selected) != EPISODES:
            raise RuntimeError(f"{args.skill}: only {len(selected)} orientation-compatible grasps")
        summary = {**settings, "episodes": EPISODES, "replayed": EPISODES, "attempts": args.attempts,
                   "xy_jitter_m": XY_JITTER, "yaw_jitter_deg": math.degrees(YAW_JITTER), **describe_selection(selected)}
        (staged / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(out)
    print(json.dumps(summary, indent=2), flush=True)


def render_dataset(out, *, replay_episode=replay):
    plan = out / "plan"
    audit = json.loads((plan / "audit.json").read_text())
    skill = audit["skill"]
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
                episode = data["action"], data["qpos"], meta
            frames = replay_episode(sim, skill, episode, audit["max_start_x_m"], {}, render=True)
            save_episode(raw, index, frames, meta)
            print(f"{skill}: rendered {index + 1}/{EPISODES}", flush=True)
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("--skill", required=True, choices=GRASP_SKILLS)
    plan.add_argument("--collection-seed", type=int, required=True)
    plan.add_argument("--evaluation-seed", type=int, required=True)
    plan.add_argument("--yaw-offset-deg", type=float, required=True)
    plan.add_argument("--attempts", type=int, default=128)
    plan.add_argument("--clearance", action="store_true")
    plan.add_argument("--near-only", action="store_true")
    render = sub.add_parser("render")
    render.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "render":
        render_dataset(args.out)
        return
    if args.collection_seed == args.evaluation_seed:
        parser.error("The collection and evaluation seeds must differ")
    if args.near_only and args.skill != "data/flip/0_to_2":
        parser.error("The near-only dataset is reserved for 0 to 2")
    plan_dataset(args)


if __name__ == "__main__":
    main()
