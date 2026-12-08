"""Collect 40 dispersed flips with one measured orientation throughout the airborne grasp."""

import argparse
import json
import math
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from act_pipeline import SKILLS
from act_pipeline.collect_relative_grasp import EPISODES, describe_selection, render_dataset, replay, sample_grasp
from expert_flip_grasp import FlipIK
from expert_place import XY_JITTER, YAW_JITTER
from sim import Sim

FLIPS = tuple(skill for skill in SKILLS if skill.startswith("data/flip/") and not skill.endswith(("0_to_2", "0_to_3")))


def mean_rotation(rotations):
    left, _, right = np.linalg.svd(np.mean(rotations, axis=0))
    return left @ right


def common_held_orientation(candidates):
    traces = [np.asarray(trace).reshape(-1, 9) for _, trace in candidates]
    rotations = np.concatenate(traces)
    starts = np.cumsum([0, *(len(trace) for trace in traces[:-1])])
    means = [mean_rotation(trace.reshape(-1, 3, 3)) for trace in traces]
    references = np.asarray([mean_rotation(rotations.reshape(-1, 3, 3)), *means])
    sites = {}
    for index, ((_, _, meta), _) in enumerate(candidates):
        sites.setdefault((meta["keyframe"], meta["cube"]), []).append(index)
    minima = np.minimum.reduceat(rotations @ references.reshape(-1, 9).T, starts, axis=0)
    # Leave numerical headroom for replaying the same commands on the rendering host.
    valid = minima >= 1 + 2 * math.cos(math.radians(0.995))
    counts = valid.sum(axis=0)
    coverage = np.sum([valid[indices].any(axis=0) for indices in sites.values()], axis=0)
    ranking = np.where(counts >= EPISODES, coverage * (len(candidates) + 1) + counts, counts)
    best = int(np.argmax(ranking))
    reference = references[best]
    qualified = [episode for (episode, _), eligible in zip(candidates, valid[:, best], strict=True) if eligible]
    return reference, qualified


def spaced(episodes):
    positions = np.array([m["initial_pose"]["center_m"][:2] for _, _, m in episodes])
    yaws = np.radians([m["jitter_yaw_deg"] for _, _, m in episodes])
    coordinates = np.column_stack((positions, 0.035 * yaws))
    nearest = np.full(len(episodes), np.inf)
    for _ in episodes:
        i = int(np.argmax(nearest))
        yield episodes[i]
        nearest = np.minimum(nearest, ((coordinates - coordinates[i]) ** 2).sum(axis=1))
        nearest[i] = -np.inf


def plan(args):
    out = args.out / "plan"
    if out.exists():
        raise FileExistsError(out)
    settings = {
        "skill": args.skill, "collection_seed": args.collection_seed, "evaluation_seed": args.evaluation_seed,
        "max_start_x_m": None, "yaw_offset_deg": args.yaw_offset_deg, "opposite": args.opposite,
        "side_approach_offset_m": [-0.025, 0.025, 0.006] if args.opposite else None,
        "grasp_height_m": args.grasp_height_m, "clearance": True,
    }
    rng = np.random.default_rng([args.collection_seed, SKILLS.index(args.skill)])
    sim = Sim(render=False)
    ik = FlipIK(sim.model, mujoco.MjData(sim.model))
    candidates = []
    for attempt in range(1, args.attempts + 1):
        seed = int(rng.integers(2**63))
        if seed == args.evaluation_seed:
            continue
        episode = sample_grasp(sim, ik, args.skill, seed, settings)
        if episode is None:
            continue
        trace = []
        try:
            for _ in replay(sim, args.skill, episode, None, {}, held_rotations=trace):
                pass
        except ValueError:
            continue
        episode[2]["layout_attempt"] = attempt
        candidates.append((episode, trace))
    print(f"{args.skill}: {len(candidates)} replayed trajectories from {args.attempts} starts", flush=True)
    if len(candidates) < EPISODES:
        raise RuntimeError(f"{args.skill}: only {len(candidates)} replayed episodes")
    reference, eligible = common_held_orientation(candidates)
    print(f"{args.skill}: {len(eligible)} within one degree of one held rotation", flush=True)
    if len(eligible) < EPISODES:
        raise RuntimeError(f"{args.skill}: only {len(eligible)} grasp orientations match")
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".plan-", dir=args.out) as temp:
        staged = Path(temp) / "plan"
        staged.mkdir()
        selected = []
        for index, (actions, states, meta) in enumerate(islice(spaced(eligible), EPISODES)):
            row = {**meta, **settings, "held_reference_in_cube": reference.tolist()}
            verification = {}
            for _ in replay(sim, args.skill, (actions, states, row), None, verification):
                pass
            row["replay"] = verification
            row["steps"] = len(actions)
            folder = staged / f"episode_{index:03d}"
            folder.mkdir()
            np.savez(folder / "steps.npz", action=actions, qpos=states)
            (folder / "meta.json").write_text(json.dumps(row, indent=2) + "\n")
            selected.append(row)
        summary = {
            **settings, "episodes": EPISODES, "replayed": EPISODES, "attempts": args.attempts,
            "xy_jitter_m": XY_JITTER, "yaw_jitter_deg": math.degrees(YAW_JITTER),
            "held_reference_in_cube": reference.tolist(),
            "max_held_error_deg": max(row["replay"]["max_held_error_deg"] for row in selected),
            "frames_per_camera": sum(row["steps"] for row in selected), **describe_selection(selected),
        }
        (staged / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(out)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("plan")
    collect.add_argument("--out", type=Path, required=True)
    collect.add_argument("--skill", required=True, choices=FLIPS)
    collect.add_argument("--collection-seed", type=int, required=True)
    collect.add_argument("--evaluation-seed", type=int, required=True)
    collect.add_argument("--attempts", type=int, default=180)
    collect.add_argument("--opposite", action="store_true", help="Approach the fixed pickup from the positive-Y side")
    collect.add_argument("--grasp-height-m", type=float, default=0.007)
    collect.add_argument("--yaw-offset-deg", type=float, default=0.)
    render = sub.add_parser("render")
    render.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "render":
        render_dataset(args.out)
    else:
        if args.collection_seed == args.evaluation_seed:
            parser.error("The collection and evaluation seeds must differ")
        plan(args)


if __name__ == "__main__":
    main()
