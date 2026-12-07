"""Collect single-cube grasp flips in separate experiment folders."""

import json
from pathlib import Path

import mujoco
import numpy as np

from act_pipeline import FLIP_PAIRS, SKILLS
from act_pipeline.layout import flip_faces, sample_layout
from expert_flip_grasp import collect_grasp_flip
from expert_place import attempt_limit, dataset_parser, save_episode, upright
from expert_render import deferred_rendering
from sim import CUBES, Sim

GRASP_SKILLS = tuple(f"data/flip/{source}_to_{target}" for source, target in FLIP_PAIRS if (source, target) != (0, 3))
COLLECTION_SEED = 5103274
FIXED_APPROACH_SKILL = "data/flip/0_to_2"
FIXED_APPROACH_SEED = 5103297


def collect_episode(sim, ik_data, skill, layout_seed, *, fixed_approach=False):
    source, target = flip_faces(skill)
    keyframe, number = sample_layout(sim, skill, np.random.default_rng(layout_seed), single_cube=True)
    cube = sim.data.body(CUBES[number])
    if not upright(cube, source):
        return None
    meta = {
        "keyframe": keyframe,
        "cube": number,
        "face_from": source,
        "face_to": target,
        "cubes_on_table": 1,
        "layout_seed": layout_seed,
        "initial_pose": {"center_m": cube.xpos.tolist(), "quaternion_wxyz": cube.xquat.tolist()},
    }
    if fixed_approach:
        meta["fixed_approach"] = True
    result = collect_grasp_flip(sim, ik_data, cube, source, target, fixed_approach=fixed_approach)
    if result is None:
        return None
    steps, motion = result
    return steps, {**meta, **motion}


def collect_dataset(sim, skill, out, episodes, limit, seed, *, fixed_approach=False):
    ik_data = mujoco.MjData(sim.model)
    rng = np.random.default_rng([seed, SKILLS.index(skill)])
    out.mkdir(parents=True, exist_ok=True)
    existing = sorted(out.glob("episode_*"))
    if len(existing) > episodes:
        raise ValueError(f"{out} already has {len(existing)} episodes")
    previous_attempt = 0
    for index, episode in enumerate(existing):
        meta = json.loads((episode / "meta.json").read_text())
        attempt = meta["layout_attempt"]
        if (
            episode.name != f"episode_{index:03d}" or meta["collection_seed"] != seed
            or (meta["face_from"], meta["face_to"]) != flip_faces(skill)
            or meta.get("fixed_approach", False) != fixed_approach
            or not previous_attempt < attempt <= limit
        ):
            raise ValueError(f"Cannot resume from {episode}")
        for _ in range(previous_attempt, attempt):
            layout_seed = int(rng.integers(2**63))
        if layout_seed != meta["layout_seed"]:
            raise ValueError(f"Unexpected layout seed in {episode}")
        previous_attempt = attempt

    saved = len(existing)
    if saved == episodes:
        return saved
    with deferred_rendering(sim) as render_steps:
        for attempt in range(previous_attempt + 1, limit + 1):
            layout_seed = int(rng.integers(2**63))
            result = collect_episode(sim, ik_data, skill, layout_seed, fixed_approach=fixed_approach)
            if result is None:
                continue
            steps, meta = result
            save_episode(out, saved, render_steps(steps), {**meta, "collection_seed": seed, "layout_attempt": attempt})
            saved += 1
            print(f"{skill}: {saved}/{episodes} (attempt {attempt})", flush=True)
            if saved == episodes:
                break
    return saved


def main():
    parser = dataset_parser(__doc__, "outputs/adjacent-face-grasp-flips/raw")
    parser.set_defaults(episodes=40, out=None)
    parser.add_argument("--skill", required=True, choices=GRASP_SKILLS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fixed-approach", action="store_true", help="Use one top-down pickup pose for the 0 to 2 flip")
    args = parser.parse_args()
    limit = attempt_limit(parser, args)
    if args.fixed_approach and args.skill != FIXED_APPROACH_SKILL:
        parser.error(f"--fixed-approach requires --skill {FIXED_APPROACH_SKILL}")
    base_seed = FIXED_APPROACH_SEED if args.fixed_approach else COLLECTION_SEED
    seed = args.seed if args.seed is not None else base_seed
    experiment = "flip-0-to-2-fixed-approach" if args.fixed_approach else "adjacent-face-grasp-flips"
    out = (args.out or Path("outputs") / experiment / "raw") / args.skill
    legacy_data = Path(__file__).resolve().parents[1] / "data/flip"
    if out.resolve().is_relative_to(legacy_data.resolve()):
        parser.error("Choose an experiment output outside data/flip")
    sim = Sim()
    try:
        saved = collect_dataset(sim, args.skill, out, args.episodes, limit, seed, fixed_approach=args.fixed_approach)
    finally:
        sim.close()
    return 0 if saved == args.episodes else 1


if __name__ == "__main__":
    raise SystemExit(main())
