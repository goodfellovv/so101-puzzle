"""Sample the initial Sim layouts shared by collection and ACT evaluation."""

from expert_flip import park_other_cubes
from expert_place import prepare_target_cube, reset_scatter
from sim import CUBES, KEYFRAMES

NEAR_LIMIT_X_M = 0.240


def flip_faces(skill):
    return tuple(map(int, skill.rsplit("/", 1)[-1].split("_to_")))


def sample_layout(sim, skill, rng, *, single_cube=False, max_start_x=None):
    source_face = flip_faces(skill)[0] if skill.startswith("data/flip/") else None
    for _ in range(100):
        keyframe = KEYFRAMES[int(rng.integers(len(KEYFRAMES)))]
        reset_scatter(sim, keyframe, rng)
        if source_face == 0 and not single_cube:
            return keyframe

        number = int(rng.integers(len(CUBES)))
        cube = sim.data.body(CUBES[number])
        if single_cube:
            park_other_cubes(sim, number)
        if max_start_x is not None and cube.xpos[0] >= max_start_x:
            continue
        if source_face == 0 or prepare_target_cube(
            sim, cube, rng, source_face=source_face, turn=skill == "data/yaw",
        ) is not None:
            return (keyframe, number) if single_cube else keyframe
    raise RuntimeError(f"Could not sample a valid starting layout for {skill}")
