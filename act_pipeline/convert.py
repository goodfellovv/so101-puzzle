"""Convert each raw skill folder into its own LeRobotDataset v3."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image

from act_pipeline import ACTION_KEY, CAMERA_KEYS, DATASET_REPO, DATASET_REVISION, SKILLS, STATE_KEY, dataset_id
from sim import FRAME_DURATION, HEIGHT, JOINTS, WIDTH


def read_steps(episode):
    with np.load(episode / "steps.npz", allow_pickle=False) as arrays:
        actions = arrays["action"].astype(np.float32)
        states = arrays["qpos"].astype(np.float32)
    if (
        actions.ndim != 2 or actions.shape != states.shape
        or actions.shape[1] != len(JOINTS) or len(actions) < 3
        or not np.isfinite(actions).all() or not np.isfinite(states).all()
    ):
        raise ValueError(f"Expected matching finite (T, {len(JOINTS)}) arrays in {episode}")
    steps = sorted(episode.glob("step_*"))
    if [step.name for step in steps] != [f"step_{i:06d}" for i in range(len(actions))]:
        raise ValueError(f"Unexpected frame sequence in {episode}")
    # The recorded cameras and qpos are the result of action[i]. Predict action[i + 1].
    return steps[:-1], states[:-1], actions[1:]


def image_path(source, resized, size):
    with Image.open(source) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (WIDTH, HEIGHT):
            raise ValueError(f"Expected a {WIDTH}×{HEIGHT} RGB PNG at {source}")
        if size == image.size:
            return str(source)
        image.resize(size, Image.Resampling.BILINEAR).save(resized, compress_level=1)
    return str(resized)


def convert_folder(source_root, output_root, skill, size, *, revision=DATASET_REVISION, dataset_prefix=None):
    source = source_root / skill
    output = output_root / skill
    provenance = {
        "repo_id": DATASET_REPO,
        "revision": revision,
        "dataset_folder": skill,
        "image_size": list(size),
        "action_offset": 1,
    }
    if dataset_prefix and dataset_prefix.strip("/"):
        provenance["dataset_path"] = f"{dataset_prefix.strip('/')}/{skill}"
    if output.exists():
        saved = json.loads((output / "source.json").read_text())
        if any(saved.get(key) != value for key, value in provenance.items()):
            raise ValueError(f"This output was produced with a different source or image size: {output}")
        print(f"{skill}: already converted", flush=True)
        return

    episodes = sorted(source.glob("episode_*"))
    if not episodes:
        raise FileNotFoundError(f"No episodes in {source}")

    width, height = size
    fps = round(1 / FRAME_DURATION)
    features = {
        STATE_KEY: {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)},
        ACTION_KEY: {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)},
        **{
            key: {"dtype": "image", "shape": (height, width, 3), "names": ["height", "width", "channels"]}
            for key in CAMERA_KEYS.values()
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        scratch = Path(temp)
        dataset = LeRobotDataset.create(
            repo_id=dataset_id(skill), fps=fps, features=features, root=scratch / "dataset",
            robot_type="so101", use_videos=False, video_backend="pyav",
        )
        lengths = []
        try:
            for episode in episodes:
                steps, states, actions = read_steps(episode)
                length = len(steps)
                lengths.append(length)
                buffer = dataset.create_episode_buffer()
                buffer.update({
                    "size": length,
                    "task": [skill] * length,
                    "frame_index": list(range(length)),
                    "timestamp": np.arange(length) / fps,
                    STATE_KEY: states,
                    ACTION_KEY: actions,
                })
                for camera, key in CAMERA_KEYS.items():
                    buffer[key] = [
                        image_path(step / f"{camera}.png", scratch / f"{i:06d}-{camera}.png", size)
                        for i, step in enumerate(steps)
                    ]
                # save_episode embeds existing PNGs and computes LeRobot stats over this dataset.
                dataset.save_episode(episode_data=buffer)
        finally:
            dataset.finalize()
        provenance.update(episodes=len(episodes), frames=sum(lengths), max_episode_steps=max(lengths))
        (dataset.root / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")
        dataset.root.rename(output)
    print(f"{skill}: {len(episodes)} episodes, {sum(lengths)} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path, help="Root of the raw HF dataset checkout")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--skill", action="append", choices=SKILLS, help="Repeat to select specific folders")
    parser.add_argument("--dataset-revision", default=DATASET_REVISION, help="Hub revision for the raw checkout")
    parser.add_argument("--dataset-prefix", help="Hub folder containing the selected raw skill folders")
    parser.add_argument("--image-size", nargs=2, type=int, default=(WIDTH, HEIGHT), metavar=("WIDTH", "HEIGHT"))
    args = parser.parse_args()
    width, height = args.image_size
    if width <= 0 or height <= 0 or width > WIDTH or height > HEIGHT or width * HEIGHT != height * WIDTH:
        parser.error("--image-size must preserve the camera aspect ratio and fit inside 640×480")
    for skill in args.skill or SKILLS:
        convert_folder(
            args.raw.resolve(), args.output.resolve(), skill, (width, height),
            revision=args.dataset_revision, dataset_prefix=args.dataset_prefix,
        )


if __name__ == "__main__":
    main()
