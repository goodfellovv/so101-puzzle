"""Fine-tune separate ACT checkpoints with the repository's shared LeRobot config."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from act_pipeline import CONFIG_PATH, DATASET_REVISION, SKILLS, dataset_id


def export_checkpoint(checkpoint, dataset, output):
    if output.exists():
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        exported = Path(temp) / "checkpoint"
        shutil.copytree(checkpoint, exported)
        shutil.copy2(dataset / "meta" / "stats.json", exported / "stats.json")
        shutil.copy2(dataset / "source.json", exported / "source.json")
        config_path = exported / "config.json"
        config = json.loads(config_path.read_text())
        # Loading complete weights needs no download of the original ResNet initialization.
        config["pretrained_backbone_weights"] = None
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        exported.rename(output)


def train_skill(skill, dataset, run, output, config, initial_checkpoint):
    if output.exists():
        return
    last = run / "checkpoints" / "last"
    train_state = last / "training_state" / "training_step.json"
    checkpoint = last / "pretrained_model"
    step = json.loads(train_state.read_text())["step"] if train_state.is_file() else 0
    if step != config["steps"]:
        command = [
            "lerobot-train",
            f"--config_path={checkpoint / 'train_config.json' if step else CONFIG_PATH}",
            f"--dataset.repo_id={dataset_id(skill)}",
            f"--dataset.root={dataset}",
            f"--output_dir={run}",
            f"--job_name={skill}",
        ]
        if step:
            command.append("--resume=true")
        else:
            command.append(f"--policy.path={initial_checkpoint}")
        run.parent.mkdir(parents=True, exist_ok=True)
        log_path = run.with_suffix(".log")
        print(f"{skill}: training from step {step}, log {log_path}", flush=True)
        env = os.environ | {"ACCELERATE_MIXED_PRECISION": "bf16", "PYTHONUNBUFFERED": "1"}
        with log_path.open("a") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if json.loads(train_state.read_text())["step"] != config["steps"]:
        raise RuntimeError(f"Incomplete checkpoint for {skill}")
    export_checkpoint(checkpoint, dataset, output)
    print(f"{skill}: saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--initial-models", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--skill", action="append", choices=SKILLS, help="Repeat to select specific folders")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("training requires a CUDA GPU with bfloat16 support")

    config = json.loads(CONFIG_PATH.read_text())
    skills = args.skill or SKILLS
    datasets = args.datasets.resolve()
    initial_models = args.initial_models.resolve()
    runs = args.runs.resolve()
    models = args.models.resolve()
    sizes = set()
    for skill in skills:
        provenance = json.loads((datasets / skill / "source.json").read_text())
        if provenance["dataset_folder"] != skill or provenance["revision"] != DATASET_REVISION:
            raise ValueError(f"Unexpected source dataset for {skill}")
        initial = initial_models / skill
        initial_source = json.loads((initial / "source.json").read_text())
        if initial_source["dataset_folder"] != skill or not (initial / "model.safetensors").is_file():
            raise ValueError(f"Unexpected initial checkpoint for {skill}")
        sizes.add(tuple(provenance["image_size"]))
    if len(sizes) != 1:
        raise ValueError("All skills must use the same camera resolution")
    for skill in skills:
        train_skill(skill, datasets / skill, runs / skill, models / skill, config, initial_models / skill)


if __name__ == "__main__":
    main()
