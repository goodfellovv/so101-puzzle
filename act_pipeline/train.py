"""Train separate ACT policies from scratch with the shared LeRobot config."""

import argparse
import csv
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from act_pipeline import CONFIG_PATH, DATASET_REVISION, SKILLS, dataset_id


def export_checkpoint(checkpoint, dataset, output, loss_path, log_path):
    if output.exists():
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        exported = Path(temp) / "checkpoint"
        shutil.copytree(checkpoint, exported)
        shutil.copy2(dataset / "meta" / "stats.json", exported / "stats.json")
        shutil.copy2(dataset / "source.json", exported / "source.json")
        shutil.copy2(loss_path, exported / "train_loss.csv")
        with log_path.open("rb") as source, gzip.open(exported / "train.log.gz", "wb") as target:
            shutil.copyfileobj(source, target)
        config_path = exported / "config.json"
        config = json.loads(config_path.read_text())
        # Loading complete weights needs no download of the original ResNet initialization.
        config["pretrained_backbone_weights"] = None
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        exported.rename(output)


def check_loss(path, config):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected_steps = range(config["log_freq"], config["steps"] + 1, config["log_freq"])
    if [int(row["step"]) for row in rows] != list(expected_steps):
        raise ValueError(f"Incomplete training loss log: {path}")
    if not all(math.isfinite(float(row["train_loss"])) for row in rows):
        raise ValueError(f"Nonfinite training loss: {path}")


def check_run_config(path, config, dataset, run):
    saved = json.loads(path.read_text())
    policy_path = saved["policy"]["pretrained_path"]
    checkpoints = run / "checkpoints"
    if (
        saved["steps"] != config["steps"]
        or saved["dataset"]["root"] != str(dataset)
        or saved["policy"]["pretrained_backbone_weights"] != config["policy"]["pretrained_backbone_weights"]
        or (policy_path and not Path(policy_path).is_relative_to(checkpoints))
    ):
        raise ValueError(f"Unexpected checkpoint configuration: {path}")


def train_skill(skill, dataset, run, output, config):
    if output.exists():
        check_run_config(output / "train_config.json", config, dataset, run)
        check_loss(output / "train_loss.csv", config)
        return
    last = run / "checkpoints" / "last"
    train_state = last / "training_state" / "training_step.json"
    checkpoint = last / "pretrained_model"
    step = json.loads(train_state.read_text())["step"] if train_state.is_file() else 0
    log_path = run.with_suffix(".log")
    loss_path = run.with_suffix(".loss.csv")
    if step:
        check_run_config(checkpoint / "train_config.json", config, dataset, run)
    if step != config["steps"]:
        command = [
            sys.executable, "-m", "act_pipeline.train_worker", str(loss_path), str(step),
            f"--config_path={checkpoint / 'train_config.json' if step else CONFIG_PATH}",
            f"--dataset.repo_id={dataset_id(skill)}",
            f"--dataset.root={dataset}",
            f"--output_dir={run}",
            f"--job_name={skill}",
        ]
        if step:
            command.append("--resume=true")
        run.parent.mkdir(parents=True, exist_ok=True)
        print(f"{skill}: training from step {step}, log {log_path}", flush=True)
        env = os.environ | {"ACCELERATE_MIXED_PRECISION": "bf16", "PYTHONUNBUFFERED": "1"}
        with log_path.open("a") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if json.loads(train_state.read_text())["step"] != config["steps"]:
        raise RuntimeError(f"Incomplete checkpoint for {skill}")
    check_loss(loss_path, config)
    export_checkpoint(checkpoint, dataset, output, loss_path, log_path)
    print(f"{skill}: saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--skill", action="append", choices=SKILLS, help="Repeat to select specific folders")
    parser.add_argument("--dataset-revision", default=DATASET_REVISION, help="Expected raw dataset revision")
    parser.add_argument("--episodes", type=int, default=60, help="Expected episodes per selected skill")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("training requires a CUDA GPU with bfloat16 support")

    config = json.loads(CONFIG_PATH.read_text())
    skills = args.skill or SKILLS
    datasets = args.datasets.resolve()
    runs = args.runs.resolve()
    models = args.models.resolve()
    for skill in skills:
        provenance = json.loads((datasets / skill / "source.json").read_text())
        if (
            provenance["dataset_folder"] != skill
            or provenance["revision"] != args.dataset_revision
            or provenance["episodes"] != args.episodes
            or provenance["image_size"] != [640, 480]
        ):
            raise ValueError(f"Unexpected source dataset for {skill}")
    for skill in skills:
        train_skill(skill, datasets / skill, runs / skill, models / skill, config)


if __name__ == "__main__":
    main()
