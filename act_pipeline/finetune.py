"""Continue one ACT checkpoint on its original episodes and saved normalizers."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.numpy import load_file

from act_pipeline import SKILLS
from act_pipeline.convert import convert_folder
from act_pipeline.train import check_loss, export_checkpoint


STEPS = 3000
IMAGE_SIZE = (640, 480)


def verify_normalizers(checkpoint, output):
    states = sorted(checkpoint.glob("policy_*processor_step_*.safetensors"))
    if not any("normalizer_processor" in state.name for state in states):
        raise ValueError(f"No saved normalization tensors in {checkpoint}")
    for state in states:
        original = load_file(state)
        exported = load_file(output / state.name)
        if original.keys() != exported.keys() or any(
            original[key].dtype != exported[key].dtype or not np.array_equal(original[key], exported[key])
            for key in original
        ):
            raise ValueError(f"Processor tensors changed in {state.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--dataset-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-seed", type=int, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("training requires a CUDA GPU with bfloat16 support")

    checkpoint = args.checkpoint.resolve()
    source = json.loads((checkpoint / "source.json").read_text())
    base_config = json.loads((checkpoint / "train_config.json").read_text())
    audit = json.loads(args.dataset_audit.read_text())
    skill = source["dataset_folder"]
    if (
        skill not in SKILLS or skill != audit["skill"]
        or source["episodes"] != 40 or audit["episodes"] != 40 or audit["replayed"] != 40
        or tuple(source["image_size"]) != IMAGE_SIZE
        or args.evaluation_seed in (audit["collection_seed"], audit["evaluation_seed"])
        or base_config["batch_size"] != 16 or base_config["dataset"]["use_imagenet_stats"]
        or base_config["policy"]["type"] != "act" or base_config["policy"]["chunk_size"] != 32
    ):
        parser.error("expected a replayed 40-episode ACT checkpoint and a new evaluation seed")

    output = args.output.resolve()
    output.mkdir(parents=True)
    dataset_root = output / "dataset"
    dataset = dataset_root / skill
    prefix = source["dataset_path"].removesuffix(f"/{skill}")
    # LeRobot 0.4.4 writes episode statistics even for existing PNGs. The
    # original dataset-wide stats are available in the checkpoint.
    with patch("lerobot.datasets.lerobot_dataset.compute_episode_stats", return_value={}):
        convert_folder(
            args.raw.resolve(), dataset_root, skill, IMAGE_SIZE,
            revision=source["revision"], dataset_prefix=prefix,
        )
    if json.loads((dataset / "source.json").read_text()) != source:
        raise ValueError(f"Dataset does not reproduce the original source for {skill}")
    shutil.copyfile(checkpoint / "stats.json", dataset / "meta" / "stats.json")

    run = output / "training"
    loss_path = output / "train_loss.csv"
    log_path = output / "train.log"
    command = [
        sys.executable, "-m", "act_pipeline.train_worker", str(loss_path), "0",
        f"--config_path={checkpoint / 'train_config.json'}", f"--policy.path={checkpoint}",
        f"--dataset.root={dataset}", f"--output_dir={run}", f"--job_name={skill}",
        f"--steps={STEPS}",
    ]
    with log_path.open("x") as log:
        subprocess.run(
            command, check=True, stdout=log, stderr=subprocess.STDOUT,
            env=os.environ | {"ACCELERATE_MIXED_PRECISION": "bf16", "PYTHONUNBUFFERED": "1"},
        )
    last = run / "checkpoints" / "last"
    state = json.loads((last / "training_state" / "training_step.json").read_text())
    if state["step"] != STEPS:
        raise RuntimeError(f"Incomplete training for {skill}")
    check_loss(loss_path, base_config | {"steps": STEPS})
    models = output / "export"
    new_checkpoint = models / skill
    export_checkpoint(last / "pretrained_model", dataset, new_checkpoint, loss_path, log_path)
    verify_normalizers(checkpoint, new_checkpoint)
    config_path = new_checkpoint / "config.json"
    inference_config = json.loads(config_path.read_text())
    inference_config["pretrained_path"] = None
    config_path.write_text(json.dumps(inference_config, indent=2) + "\n")

    eval_audit = output / "evaluation-audit.json"
    eval_audit.write_text(json.dumps(audit | {"evaluation_seed": args.evaluation_seed}, indent=2) + "\n")
    subprocess.run(
        [
            sys.executable, "-m", "act_pipeline.evaluate", "--models", str(models),
            "--output", str(models / f"eval_{args.evaluation_seed}.json"),
            "--skill", skill, "--single-cube", "--seed", str(args.evaluation_seed),
            "--horizon-steps", "145", "--temporal-ensemble-coeff", "0.01", "--dataset-audit", str(eval_audit),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
