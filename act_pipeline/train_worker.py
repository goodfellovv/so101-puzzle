"""Run LeRobot training and store its unrounded loss at each logging step."""

import csv
import logging
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from lerobot.scripts.lerobot_train import main as lerobot_train
from lerobot.utils.logging_utils import MetricsTracker


class LossRecorder(logging.Filter):
    def __init__(self, stream):
        super().__init__()
        self.stream = stream
        self.writer = csv.writer(stream, lineterminator="\n")

    def filter(self, record):
        tracker = record.msg
        if isinstance(tracker, MetricsTracker) and "loss" in tracker.metrics:
            self.writer.writerow((tracker.steps, tracker.loss.avg))
            self.stream.flush()
        return True


def reset_loss_log(path, resume_step):
    previous = []
    if resume_step:
        with path.open(newline="") as stream:
            previous = [row for row in csv.DictReader(stream) if int(row["step"]) <= resume_step]
        if not previous or int(previous[-1]["step"]) != resume_step:
            raise ValueError(f"Missing loss through step {resume_step}: {path}")
    with NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as temporary:
        writer = csv.DictWriter(temporary, ("step", "train_loss"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(previous)
    Path(temporary.name).replace(path)


def main():
    path = Path(sys.argv.pop(1))
    resume_step = int(sys.argv.pop(1))
    reset_loss_log(path, resume_step)
    with path.open("a", newline="") as stream:
        recorder = LossRecorder(stream)
        logger = logging.getLogger()
        # LeRobot replaces the root handlers during startup, while its filters stay registered.
        logger.addFilter(recorder)
        try:
            lerobot_train()
        finally:
            logger.removeFilter(recorder)


if __name__ == "__main__":
    main()
