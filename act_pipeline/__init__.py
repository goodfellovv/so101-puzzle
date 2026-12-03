"""LeRobot training and Sim evaluation for the SO-101 puzzle skills."""

from pathlib import Path

DATASET_REPO = "goodfellovv/so101-puzzle-data"
DATASET_REVISION = "702331eed9502ffe8dfe7225d8e0e77eb5e21ad4"
MODEL_REPO = "goodfellovv/so101-puzzle-act"
FLIP_PAIRS = ((0, 2), (0, 3), (0, 4), (0, 5), (2, 1), (3, 1), (4, 1), (5, 1))
SKILLS = (
    *(f"data/flip/{source}_to_{target}" for source, target in FLIP_PAIRS),
    "data/yaw",
    *(f"data/place/cell_{cell}" for cell in range(4)),
)
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "act.json"
CAMERA_KEYS = {name: f"observation.images.{name}" for name in ("top", "wrist")}
STATE_KEY = "observation.state"
ACTION_KEY = "action"


def dataset_id(skill):
    return f"goodfellovv/so101-puzzle-{skill.removeprefix('data/').replace('/', '-')}"
