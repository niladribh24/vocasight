"""Load configs/config.yaml and resolve paths relative to the project root."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent          # the vocasight/ folder
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def load_config(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Turn every entry in `paths` into an absolute Path.
    cfg["paths"] = {k: (ROOT / v).resolve() for k, v in cfg["paths"].items()}
    return cfg
