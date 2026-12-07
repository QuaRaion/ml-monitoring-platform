from pathlib import Path

import yaml

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def load_config(model_name: str) -> dict:
    with open(MODELS_DIR / model_name / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
