import yaml
from pathlib import Path


def load(config: str) -> dict:
    path = Path(config)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at: {config}")
    with open(path) as y:
        return yaml.safe_load(y)

def path(config: dict, entry: str) -> Path:
    return Path(config["paths"][entry])