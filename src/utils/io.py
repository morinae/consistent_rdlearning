from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=lambda x: float(x))


def load_json(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)
