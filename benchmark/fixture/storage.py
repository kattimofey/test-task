import json
from pathlib import Path
from typing import Any

Task = dict[str, Any]


def save(path: Path, tasks: list[Task]) -> None:
    """Save tasks to a JSON file."""
    path.write_text(json.dumps(tasks), encoding="utf-8")


def load(path: Path) -> list[Task]:
    """Load tasks from a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))
