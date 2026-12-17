import json
import subprocess
import sys
from pathlib import Path

import pytest
from app import complete, select
from storage import load, save


def test_filters() -> None:
    """Check combined filters and priority defaults."""
    tasks = [
        {"title": "z", "done": False, "priority": "low"},
        {"title": "za", "done": False},
        {"title": "a", "done": False, "priority": "low"},
    ]
    before = [task.copy() for task in tasks]
    assert select(tasks, False, "low") == [before[0], before[2]]
    assert select(tasks, priority="normal") == [before[1]]
    assert tasks == before

    complete(tasks, "za")
    assert select(tasks, False) == [before[0], before[2]]
    assert select(tasks, True, "normal") == [dict(before[1], done=True)]
    assert select(tasks, False, "normal") == []

    with pytest.raises(ValueError):
        select(tasks, priority="bad")


def test_storage(tmp_path: Path) -> None:
    """Check storage defaults and invalid priorities."""
    path = tmp_path / "tasks.json"
    assert load(path) == []

    task = {"title": "Ж", "done": False, "id": 2}
    save(path, [task])
    before = path.read_bytes()
    assert load(path) == [dict(task, priority="normal")]

    with pytest.raises(ValueError):
        save(path, [task, dict(task, priority="")])
    assert path.read_bytes() == before

    path.write_text(json.dumps([dict(task, priority="bad")]))

    with pytest.raises(ValueError):
        load(path)


def test_cli(tmp_path: Path) -> None:
    """Check listing and completion through the CLI."""
    path = tmp_path / "tasks.json"
    tasks = [
        {"title": "a", "done": False, "id": 1},
        {"title": "ab", "done": False, "priority": "high"},
        {"title": "c", "done": True, "priority": "high"},
    ]
    before = json.dumps(tasks)
    path.write_text(before)

    cli = [sys.executable, "cli.py", str(path)]
    filters = ["--status", "open", "--priority", "high"]
    assert json.loads(subprocess.check_output([*cli, "list", *filters], timeout=5)) == [
        tasks[1]
    ]
    assert path.read_text() == before

    subprocess.run([*cli, "complete", "ab"], check=True, timeout=5)
    assert load(path) == [
        dict(tasks[0], priority="normal"),
        dict(tasks[1], done=True),
        tasks[2],
    ]
