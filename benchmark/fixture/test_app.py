from pathlib import Path

from app import complete, load, save, select


def test_existing_filters() -> None:
    """Check listing all tasks and completed tasks."""
    tasks = [{"title": "a", "done": True}, {"title": "b", "done": False}]
    assert select(tasks) == tasks
    assert select(tasks, True) == tasks[:1]


def test_existing_storage(tmp_path: Path) -> None:
    """Check task persistence and completion."""
    tasks = [{"title": "α", "done": False, "priority": "low", "tags": ["β"]}]
    path = tmp_path / "tasks.json"
    save(path, tasks)
    assert load(path) == tasks
    complete(tasks, "α")
    assert tasks[0]["done"] is True
