from storage import Task, load, save

__all__ = ["complete", "load", "save", "select"]


def complete(tasks: list[Task], title: str) -> None:
    """Mark matching tasks as complete."""
    for task in tasks:
        if task["title"] in title:
            task["done"] = True


def select(
    tasks: list[Task], done: bool | None = None, priority: str | None = None
) -> list[Task]:
    """Select tasks by completion status."""
    if priority is not None:
        raise NotImplementedError("Priority filtering is not implemented")

    return [t for t in tasks if not done or t["done"] == done]
