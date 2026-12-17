"""List or complete tasks in a JSON file."""

import argparse
import json
from pathlib import Path

from app import complete, load, save, select


def main() -> None:
    """Run the requested task command."""
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("list")
    listing.add_argument("--status", choices=["open", "done"])
    listing.add_argument("--priority", choices=["low", "normal", "high"])

    finish = commands.add_parser("complete")
    finish.add_argument("title")

    args = parser.parse_args()
    tasks = load(args.file)

    if args.command == "complete":
        complete(tasks, args.title)
        save(args.file, tasks)
        return

    done = {"open": False, "done": True, None: None}[args.status]
    rows = select(tasks, done)
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
