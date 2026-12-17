import json
import os
import subprocess
import sys
from enum import StrEnum, auto
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO

from config import Config, Payload


class Tool(StrEnum):
    BASH = auto()
    READ_FILE = auto()
    WRITE_FILE = auto()
    LIST_FILES = auto()
    SEARCH_TEXT = auto()
    RUN_TESTS = auto()


TOOLS = {
    Tool.BASH: ("Run a local shell command.", {"command": str}),
    Tool.READ_FILE: ("Read a UTF-8 text file.", {"path": str}),
    Tool.WRITE_FILE: ("Create or overwrite a file.", {"path": str, "content": str}),
    Tool.LIST_FILES: ("List a directory. Use . for the workspace.", {"path": str}),
    Tool.SEARCH_TEXT: ("Find matching lines.", {"path": str, "text": str}),
    Tool.RUN_TESTS: ("Run pytest.", {}),
}
META = {
    "load_tool": ("Get a tool schema.", {"name": str}),
    "load_skill": ("Get full instructions.", {"name": str}),
    "execute": ("Call a loaded tool.", {"name": str, "arguments": dict}),
}
SKILLS = {p.stem: p for p in sorted(Path(__file__).with_name("skills").glob("*.md"))}


def schema(name: str, registry: dict) -> Payload:
    """Create a function schema from the registry."""
    description, fields = registry[name]
    types = {str: "string", dict: "object"}
    props = {key: {"type": types[t]} for key, t in fields.items()}
    params = {
        "type": "object",
        "properties": props,
        "required": list(fields),
        "additionalProperties": False,
    }
    return {"name": name, "description": description, "parameters": params}


def definition(name: str, skill: bool, cfg: Config, *, title: bool = False) -> str:
    """Load a size-limited tool schema or skill description."""
    limit = cfg.max_definition_bytes
    if skill:
        path = SKILLS[name]
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("Invalid skill file")
        with path.open("rb") as stream:
            if title:
                return stream.readline(120).decode(errors="ignore").lstrip("# ").strip()
            data = stream.read(limit + 1)
    else:
        data = json.dumps(schema(name, TOOLS)).encode()

    if len(data) > limit:
        raise ValueError(f"Definition too large: {name}")

    return data.decode()


def setup(cfg: Config) -> tuple[str, list[Payload]]:
    """Build the fixed prompt and public tool schemas."""
    lines = [
        "You are a coding agent. Complete the task, verify changes and report results."
    ]
    lines.append("Load tools before use. Reload definitions as needed. Tools:")
    lines.extend(f"{k}: {desc}" for k, (desc, _) in TOOLS.items())

    lines.append("Skills:")
    for name in SKILLS:
        lines.append(f"{name}: {definition(name, True, cfg, title=True)}")

    schemas = [schema(k, META) for k in META]
    if any(len(json.dumps(s).encode()) > cfg.max_definition_bytes for s in schemas):
        raise ValueError("Definition too large")

    return "\n".join(lines), [{"type": "function", "function": s} for s in schemas]


def child_env() -> dict[str, str]:
    """Exclude the model API key from child processes."""
    return {k: v for k, v in os.environ.items() if k != "LLM_API_KEY"}


def truncate(text: str, limit: int) -> str:
    """Shorten long output while preserving both ends when possible."""
    if len(text) <= limit:
        return text
    marker = "\n[truncated]\n"
    half = limit // 2
    if half <= len(marker):
        return text[:limit]

    return text[: limit - half - len(marker)] + marker + text[-half:]


def read_excerpt(stream: BinaryIO, limit: int) -> str:
    """Read bounded excerpts from both ends of a file."""
    length = stream.seek(0, os.SEEK_END)
    stream.seek(0)
    data = stream.read(limit * 4)
    if length > len(data):
        stream.seek(-limit * 2, os.SEEK_END)
        data = data[: limit * 2] + b"\n[truncated]\n" + stream.read(limit * 2)

    return data.decode(errors="replace")


def run_command(command: str | list[str], cfg: Config) -> str:
    """Run a local command without buffering its entire output in memory."""
    with TemporaryFile() as stdout, TemporaryFile() as stderr:
        try:
            result = subprocess.run(
                command,
                shell=isinstance(command, str),
                env=child_env(),
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                check=False,
                timeout=cfg.timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {cfg.timeout}s. Check side effects."

        output = f"Exit code: {result.returncode}\n" + read_excerpt(
            stdout, cfg.output_chars
        )
        error = read_excerpt(stderr, cfg.output_chars)
        if error:
            output += f"\nSTDERR:\n{error}"

    return truncate(output, cfg.output_chars)


def relative_path(raw: str) -> Path:
    """Check a relative path before file access."""
    path = Path(raw)
    if not raw or path.is_absolute() or ".." in path.parts:
        raise ValueError("Expected a relative workspace path")

    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Symlinks are not allowed")

    if (
        path.exists()
        and not path.is_dir()
        and (not path.is_file() or path.stat().st_nlink != 1)
    ):
        raise ValueError("Expected a regular file without hard links")

    return path


def search_text(path: Path, text: str, limit: int) -> str:
    """Search a file with bounded line and result buffers."""
    output = ""
    with path.open(encoding="utf-8") as stream:
        number = 0
        while line := stream.readline(limit + 1):
            number += 1
            if len(line) > limit:
                raise ValueError(f"Line {number} exceeds the search limit")
            line = line.rstrip("\n")
            if text in line:
                output += f"{number}: {line}\n"
                if len(output) > limit:
                    break

    return truncate(output.rstrip("\n"), limit)


def execute(name: str, args: dict, cfg: Config) -> str:
    """Run a validated tool and return its output."""
    if name == Tool.BASH:
        return run_command(args["command"], cfg)

    if name == Tool.RUN_TESTS:
        return run_command([sys.executable, "-m", "pytest", "-q"], cfg)

    path = relative_path(args["path"])

    if name == Tool.WRITE_FILE:
        path.write_text(args["content"], encoding="utf-8")
        return "Written"

    if name == Tool.READ_FILE:
        with path.open("rb") as stream:
            return truncate(read_excerpt(stream, cfg.output_chars), cfg.output_chars)

    if name == Tool.LIST_FILES:
        return "\n".join(sorted(p.name for p in path.iterdir()))

    if name == Tool.SEARCH_TEXT:
        return search_text(path, args["text"], cfg.output_chars)

    raise ValueError(f"Unknown tool: {name}")


def validate(name: str, args: dict, registry: dict) -> None:
    """Check the tool name and argument fields against the registry."""
    if name not in registry:
        raise ValueError(f"Unknown tool: {name}")

    fields = registry[name][1]
    if (
        not isinstance(args, dict)
        or args.keys() != fields.keys()
        or any(not isinstance(args[k], t) for k, t in fields.items())
    ):
        raise ValueError(f"Expected arguments: {fields}")


def dispatch(function: Payload, loaded: set[str], cfg: Config) -> str:
    """Load a definition or invoke a previously loaded tool."""
    try:
        name = function["name"]
        args = json.loads(function["arguments"])
        validate(name, args, META)
        target = args["name"]

        if name != "execute":
            content = definition(target, name == "load_skill", cfg)
            loaded.add(f"{name.removeprefix('load_')}:{target}")
            return content

        if "tool:" + target not in loaded:
            raise ValueError(f"Call load_tool for {target} first")

        validate(target, args["arguments"], TOOLS)
        return truncate(execute(target, args["arguments"], cfg), cfg.output_chars)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return f"Error: {exc}"
