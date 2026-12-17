import json
import os
from pathlib import Path

import pytest

from config import Config
from tools import SKILLS, dispatch, execute, schema, setup


@pytest.fixture
def outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a workspace with a file outside it."""
    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.chdir(root)
    target = tmp_path / "outside"
    target.write_text("secret")
    return target


def test_file_boundaries(outside: Path) -> None:
    """Check that file tools reject unsafe paths."""
    Path("sub").mkdir()
    Path("link").symlink_to(outside)
    Path("dir").symlink_to(outside.parent)
    os.link(outside, "hard")
    for raw in [
        str(outside),
        "../outside",
        "link",
        "dir/outside",
        "hard",
        "sub/../../outside",
    ]:
        for content in (None, "changed"):
            with pytest.raises((ValueError, OSError)):
                if content is None:
                    execute("read_file", {"path": raw}, Config())
                else:
                    execute("write_file", {"path": raw, "content": content}, Config())
    with pytest.raises(ValueError, match="Symlinks"):
        execute("list_files", {"path": "dir"}, Config())
    assert outside.read_text() == "secret"


@pytest.mark.parametrize("limit", [1, 13, 30, 31])
def test_output_limit(limit: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the command output limit."""
    monkeypatch.setattr("tools.execute", lambda *_: "a" * 100)
    fn = {"name": "execute", "arguments": '{"name":"run_tests","arguments":{}}'}
    assert len(dispatch(fn, {"tool:run_tests"}, Config(output_chars=limit))) == limit


def test_explicit_schema_types() -> None:
    """Check JSON types in generated schemas."""
    spec = schema(
        "example", {"example": ("description", {"arguments": str, "options": dict})}
    )
    props = spec["parameters"]["properties"]
    assert props == {"arguments": {"type": "string"}, "options": {"type": "object"}}


@pytest.mark.parametrize(
    "action,name", [("load_tool", "bash"), ("load_skill", "testing")]
)
def test_reject_large_definition(action: str, name: str) -> None:
    """Reject oversized tool and skill definitions."""
    loaded: set[str] = set()
    cfg = Config(max_definition_bytes=5)
    result = dispatch(
        {"name": action, "arguments": json.dumps({"name": name})}, loaded, cfg
    )
    assert "too large" in result and not loaded
    with pytest.raises(ValueError, match="too large"):
        setup(Config(max_definition_bytes=5))


def test_utf8_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Measure skill size in UTF-8 bytes."""
    path = tmp_path / "skill.md"
    path.write_bytes("яя".encode())
    monkeypatch.setitem(SKILLS, "example", path)
    fn = {"name": "load_skill", "arguments": '{"name":"example"}'}
    assert dispatch(fn, set(), Config(max_definition_bytes=4)) == "яя"
    assert "too large" in dispatch(fn, set(), Config(max_definition_bytes=3))


def test_skill_symlink(outside: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject symbolic links to skill files."""
    link = Path("skill.md")
    link.symlink_to(outside)
    monkeypatch.setitem(SKILLS, "example", link)
    loaded: set[str] = set()
    fn = {"name": "load_skill", "arguments": '{"name":"example"}'}
    assert dispatch(fn, loaded, Config()).startswith("Error:")
    assert not loaded


def test_bad_calls() -> None:
    """Check error replies for invalid tool calls."""
    cfg = Config()
    for function in [
        {"name": "execute", "arguments": "{"},
        {"name": "bad", "arguments": "{}"},
        {"name": "load_tool", "arguments": "[]"},
        {"name": "load_tool", "arguments": '{"name":"oops"}'},
        {"name": "execute", "arguments": '{"name":"bash","arguments":{}}'},
    ]:
        assert dispatch(function, set(), cfg).startswith("Error:")


def test_local_files(outside: Path) -> None:
    """Exercise file operations and text search."""
    cfg = Config()
    args = {"path": "a file.txt"}
    text = "я $HOME\nsecond\nя"
    assert execute("write_file", {**args, "content": text}, cfg) == "Written"
    assert execute("read_file", args, cfg) == text
    assert execute("list_files", {"path": "."}, cfg) == "a file.txt"
    assert execute("search_text", {**args, "text": "я"}, cfg) == "1: я $HOME\n3: я"


def test_local_command(outside: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check local command execution and environment handling."""
    monkeypatch.setenv("LLM_API_KEY", "dummy")
    command = 'echo "${LLM_API_KEY-unset}"; echo failure >&2; exit 7'
    result = execute("bash", {"command": command}, Config())
    assert "Exit code: 7" in result and "unset" in result and "failure" in result
    assert "dummy" not in result


def test_timeout(outside: Path) -> None:
    """Check the command timeout message."""
    result = execute("bash", {"command": "exec sleep 3"}, Config(timeout=1))
    assert "timed out" in result


def test_local_pytest(outside: Path) -> None:
    """Run pytest in the working directory."""
    Path("test_ok.py").write_text("def test_ok(): assert True")
    assert "1 passed" in execute("run_tests", {}, Config())


def test_large_output(outside: Path) -> None:
    """Bound command and file excerpts while preserving the tail."""
    cfg = Config(output_chars=80)
    Path("log").write_text("start" + "x" * 50000 + "end")
    for output in (
        execute("read_file", {"path": "log"}, cfg),
        execute("bash", {"command": "cat log"}, cfg),
    ):
        assert len(output) <= 80 and "start" in output and output.endswith("end")
    with pytest.raises(ValueError, match="search limit"):
        execute("search_text", {"path": "log", "text": "end"}, cfg)
