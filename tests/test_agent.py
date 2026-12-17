import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import requests

import agent
from benchmark import baseline
from benchmark import run as benchmark
from config import Config, Messages, Stats
from tools import META, SKILLS, TOOLS

Client = tuple[Mock, Mock, Config, Stats]


def response(status: int, **data: Any) -> requests.Response:
    """Build a mock JSON response."""
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(data).encode()
    return result


def success() -> requests.Response:
    """Return a successful reply with known usage."""
    return response(
        200, choices=[{"message": {"content": "ok"}}], usage={"total_tokens": 11}
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Client:
    """Replace HTTP calls and retry delays with mocks."""
    post = Mock()
    sleep = Mock()
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(agent.time, "sleep", sleep)
    cfg = Config(model="mock", base_url="http://localhost")
    return post, sleep, cfg, agent.metrics()


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_retry_with_usage(client: Client, status: int) -> None:
    """Check usage accounting across HTTP retries."""
    post, sleep, cfg, stats = client
    failed = response(status, usage={"total_tokens": 7})
    failed.headers["Retry-After"] = "3"
    post.side_effect = [failed, success()]
    assert agent.run("task", cfg, stats) == "ok"
    sleep.assert_called_once_with(3)
    assert stats["llm_calls"] == 2
    assert stats["retries"] == 1
    assert stats["total_tokens"] == stats["known_total_tokens"] == 18


@pytest.mark.parametrize("status", [400, 401, 403])
def test_no_retry_permanent(client: Client, status: int) -> None:
    """Check that permanent errors stop immediately."""
    post, sleep, cfg, stats = client
    post.return_value = response(status, error={"usage": {"total_tokens": 9}})
    with pytest.raises(requests.HTTPError):
        agent.run("task", cfg, stats)
    sleep.assert_not_called()
    assert stats["total_tokens"] == 9


def test_transient_network_errors(client: Client) -> None:
    """Check recovery from transient network failures."""
    post, sleep, cfg, stats = client
    post.side_effect = [requests.Timeout(), requests.ConnectionError(), success()]
    assert agent.run("task", cfg, stats) == "ok"
    assert [c.args[0] for c in sleep.call_args_list] == [1, 2]
    assert stats["total_tokens"] is None
    assert stats["known_total_tokens"] == 11


def test_summary_exhausted(client: Client) -> None:
    """Check accounting when summary retries run out."""
    post, sleep, cfg, stats = client
    post.return_value = response(503, usage={"total_tokens": 5})
    with pytest.raises(requests.HTTPError):
        agent.call_llm([], [], cfg.summary_tokens, cfg=cfg, stats=stats)
    assert post.call_count == 3
    assert sleep.call_count == 2
    assert stats["compaction_tokens"] == stats["total_tokens"] == 15


@pytest.mark.parametrize(
    "choices",
    [[], [{}], [{"finish_reason": "content_filter"}], [{"finish_reason": "length"}]],
)
def test_unusable_response(client: Client, choices: Messages) -> None:
    """Check usage for unusable model replies."""
    post, sleep, cfg, stats = client
    post.return_value = response(200, choices=choices, usage={"total_tokens": 8})
    with pytest.raises((TypeError, RuntimeError)):
        agent.run("task", cfg, stats)
    assert stats["total_tokens"] == 8
    sleep.assert_not_called()


@pytest.mark.parametrize(
    "reason", ["length", "content_filter", "error", "incomplete", None]
)
def test_incomplete_summary_usage(client: Client, reason: str | None) -> None:
    """Check usage for incomplete summaries."""
    post, sleep, cfg, stats = client
    post.return_value = response(
        200,
        choices=[{"finish_reason": reason, "message": {"content": "partial"}}],
        usage={"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
    )
    with pytest.raises(RuntimeError, match="Incomplete"):
        agent.call_llm([], [], cfg.summary_tokens, cfg=cfg, stats=stats)
    assert stats["total_tokens"] == stats["compaction_tokens"] == 14
    assert stats["prompt_tokens"] == 12 and stats["completion_tokens"] == 2
    sleep.assert_not_called()


def test_http_backoff(client: Client) -> None:
    """Check exponential retry delays."""
    post, sleep, cfg, stats = client
    post.side_effect = [response(502), response(504), success()]
    assert agent.run("task", cfg, stats) == "ok"
    assert [c.args[0] for c in sleep.call_args_list] == [1, 2]


def action(name: str, /, number: int = 1, **kwargs: Any) -> dict:
    """Build a numbered tool call."""
    fn = {"name": name, "arguments": json.dumps(kwargs)}
    return {"id": str(number), "type": "function", "function": fn}


def tool_response(
    *calls: dict, content: str = "Inspecting workspace. " * 20
) -> requests.Response:
    """Build a model reply containing tool calls."""
    message = {
        "content": content,
        "tool_calls": calls or [action("bash", command="pwd")],
    }
    return response(200, choices=[{"message": message}], usage={"total_tokens": 4})


def overflow() -> requests.Response:
    """Simulate a server-side context overflow."""
    return response(
        400, error={"code": "context_length_exceeded"}, usage={"total_tokens": 3}
    )


def test_server_compaction(client: Client) -> None:
    """Check recovery after a server-side overflow."""
    post, sleep, cfg, stats = client
    post.side_effect = [tool_response(), overflow(), success(), success()]
    assert agent.run("task", cfg, stats) == "ok"
    assert stats["compactions"] == 1
    assert stats["total_tokens"] == 29 and stats["compaction_tokens"] == 11
    assert post.call_count == 4
    assert "tools" not in post.call_args_list[2].kwargs["json"]
    sleep.assert_not_called()


@pytest.mark.parametrize("during_summary", [True, False])
def test_no_recursive_recovery(client: Client, during_summary: bool) -> None:
    """Check that recovery never calls itself."""
    post, _, cfg, stats = client
    attempts = [tool_response(), overflow()]
    if not during_summary:
        attempts.append(success())
    post.side_effect = [*attempts, overflow()]
    with pytest.raises(requests.HTTPError):
        agent.run("task", cfg, stats)
    assert post.call_count == len(attempts) + 1
    assert stats["compactions"] == (0 if during_summary else 1)
    assert stats["compaction_tokens"] == (3 if during_summary else 11)
    assert stats["total_tokens"] == (10 if during_summary else 21)


@pytest.mark.parametrize(
    "error", [response(400, error={"code": "bad_request"}), overflow()]
)
def test_no_recovery_without_history(client: Client, error: requests.Response) -> None:
    """Check that recovery requires compressible history."""
    post, _, cfg, stats = client
    post.return_value = error
    with pytest.raises(requests.HTTPError):
        agent.run("task", cfg, stats)
    assert post.call_count == 1 and stats["compactions"] == 0


def test_plain_bad_request_with_history(client: Client) -> None:
    """Check that unrelated request errors skip compaction."""
    post, _, cfg, stats = client
    post.side_effect = [
        tool_response(),
        response(400, error={"code": "invalid_schema"}),
    ]
    with pytest.raises(requests.HTTPError):
        agent.run("task", cfg, stats)
    assert post.call_count == 2 and stats["compactions"] == 0


def test_reload_and_cache(client: Client) -> None:
    """Check definition reloads and prefix stability."""
    post, _, cfg, stats = client
    cfg = replace(cfg, context_window=5000, max_output_tokens=500, summary_tokens=200)
    load = tool_response(
        action("load_skill", name="testing"), action("load_tool", 2, name="read_file")
    )
    read = tool_response(
        action("execute", name="read_file", arguments={"path": "missing"}),
        content="x" * 12000,
    )
    post.side_effect = [load, read, success(), load, read, success(), success()]
    assert agent.run("goal", cfg, stats) == "ok"
    assert stats["compactions"] == 2
    assert stats["total_tokens"] == 49 and stats["compaction_tokens"] == 22
    bodies = [c.kwargs["json"] for c in post.call_args_list]
    main = [b for b in bodies if "tools" in b]
    assert [item["function"]["name"] for item in main[0]["tools"]] == list(META)
    assert "parameters" not in main[0]["messages"][0]["content"]
    assert all(name in main[0]["messages"][0]["content"] for name in TOOLS)
    for b in main:
        assert b["tools"] == main[0]["tools"]
        assert b["messages"][:2] == main[0]["messages"][:2]
    skill = SKILLS["testing"].read_text()
    for b in main[1::2]:
        history = b["messages"]
        assert history[-2]["content"] == skill
        assert json.loads(history[-1]["content"])["name"] == "read_file"
        assert [m["role"] for m in history[-3:]] == ["assistant", "tool", "tool"]
    for b in main[2::2]:
        note = b["messages"][2]["content"]
        assert "skill:testing" in note and "tool:read_file" in note
        assert "parameters" not in str(b["messages"])
        assert skill.splitlines()[2] not in str(b["messages"])
    for b in bodies[2:6:3]:
        assert skill.splitlines()[2] not in str(b)


def test_fixture_triggers_compaction(
    client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that reading the benchmark files triggers compaction."""
    monkeypatch.chdir(benchmark.ROOT / "fixture")
    post, _, cfg, stats = client
    cfg = replace(benchmark.benchmark_config(), model=cfg.model, base_url=cfg.base_url)
    files = ["app.py", "storage.py", "cli.py", "test_app.py"]
    calls = [action("load_tool", name="read_file")]
    calls.extend(
        action("execute", i, name="read_file", arguments={"path": f})
        for i, f in enumerate(files, 2)
    )
    replies = iter([tool_response(c, content="") for c in calls])

    def respond(url: str, json: dict, **kwargs: Any) -> requests.Response:
        """Replay file requests and answer summary prompts."""
        return next(replies, success()) if "tools" in json else success()

    post.side_effect = respond
    assert agent.run(Path("task.md").read_text(), cfg, stats) == "ok"
    assert stats["tool_calls"] == len(calls) and stats["compactions"] >= 1
    print("fixture compactions:", stats["compactions"])


def test_no_history_budget(client: Client) -> None:
    """Reject an oversized task before contacting the model."""
    post, _, cfg, stats = client
    with pytest.raises(ValueError, match="budget"):
        agent.run("x" * 100000, cfg, stats)
    post.assert_not_called()


def test_original_rejects_extra_tools(client: Client) -> None:
    """Check that the baseline exposes only bash."""
    post, _, cfg, stats = client
    post.side_effect = [
        tool_response(
            action("write_file", path="file", content="bad"),
            action("load_skill", 2, name="testing"),
        ),
        success(),
    ]
    baseline.run("task", cfg, stats)
    first = post.call_args_list[0].kwargs["json"]
    assert first["messages"][0]["content"] == baseline.ORIGINAL_SYSTEM_PROMPT
    assert [tool["function"]["name"] for tool in first["tools"]] == ["bash"]
    assert stats["compactions"] == 0
    last = post.call_args.kwargs["json"]["messages"]
    assert all("Unknown tool" in m["content"] for m in last[-2:])


def test_missing_usage(client: Client) -> None:
    """Check that absent usage stays unknown."""
    post, _, cfg, stats = client
    post.return_value = response(200, choices=[{"message": {"content": "done"}}])
    agent.run("task", cfg, stats)
    assert stats["total_tokens"] is stats["known_total_tokens"] is None


def test_partial_metrics() -> None:
    """Check totals when only some usage is available."""
    stats = agent.metrics()
    agent.record(stats, {"total_tokens": 12}, False)
    agent.record(stats, None, True)
    agent.record(stats, {"total_tokens": 22}, False)
    assert (
        stats["total_tokens"]
        is stats["cached_tokens"]
        is stats["compaction_tokens"]
        is None
    )


def test_benchmark_verifier() -> None:
    """Exercise the benchmark verifier against a local solution."""

    def local_solution(*args: Any, **kwargs: Any) -> None:
        """Write a reference solution into the trial directory."""
        Path("storage.py").write_text("""
import json

def validate(priority):
    if priority not in ('low', 'normal', 'high'):
        raise ValueError

def save(path, tasks):
    for task in tasks:
        validate(task.get('priority', 'normal'))
    path.write_text(json.dumps(tasks))

def load(path):
    tasks = json.loads(path.read_text()) if path.exists() else []
    for task in tasks:
        validate(task.setdefault('priority', 'normal'))
    return tasks
""")
        Path("app.py").write_text("""
from storage import load, save, validate

def complete(tasks, title):
    for task in tasks:
        if task['title'] == title:
            task['done'] = True

def select(tasks, done=None, priority=None):
    if priority is not None:
        validate(priority)
    return [t for t in tasks if (done is None or t['done'] == done)
            and (priority is None or t.get('priority', 'normal') == priority)]
""")
        cli = Path("cli.py")
        cli.write_text(
            cli.read_text().replace(
                "select(tasks, done)", "select(tasks, done, args.priority)"
            )
        )
        Path("test_regression.py").write_text(
            "from app import select\n"
            "def test_open(): assert select([{'done': True}], False) == []"
        )

    assert not benchmark.trial(lambda *_: None, Config())["success"]
    assert benchmark.trial(local_solution, Config())["success"]

    def trivial_test(*args: Any) -> None:
        """Submit a test that already passes on the original task."""
        local_solution()
        Path("test_regression.py").write_text("def test_empty(): assert True")

    assert not benchmark.trial(trivial_test, Config())["success"]

    def broken_storage(*args: Any) -> None:
        """Leave the original storage module behind a working app facade."""
        local_solution()
        Path("storage.py").rename("working.py")
        app = Path("app.py")
        app.write_text(app.read_text().replace("from storage", "from working"))
        Path("storage.py").write_bytes((benchmark.FIXTURE / "storage.py").read_bytes())

    assert not benchmark.trial(broken_storage, Config())["success"]


def test_comparison_uses_fresh_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that both trials receive identical clean inputs."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_MODEL", "mock")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost")
    seen = []

    def submit(task: str, cfg: Config, stats: Stats) -> str:
        """Record trial inputs and mark the working copy."""
        assert not Path("verify.py").exists()
        assert not Path("submitted").exists()
        seen.append((Path.cwd(), task, cfg, Path("app.py").read_bytes()))
        Path("submitted").touch()
        stats["compactions"] = len(seen) - 1
        return "done"

    monkeypatch.setattr(baseline, "run", submit)
    monkeypatch.setattr(agent, "run", submit)
    monkeypatch.setattr(benchmark, "verify", lambda cfg: Path("submitted").read_bytes())
    benchmark.main()
    assert len(seen) == 2 and seen[0][0] != seen[1][0]
    assert seen[0][1:] == seen[1][1:]
    results = json.loads(Path("results.json").read_text())
    assert list(results) == ["baseline", "optimized"]
    assert all(row["success"] for row in results.values())
    assert not results["baseline"]["compaction_triggered"]
    assert results["optimized"]["compaction_triggered"]


def summary_response(text: str) -> requests.Response:
    """Build a summary reply with known usage."""
    return response(
        200, choices=[{"message": {"content": text}}], usage={"total_tokens": 13}
    )


@pytest.mark.parametrize("text", ["", "z" * 900])
def test_unused_summary_is_billed(client: Client, text: str) -> None:
    """Check that discarded summaries still count toward usage."""
    post, _, cfg, stats = client
    cfg = replace(
        cfg,
        count=len,
        context_window=4000,
        max_output_tokens=1000,
        compaction_threshold=0.58,
        compaction_target=0.4,
    )
    post.side_effect = [
        tool_response(),
        tool_response(content=""),
        summary_response(text),
        success(),
    ]

    if text:
        assert agent.run("task", cfg, stats) == "ok"
        last = post.call_args.kwargs["json"]["messages"]
        assert last[-1]["role"] == "tool"
        assert stats["total_tokens"] == 32
    else:
        with pytest.raises(ValueError, match="Empty summary"):
            agent.run("task", cfg, stats)
        assert stats["total_tokens"] == 21

    assert stats["compaction_tokens"] == 13
    assert stats["compactions"] == 0


def test_ineffective_forced_summary_stops_before_retry(client: Client) -> None:
    """Stop recovery when the summary cannot reduce the input."""
    post, _, cfg, stats = client
    post.side_effect = [tool_response(), overflow(), summary_response("z" * 900)]

    with pytest.raises(ValueError, match="did not reduce"):
        agent.run("task", cfg, stats)

    assert post.call_count == 3
    assert stats["compactions"] == stats["retries"] == 0
    assert stats["total_tokens"] == 20
    assert stats["compaction_tokens"] == 13


@pytest.mark.parametrize(
    "failure", [response(503, usage={"total_tokens": 2}), requests.Timeout()]
)
def test_overflow_retry_has_no_transport_retries(
    client: Client, failure: object
) -> None:
    """Check that the recovery request runs only once."""
    post, sleep, cfg, stats = client
    post.side_effect = [tool_response(), overflow(), success(), failure]

    with pytest.raises(requests.RequestException):
        agent.run("task", cfg, stats)

    assert post.call_count == 4
    assert stats["retries"] == stats["compactions"] == 1
    assert stats["compaction_tokens"] == 11
    sleep.assert_not_called()


def test_multipart_summary_billed_once_per_request(client: Client) -> None:
    """Count usage for every summary chunk exactly once."""
    post, _, cfg, stats = client
    cfg = replace(
        cfg, count=len, context_window=4000, max_output_tokens=1400, summary_tokens=500
    )
    post.side_effect = [
        tool_response(content='"' * 1300),
        success(),
        success(),
        success(),
    ]
    assert agent.run("task", cfg, stats) == "ok"
    assert stats["compactions"] == 1
    assert stats["compaction_tokens"] == 22
    assert stats["total_tokens"] == 37


@pytest.mark.parametrize("run", [agent.run, baseline.run])
def test_invalid_batch_has_no_side_effects(
    client: Client, run: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject the entire batch before the first side effect."""
    post, _, cfg, stats = client
    handler = Mock(return_value="done")
    monkeypatch.setattr(agent, "dispatch", handler)
    monkeypatch.setattr(baseline, "run_command", handler)
    first = action("bash", command="pwd")
    for invalid in [{}, first, {"id": "2", "function": {}}]:
        post.return_value = tool_response(first, invalid)
        with pytest.raises(ValueError):
            run("task", cfg, stats)
    handler.assert_not_called()


@pytest.mark.parametrize("run", [agent.run, baseline.run])
def test_empty_answer(client: Client, run: Any) -> None:
    """Reject empty final answers in both agents."""
    post, _, cfg, stats = client
    post.return_value = summary_response(" ")
    with pytest.raises(ValueError, match="Empty answer"):
        run("task", cfg, stats)


def test_component_usage() -> None:
    """Recover missing totals from both components and keep direct cache usage."""
    stats = agent.metrics()
    agent.record(
        stats, {"prompt_tokens": 11, "completion_tokens": 5, "cached_tokens": 2}, True
    )
    assert (
        stats["compaction_tokens"]
        == stats["known_total_tokens"]
        == stats["total_tokens"]
        == 16
    )
    assert stats["cached_tokens"] == 2
    agent.record(stats, {"prompt_tokens": 4}, False)
    assert stats["total_tokens"] is None and stats["known_total_tokens"] == 16


@pytest.mark.parametrize("run", [agent.run, baseline.run])
def test_unsupported_content_is_reported(client: Client, run: Any) -> None:
    """Keep the trial result and usage for unsupported response content."""
    post, _, cfg, _ = client
    post.return_value = response(
        200,
        choices=[{"message": {"content": [{"text": "hey"}]}}],
        usage={"total_tokens": 12},
    )
    result = benchmark.trial(run, cfg)
    assert not result["success"] and "message.content" in result["error"]
    assert result["total_tokens"] == 12


@pytest.mark.parametrize("mixed", [False, True])
def test_fresh_batch_reaches_model(
    client: Client, monkeypatch: pytest.MonkeyPatch, mixed: bool
) -> None:
    """Deliver fresh file reads and protect definitions in oversized batches."""
    post, _, cfg, stats = client
    monkeypatch.chdir(benchmark.FIXTURE)
    cfg = replace(benchmark.benchmark_config(), model=cfg.model, base_url=cfg.base_url)
    files = ["app.py", "storage.py", "cli.py", "test_app.py"]
    if mixed:
        files.append("task.md")
    calls = [
        action("execute", i, name="read_file", arguments={"path": f})
        for i, f in enumerate(files, 2)
    ]
    if mixed:
        calls.insert(0, action("load_skill", name="testing"))
    load = tool_response(action("load_tool", name="read_file"), content="")
    post.side_effect = [load, tool_response(*calls, content=""), success(), success()]
    assert agent.run(Path("task.md").read_text(), cfg, stats) == "ok"
    main = [
        c.kwargs["json"] for c in post.call_args_list if "tools" in c.kwargs["json"]
    ]
    assert len(main) == 3
    history = main[-1]["messages"]
    replies = history[-len(calls) :]
    assert [m["tool_call_id"] for m in replies] == [c["id"] for c in calls]
    if mixed:
        assert replies[0]["content"] == SKILLS["testing"].read_text()
        assert any("[truncated]" in m["content"] for m in replies)
    else:
        assert [m["content"] for m in replies] == [Path(f).read_text() for f in files]
