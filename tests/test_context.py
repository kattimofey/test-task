import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from config import Config, Messages, Payload
from context import compact, size, summarize


@pytest.mark.parametrize("length,split", [(100, False), (10000, True)])
def test_summary_budget(length: int, split: bool) -> None:
    """Check chunk budgets and lossless history splitting."""
    cfg = Config(
        count=len, context_window=1000, summary_tokens=100, max_output_tokens=100
    )
    inputs = []

    def fake(messages: Messages, tools: list[Payload], limit: int) -> Payload:
        """Record each chunk after checking its request budget."""
        assert size(messages, tools, cfg) + limit <= cfg.context_window
        inputs.append(messages[-1]["content"].split("History: ")[1])
        return {"content": "summary"}

    history: Messages = [{"role": "assistant", "content": '"' * length}]
    assert summarize(history, cfg, fake) == "summary"
    assert (len(inputs) > 1) == split
    assert json.loads("".join(inputs)) == history


def test_atomic_recent_and_failure() -> None:
    """Check turn integrity and rollback on summary failure."""
    cfg = Config(context_window=3000, max_output_tokens=500, summary_tokens=100)
    messages: Messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "x" * 6500},
        {
            "role": "assistant",
            "tool_calls": [{"id": "1", "function": {"name": "bash"}}],
        },
        {"role": "tool", "tool_call_id": "1", "content": "result"},
    ]
    before = deepcopy(messages)
    with pytest.raises(ValueError, match="Empty"):
        compact(messages, [], set(), cfg, lambda *_: {"content": ""})
    assert messages == before
    result = compact(messages, [], set(), cfg, lambda *_: {"content": "progress"})
    assert result[:2] == before[:2] and result[-2:] == before[-2:]


def test_reused_tool_call_ids() -> None:
    """Check that call IDs are scoped to their own turn."""
    from context import group_turns

    history: Messages = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "1", "function": {"name": "load_skill"}}],
        },
        {"role": "tool", "tool_call_id": "1", "content": "full instructions"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "1", "function": {"name": "execute"}}],
        },
        {"role": "tool", "tool_call_id": "1", "content": "test report"},
    ]
    first, second = group_turns(history)
    assert "full instructions" not in first[-1]["content"]
    assert second[-1]["content"] == "test report"


@pytest.mark.parametrize(
    "summary_length, expected_size",
    [(280, 1334), (390, 1444), (170, 1224), (169, 1223), (168, 1222), (1, 1055)],
)
def test_compaction_never_increases_context_size(
    summary_length: int, expected_size: int
) -> None:
    """Reject summaries that leave the input unchanged or larger."""
    cfg = Config(
        count=len, context_window=2000, max_output_tokens=500, summary_tokens=400
    )
    messages: Messages = [
        {"role": "system", "content": "s" * 920},
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "x" * 180},
    ]
    original = deepcopy(messages)
    summary = "z" * summary_length
    candidate = messages[:2] + [
        {"role": "user", "content": "Task progress:\n" + summary}
    ]
    before = size(messages, [], cfg)
    assert before == 1223
    assert size(candidate, [], cfg) == expected_size

    result = compact(messages, [], set(), cfg, lambda *_: {"content": summary})

    assert messages == original
    assert size(result, [], cfg) <= before
    if expected_size >= before:
        assert result is messages
    else:
        assert result == candidate
        assert cfg.input_budget * cfg.compaction_target < size(result, [], cfg) < before


@pytest.mark.parametrize("length, called", [(156, False), (157, True)])
def test_compaction_threshold(length: int, called: bool) -> None:
    """Check the exact threshold for starting compaction."""
    cfg = Config(
        count=len, context_window=2000, max_output_tokens=500, summary_tokens=400
    )
    messages: Messages = [
        {"role": "system", "content": "s" * 920},
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "x" * length},
    ]
    ask = Mock(return_value={"content": "ok"})
    result = compact(messages, [], set(), cfg, ask)
    assert size(messages, [], cfg) == (1200 if called else 1199)
    assert ask.called == called
    assert (result is not messages) == called


@pytest.mark.parametrize("name_length", [250, 700])
def test_reload_names_count_toward_budget(name_length: int) -> None:
    """Include reload names in the input size estimate."""
    cfg = Config(
        count=len, context_window=2000, max_output_tokens=500, summary_tokens=300
    )
    tools = [{"description": "d" * 850}]
    history: Messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "x" * 250},
    ]
    ask = Mock(return_value={"content": "short"})
    original = deepcopy(history)
    assert size(history, tools, cfg) >= cfg.input_budget * cfg.compaction_threshold
    result = compact(history, tools, {"tool:" + "x" * name_length}, cfg, ask)
    assert result is history and result == original


@pytest.mark.parametrize(
    "force,length,summary_length",
    [(True, 180, 280), (False, 490, 490), (False, 600, 480)],
)
def test_required_compaction_failure(
    force: bool, length: int, summary_length: int
) -> None:
    """Check that failed mandatory compaction preserves history."""
    cfg = Config(
        count=len, context_window=2000, max_output_tokens=500, summary_tokens=500
    )
    history: Messages = [
        {"role": "system", "content": "s" * 920},
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "x" * length},
    ]
    original = deepcopy(history)
    with pytest.raises(ValueError, match="reduce|budget"):
        compact(
            history,
            [],
            set(),
            cfg,
            lambda *_: {"content": "z" * summary_length},
            force=force,
        )
    assert history == original


def test_every_accepted_compaction_reduces_full_context() -> None:
    """Check strict size reduction across successive compactions."""
    cfg = Config(
        count=len,
        context_window=3000,
        max_output_tokens=500,
        summary_tokens=150,
        keep_recent_turns=1,
    )
    tools = [{"description": "schema" * 30}]
    history: Messages = [
        {"role": "system", "content": "s" * 300},
        {"role": "user", "content": "task"},
    ]

    for turn in range(3):
        history.extend(
            [
                {"role": "assistant", "content": "work" * 360},
                {"role": "assistant", "content": "recent" * 40},
            ]
        )
        original = deepcopy(history)
        result = compact(
            history,
            tools,
            {"tool:read_file"},
            cfg,
            Mock(return_value={"content": f"step {turn}"}),
        )

        assert history == original
        assert result[:2] == original[:2] and result[-1] == original[-1]
        assert size(result, tools, cfg) < size(original, tools, cfg)
        history = result


@pytest.mark.parametrize("name", ["load_skill", "load_tool"])
@pytest.mark.parametrize("old, force", [(750, False), (750, True), (1200, False)])
def test_deliver_fresh_definition(name: str, old: int, force: bool) -> None:
    """Keep the latest definition until the model has seen it."""
    cfg = Config(
        count=len, context_window=2000, max_output_tokens=500, summary_tokens=200
    )
    history: Messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "x" * old},
        {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": name}}]},
        {"role": "tool", "tool_call_id": "1", "content": "definition" * 30},
    ]
    ask = Mock(return_value={"content": "short"})
    before = size(history, [], cfg)
    assert before >= cfg.compaction_threshold * cfg.input_budget
    result = compact(history, [], {"tool:bash"}, cfg, ask, force=force)
    assert result[-2:] == history[-2:]
    assert ask.called == (force or before > cfg.input_budget)
    assert size(result, [], cfg) <= cfg.input_budget
