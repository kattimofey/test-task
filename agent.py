import argparse
import time
from dataclasses import replace
from email.utils import parsedate_to_datetime
from functools import partial

import requests

from config import Config, Messages, Payload, Stats
from context import check, compact
from tools import dispatch, setup

TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")


def metrics() -> Stats:
    """Initialize counters for one agent run."""
    return {
        **dict.fromkeys(TOKEN_FIELDS),
        "known_total_tokens": None,
        "compaction_tokens": 0,
        "llm_calls": 0,
        "tool_calls": 0,
        "compactions": 0,
        "retries": 0,
    }


def extract_usage(data: Payload) -> Payload | None:
    """Find usage in a successful or failed response."""
    usage = data.get("usage")
    error = data.get("error")
    if not usage and isinstance(error, dict):
        usage = error.get("usage")

    return usage if isinstance(usage, dict) else None


def is_retryable(exc: requests.RequestException, cfg: Config) -> bool:
    """Check whether a failed request can be retried."""
    if exc.response is not None:
        return exc.response.status_code in cfg.retry_statuses

    if isinstance(exc, requests.exceptions.SSLError):
        return False

    return isinstance(exc, (requests.ConnectionError, requests.Timeout))


def record(stats: Stats, usage: Payload | None, summary: bool) -> None:
    """Count attempts even when the response cannot be used."""
    usage = usage or {}
    total = usage.get("total_tokens")
    if total is None and all(
        isinstance(usage.get(k), int) for k in ("prompt_tokens", "completion_tokens")
    ):
        total = usage["prompt_tokens"] + usage["completion_tokens"]

    if total is not None:
        stats["known_total_tokens"] = (stats["known_total_tokens"] or 0) + total

    values = {k: usage.get(k) for k in TOKEN_FIELDS}
    values["total_tokens"] = total
    details = usage.get("prompt_tokens_details") or {}
    if values["cached_tokens"] is None and isinstance(details, dict):
        values["cached_tokens"] = details.get("cached_tokens")

    if summary:
        values["compaction_tokens"] = total

    for key, value in values.items():
        previous = stats[key] if stats["llm_calls"] else 0
        stats[key] = None if previous is None or value is None else previous + value

    stats["llm_calls"] += 1


def retry_delay(value: str, fallback: float) -> float:
    """Parse Retry-After or use the backoff delay."""
    if value.isdecimal():
        return int(value)

    try:
        return max(0, parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, OverflowError, TypeError):
        return fallback


def response_data(response: requests.Response) -> Payload:
    """Decode the response body or return an empty mapping."""
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def answer(data: Payload) -> Payload:
    """Extract the first complete assistant message."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError("No valid choice in LLM response")

    choice = choices[0]
    reason = choice.get("finish_reason", "stop")
    if reason not in ("stop", "tool_calls"):
        raise RuntimeError(f"Incomplete response: {reason}")

    if not isinstance(choice.get("message"), dict):
        raise TypeError("No message in LLM response")

    message = choice["message"]
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise TypeError("Expected text or null in message.content")

    validate_calls(message.get("tool_calls"))
    return message


def validate_calls(calls: object) -> None:
    """Check the entire batch before any command can have side effects."""
    if calls is None:
        return

    if not isinstance(calls, list):
        raise TypeError("Invalid tool calls")

    seen = set()
    for call in calls:
        if not isinstance(call, dict):
            raise TypeError("Invalid tool call")

        call_id = call.get("id")
        fn = call.get("function")
        if not isinstance(call_id, str) or not call_id.strip() or call_id in seen:
            raise ValueError("Missing or duplicate tool call ID")

        if (
            call.get("type", "function") != "function"
            or not isinstance(fn, dict)
            or not isinstance(fn.get("name"), str)
            or not isinstance(fn.get("arguments"), str)
        ):
            raise ValueError("Invalid tool function")
        seen.add(call_id)


def call_llm(
    messages: Messages, tools: list[Payload], limit: int, *, cfg: Config, stats: Stats
) -> Payload:
    """Send a budgeted request and record usage for each attempt."""
    check(messages, tools, limit, cfg)
    if not cfg.model or not cfg.base_url:
        raise ValueError("Set LLM_MODEL and LLM_BASE_URL")

    body: Payload = {
        "model": cfg.model,
        "messages": messages.copy(),
        "temperature": cfg.temperature,
        "max_tokens": limit,
    }
    if tools:
        body.update(tools=tools, tool_choice="auto")

    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}

    attempt = 0
    while True:
        response = None
        try:
            response = requests.post(
                url, json=body, headers=headers, timeout=cfg.timeout
            )

            data = response_data(response)
            record(stats, extract_usage(data), summary=not tools)
            response.raise_for_status()
            return answer(data)

        except requests.RequestException as exc:
            if response is None:
                record(stats, None, summary=not tools)

            if attempt == cfg.max_retries or not is_retryable(exc, cfg):
                raise

            delay = cfg.retry_backoff * 2**attempt
            if response is not None and "Retry-After" in response.headers:
                delay = retry_delay(response.headers["Retry-After"].strip(), delay)

            if delay > cfg.timeout:
                raise

            attempt += 1
            stats["retries"] += 1
            time.sleep(delay)


def append_results(
    messages: Messages, msg: Payload, loaded: set[str], cfg: Config
) -> None:
    """Append the assistant turn and its tool replies."""
    calls = msg["tool_calls"]
    messages.append(
        {"role": "assistant", "content": msg.get("content"), "tool_calls": calls}
    )

    for call in calls:
        result = dispatch(call["function"], loaded, cfg)
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})


def context_overflow(exc: requests.HTTPError) -> bool:
    """Detect a server-reported context overflow."""
    response = exc.response
    if response is None or response.status_code not in (400, 413, 422):
        return False

    data = response_data(response)
    error = data.get("error", data)
    return isinstance(error, dict) and "context_length_exceeded" in (
        error.get("code"),
        error.get("type"),
    )


def run(task: str, cfg: Config, stats: Stats | None = None) -> str:
    """Run the agent until it answers or reaches the turn limit."""
    stats = stats if stats is not None else metrics()
    ask = partial(call_llm, cfg=cfg, stats=stats)

    prompt, schemas = setup(cfg)
    messages: Messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": task},
    ]
    loaded: set[str] = set()

    for _ in range(cfg.max_turns):
        updated = compact(messages, schemas, loaded, cfg, ask)
        stats["compactions"] += int(updated is not messages)
        messages = updated

        try:
            msg = ask(messages, schemas, cfg.max_output_tokens)
        except requests.HTTPError as exc:
            if not context_overflow(exc):
                raise

            updated = compact(messages, schemas, loaded, cfg, ask, force=True)
            if updated is messages:
                raise

            messages = updated
            stats["compactions"] += 1
            stats["retries"] += 1

            # One physical retry only, even if the server now replies with 503.
            msg = ask(
                messages,
                schemas,
                cfg.max_output_tokens,
                cfg=replace(cfg, max_retries=0),
            )

        if not msg.get("tool_calls"):
            if not (msg.get("content") or "").strip():
                raise ValueError("Empty answer")

            return msg["content"]

        append_results(messages, msg, loaded, cfg)
        stats["tool_calls"] += len(msg["tool_calls"])

    raise RuntimeError("Turn limit exceeded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="+")
    args = parser.parse_args()
    print(run(" ".join(args.task), Config()))
