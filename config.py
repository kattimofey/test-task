from collections.abc import Callable
from dataclasses import dataclass, field
from os import getenv
from typing import Any

Payload = dict[str, Any]
Messages = list[Payload]
Ask = Callable[[Messages, list[Payload], int], Payload]
Stats = dict[str, Any]


@dataclass
class Config:
    base_url: str = field(default_factory=lambda: getenv("LLM_BASE_URL", ""))
    model: str = field(default_factory=lambda: getenv("LLM_MODEL", ""))
    api_key: str = field(default_factory=lambda: getenv("LLM_API_KEY", ""), repr=False)

    context_window: int = 32768
    max_output_tokens: int = 4096
    summary_tokens: int = 1024
    compaction_threshold: float = 0.8
    compaction_target: float = 0.5
    keep_recent_turns: int = 3

    max_turns: int = 100
    timeout: int = 120
    max_retries: int = 2
    retry_backoff: float = 1.0
    retry_statuses: tuple[int, ...] = (429, 502, 503, 504)

    max_definition_bytes: int = 16384
    output_chars: int = 8000
    temperature: float = 0.1
    count: Callable[[str], int] = lambda text: (len(text.encode()) + 2) // 3

    def __post_init__(self) -> None:
        """Validate context budgets and execution limits."""
        if not 0 < self.compaction_target < self.compaction_threshold <= 1:
            raise ValueError("Expected 0 < target < threshold <= 1")

        if not 0 < self.max_output_tokens < self.context_window:
            raise ValueError("Invalid response budget")

        if not 0 < self.summary_tokens < self.context_window:
            raise ValueError("Invalid summary budget")

        limits = (self.max_definition_bytes, self.timeout, self.output_chars)
        if min(*limits, self.max_turns) <= 0:
            raise ValueError("Expected positive limits")

        if min(self.keep_recent_turns, self.max_retries, self.retry_backoff) < 0:
            raise ValueError("Expected nonnegative counts and retry delay")

    @property
    def input_budget(self) -> int:
        """Return the space left after reserving the reply."""
        return self.context_window - self.max_output_tokens
