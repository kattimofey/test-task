"""Original bash-only agent with shared API accounting and local command limits."""

import json

from agent import call_llm, metrics
from config import Config, Messages, Stats
from tools import run_command

ORIGINAL_SYSTEM_PROMPT = (
    "You are a coding agent. Your job is to help the user with programming "
    "tasks.\n"
    "\n"
    "You have access to ONE tool: `bash` — which executes shell commands and "
    "returns stdout/stderr.\n"
    "\n"
    "Workflow:\n"
    "1. Plan what needs to be done.\n"
    "2. Use `bash` to read files, run commands, write code, etc.\n"
    "3. After gathering enough information or completing the task, give your "
    "final answer in natural language.\n"
    "4. To finish, reply with a regular message (no tool call).\n"
    "\n"
    "Be concise. Explain what you're doing before each command."
)

ORIGINAL_COMMAND = {"type": "string", "description": "The bash command to execute."}
ORIGINAL_BASH = {
    "name": "bash",
    "description": "Execute a shell command and return the output.",
    "parameters": {
        "type": "object",
        "properties": {"command": ORIGINAL_COMMAND},
        "required": ["command"],
    },
}
ORIGINAL_TOOLS: Messages = [{"type": "function", "function": ORIGINAL_BASH}]


def run(task: str, cfg: Config, stats: Stats | None = None) -> str:
    """Run the original bash-only agent."""
    stats = stats if stats is not None else metrics()
    messages: Messages = [
        {"role": "system", "content": ORIGINAL_SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    for _ in range(cfg.max_turns):
        msg = call_llm(
            messages, ORIGINAL_TOOLS, cfg.max_output_tokens, cfg=cfg, stats=stats
        )
        calls = msg.get("tool_calls") or []
        if not calls:
            if not (msg.get("content") or "").strip():
                raise ValueError("Empty answer")
            return msg["content"]

        messages.append(
            {"role": "assistant", "content": msg.get("content"), "tool_calls": calls}
        )

        for call in calls:
            fn = call["function"]
            stats["tool_calls"] += 1

            try:
                if fn["name"] != "bash":
                    raise ValueError(f"Unknown tool: {fn['name']}")
                command = json.loads(fn["arguments"])["command"]
                if not isinstance(command, str):
                    raise TypeError("Expected a command string")
                result = run_command(command, cfg)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                result = f"Error: {exc}"

            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )

    raise RuntimeError("Turn limit exceeded")
