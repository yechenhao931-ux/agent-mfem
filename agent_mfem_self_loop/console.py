"""Console transcript reporter for the Agent-MFEM Self-Loop agent."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from agent_mfem.llm import Message
from agent_mfem.tools import ToolResult


class ConsoleStepReporter:
    """Print visible LLM/tool events as they happen."""

    def __init__(self, *, stream: TextIO | None = None, max_chars: int = 6000) -> None:
        self.stream = stream or sys.stdout
        self.max_chars = max_chars

    def on_llm_response(self, iteration: int, message: Message) -> None:
        self._print(f"\n=== LLM turn {iteration} ===")
        content = (message.content or "").strip()
        if content:
            self._print("[assistant]")
            self._print(_indent(_truncate(content, self.max_chars)))
        elif message.tool_calls:
            self._print("[assistant] no text; requested tool call(s)")
        else:
            self._print("[assistant] empty response")

        for tc in message.tool_calls:
            self._print(f"[tool request] {tc.name}")
            self._print(_indent(_format_arguments(tc.name, tc.arguments, self.max_chars)))

    def on_tool_call(self, name: str, arguments: dict[str, Any]) -> None:
        self._print(f"\n--- running tool: {name} ---")
        if name == "bash":
            command = arguments.get("command", "")
            cwd = arguments.get("cwd", ".")
            timeout = arguments.get("timeout", 30)
            self._print(f"$ {command}")
            self._print(f"cwd={cwd} timeout={timeout}s")

    def on_tool_result(self, name: str, result: ToolResult) -> None:
        status = "ok" if result.ok else "error"
        self._print(f"--- tool result: {name} ({status}) ---")
        payload = result.value if result.ok else {"error": result.error}
        if name == "bash" and isinstance(payload, dict):
            self._print(_format_bash_result(payload, self.max_chars))
        else:
            self._print(_format_payload(payload, self.max_chars))

    def _print(self, text: str = "") -> None:
        print(text, file=self.stream, flush=True)


def _format_arguments(name: str, arguments: dict[str, Any], max_chars: int) -> str:
    if name == "bash":
        command = arguments.get("command", "")
        cwd = arguments.get("cwd", ".")
        timeout = arguments.get("timeout", 30)
        return _truncate(f"$ {command}\ncwd={cwd} timeout={timeout}s", max_chars)
    return _format_payload(arguments, max_chars)


def _format_bash_result(payload: dict[str, Any], max_chars: int) -> str:
    lines = [
        f"exit={payload.get('exit_code')}",
    ]
    if payload.get("timed_out"):
        lines.append(f"timed_out=true timeout={payload.get('timeout')}s")
    stdout = str(payload.get("stdout") or "")
    stderr = str(payload.get("stderr") or "")
    if stdout:
        lines.append("-- stdout --")
        lines.append(stdout.rstrip())
    if stderr:
        lines.append("-- stderr --")
        lines.append(stderr.rstrip())
    if payload.get("stdout_truncated") or payload.get("stderr_truncated"):
        lines.append("[output truncated by tool]")
    return _truncate("\n".join(lines), max_chars)


def _format_payload(payload: Any, max_chars: int) -> str:
    if isinstance(payload, str):
        return _truncate(payload, max_chars)
    try:
        text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        text = str(payload)
    return _truncate(text, max_chars)


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    marker = f"\n...[{len(text) - max_chars} chars hidden]...\n"
    keep = max(0, max_chars - len(marker))
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + text[-tail:]


def _indent(text: str, prefix: str = "  ") -> str:
    return "\n".join(prefix + line for line in text.splitlines())
