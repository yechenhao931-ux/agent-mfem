"""Run logger with API-reported token usage.

Writes every LLM request/response and tool call/result to a JSONL file
and sums response.usage.total_tokens once per LLM request. Tool results are
already included in subsequent prompt usage and are never added separately.
Missing usage is reported explicitly; no local estimates enter these totals.
See https://developer.ecnu.edu.cn/vitepress/llm/api/completions.html.

Usage:

    with RunLogger() as log:                       # auto path: logs/run_<ts>.jsonl
        agent = ReActAgent(llm, tools, logger=log)
        await agent.run("...")
        print(log.summary())
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TokenTally:
    """Known usage only; total is authoritative, not recomputed from parts."""

    prompt: int | None = 0
    completion: int | None = 0
    total: int = 0
    reported_calls: int = 0

    def add(self, usage: dict | None) -> bool:
        if not usage or not _is_token_count(usage.get("total_tokens")):
            return False
        self.total += usage["total_tokens"]
        self.reported_calls += 1
        for attr, key in (("prompt", "prompt_tokens"), ("completion", "completion_tokens")):
            current, value = getattr(self, attr), usage.get(key)
            # A missing breakdown is unknown, not zero. Preserve total-only APIs.
            setattr(self, attr, current + value
                    if current is not None and _is_token_count(value) else None)
        return True


def _is_token_count(value: Any) -> bool:
    return type(value) is int and value >= 0


RULE = "═" * 70
SUBRULE = "─" * 70
TRUNC_LIMIT = 4096          # truncate any single string longer than this
ARG_TRUNC_LIMIT = 1024       # tool_call argument summary shown inline


def _truncate(s: str, n: int = TRUNC_LIMIT) -> str:
    if len(s) <= n:
        return s
    half = (n - 40) // 2
    return f"{s[:half]}\n  …({len(s) - n + 40} chars elided)…\n{s[-half:]}"


def _indent(s: str, prefix: str = "  ") -> str:
    return "\n".join(prefix + line for line in s.splitlines())


@dataclass
class RunLogger:
    """Writes both a machine-readable JSONL and a human-readable .log file."""
    path: Path | str | None = None
    tokens: TokenTally = field(default_factory=TokenTally)
    turns: int = 0
    tool_calls: int = 0

    def __post_init__(self) -> None:
        if self.path is None:
            ts = time.strftime("%Y%m%d_%H%M%S")
            base = Path("logs") / f"run_{ts}"
        else:
            base = Path(self.path).with_suffix("")
        base.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = base.with_suffix(".jsonl")
        self.log_path = base.with_suffix(".log")
        self.path = self.jsonl_path  # back-compat
        self._jsonl = self.jsonl_path.open("a", encoding="utf-8")
        self._log = self.log_path.open("a", encoding="utf-8")
        self._start = time.time()

    # ---- low-level writers -------------------------------------------------

    def _emit(self, event: str, **fields: Any) -> None:
        rec = {"ts": round(time.time() - self._start, 3), "event": event, **fields}
        self._jsonl.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._jsonl.flush()

    def _pretty(self, block: str) -> None:
        self._log.write(block.rstrip() + "\n")
        self._log.flush()

    # ---- specific events ---------------------------------------------------

    def log_llm_request(self, messages: list[dict], tools: list[dict] | None = None) -> None:
        self.turns += 1
        self._emit("llm_request", turn=self.turns, messages=messages, tools=tools)

        # Pretty: turn header, plus the system/user preamble whenever a node
        # starts a fresh sub-conversation (no assistant/tool yet). One flow runs
        # several nodes (PARSE/DIAGNOSE/REPAIR…) through one logger; keying off a
        # fresh message list — not turn==1 — means each node's prompt+context
        # gets printed, not only the very first.
        lines = [f"\n{RULE}", f"turn {self.turns}", RULE]
        node_start = not any(m.get("role") in ("assistant", "tool") for m in messages)
        if node_start:
            for m in messages:
                lines.append(self._fmt_message(m))
            if tools:
                names = ", ".join(t.get("function", {}).get("name", "?") for t in tools)
                lines.append(f"[tools available] {names}")
        self._pretty("\n".join(lines))

    def log_llm_response(self, message: dict, finish_reason: str | None = None,
                         usage: Any = None) -> None:
        # SDK responses expose a Pydantic object; direct HTTP clients use dicts.
        if usage is not None and hasattr(usage, "model_dump"):
            usage = usage.model_dump(mode="json", exclude_none=True)
        if not isinstance(usage, dict):
            usage = None
        reported = self.tokens.add(usage)
        self._emit("llm_response", turn=self.turns, message=message,
                   finish_reason=finish_reason, usage=usage,
                   token_source="api_usage" if reported else "unavailable")

        token_info = (f"usage: prompt={usage.get('prompt_tokens', 'N/A')} "
                      f"completion={usage.get('completion_tokens', 'N/A')} "
                      f"total={usage['total_tokens']} tok (API)"
                      if reported else "usage: unavailable")
        header = f"[assistant]  finish={finish_reason}  {token_info}"
        body_parts = [header]
        content = (message.get("content") or "").strip()
        if content:
            body_parts.append(_indent(_truncate(content)))
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function", {})
            name = fn.get("name", "?")
            args = fn.get("arguments", "")
            body_parts.append(f"  → {name}({_truncate(str(args), ARG_TRUNC_LIMIT)})")
        self._pretty("\n".join(body_parts))

    def log_tool_call(self, name: str, arguments: dict) -> None:
        self.tool_calls += 1
        self._emit("tool_call", name=name, arguments=arguments)
        # Pretty: covered by the '→ name(args)' line in the preceding llm_response.

    def log_tool_result(self, name: str, ok: bool, value: Any = None, error: str | None = None) -> None:
        self._emit("tool_result", name=name, ok=ok, value=value, error=error)

        status = "ok" if ok else "ERR"
        payload = value if ok else error
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
        self._pretty(
            f"[tool {name} → {status}]\n" + _indent(_truncate(text or ""))
        )

    # ---- formatting --------------------------------------------------------

    def _fmt_message(self, m: dict) -> str:
        role = m.get("role", "?")
        content = (m.get("content") or "").strip()
        head = f"[{role}]"
        if not content:
            return head
        return f"{head}\n" + _indent(_truncate(content))

    # ---- inspection --------------------------------------------------------

    def usage_summary(self) -> dict:
        """Reported subtotals and coverage; null means no usage was available.

        If some requests lack usage (including failed/interrupted requests),
        totals cover only reported calls and usage_complete is false. Historical
        estimate-based logs are not comparable to this API-based accounting.
        """
        available = self.tokens.reported_calls > 0 or self.turns == 0
        return {
            "prompt_tokens": self.tokens.prompt if available else None,
            "completion_tokens": self.tokens.completion if available else None,
            "total_tokens": self.tokens.total if available else None,
            "token_source": "api_usage" if available else "unavailable",
            "usage_reported_calls": self.tokens.reported_calls,
            "usage_missing_calls": self.turns - self.tokens.reported_calls,
            "usage_complete": self.tokens.reported_calls == self.turns,
        }

    def summary(self) -> dict:
        return {
            "jsonl_path": str(self.jsonl_path),
            "log_path": str(self.log_path),
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            **self.usage_summary(),
            "elapsed_s": round(time.time() - self._start, 2),
        }

    def close(self) -> None:
        if self._jsonl.closed:
            return
        summary = self.summary()
        self._emit("summary", **summary)
        self._pretty("\n" + RULE)
        self._pretty("summary")
        self._pretty(SUBRULE)
        for k, v in summary.items():
            self._pretty(f"  {k}: {v}")
        self._pretty(RULE)
        self._jsonl.close()
        self._log.close()

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
