"""Run logger + rough token estimator.

Writes every LLM request/response and tool call/result to a JSONL file
and accumulates token tallies. Token estimation is a deliberately simple
heuristic (CJK ~1.7 chars/token, other ~4 chars/token); use a real
tokenizer if you need accuracy.

Usage:

    with RunLogger() as log:                       # auto path: logs/run_<ts>.jsonl
        agent = ReActAgent(llm, tools, logger=log)
        await agent.run("...")
        print(log.summary())
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_CJK_RE = re.compile(r"[一-鿿㐀-䶿]")


def estimate_tokens(payload: Any) -> int:
    """Approximate tokens in any JSON-serializable payload."""
    if not payload:
        return 0
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
    cjk = sum(1 for c in text if _CJK_RE.match(c))
    other = len(text) - cjk
    return int(cjk / 1.7 + other / 4) + 1


@dataclass
class TokenTally:
    prompt: int = 0       # LLM input per call (re-sent history grows naturally)
    completion: int = 0   # LLM output per call
    tool: int = 0         # tool result text fed back into history

    @property
    def total(self) -> int:
        return self.prompt + self.completion + self.tool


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
        tok = estimate_tokens(messages) + (estimate_tokens(tools) if tools else 0)
        self.tokens.prompt += tok
        self._emit("llm_request", turn=self.turns, messages=messages, tools=tools, est_tokens=tok)

        # Pretty: turn header, plus the system/user preamble whenever a node
        # starts a fresh sub-conversation (no assistant/tool yet). One flow runs
        # several nodes (PARSE/DIAGNOSE/REPAIR…) through one logger; keying off a
        # fresh message list — not turn==1 — means each node's prompt+context
        # gets printed, not only the very first.
        lines = [f"\n{RULE}", f"turn {self.turns}  (req ~{tok} tok)", RULE]
        node_start = not any(m.get("role") in ("assistant", "tool") for m in messages)
        if node_start:
            for m in messages:
                lines.append(self._fmt_message(m))
            if tools:
                names = ", ".join(t.get("function", {}).get("name", "?") for t in tools)
                lines.append(f"[tools available] {names}")
        self._pretty("\n".join(lines))

    def log_llm_response(self, message: dict, finish_reason: str | None = None) -> None:
        tok = estimate_tokens(message)
        self.tokens.completion += tok
        self._emit("llm_response", turn=self.turns, message=message,
                   finish_reason=finish_reason, est_tokens=tok)

        header = f"[assistant]  finish={finish_reason}  ~{tok} tok"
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
        tok = estimate_tokens(value if ok else error)
        self.tokens.tool += tok
        self._emit("tool_result", name=name, ok=ok, value=value, error=error, est_tokens=tok)

        status = "ok" if ok else "ERR"
        payload = value if ok else error
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
        self._pretty(
            f"[tool {name} → {status}]  ~{tok} tok\n" + _indent(_truncate(text or ""))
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

    def summary(self) -> dict:
        return {
            "jsonl_path": str(self.jsonl_path),
            "log_path": str(self.log_path),
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "prompt_tokens": self.tokens.prompt,
            "completion_tokens": self.tokens.completion,
            "tool_tokens": self.tokens.tool,
            "total_tokens": self.tokens.total,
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
