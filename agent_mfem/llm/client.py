"""LLMClient: a Runnable that consumes messages and returns an assistant Message.

Supports:
 - one-shot (`invoke` / `chat`) and streaming (`stream`)
 - native tool calling via `bind_tools(...)`
 - flexible input: str | list[Message] | list[dict]
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator

from agent_mfem.core.runnable import Runnable
from agent_mfem.llm.messages import Message, ToolCall, to_openai, user

if TYPE_CHECKING:
    from agent_mfem.observability import RunLogger
    from agent_mfem.tools.base import Tool


@dataclass
class StreamEvent:
    delta: str
    accumulated: str
    done: bool = False


class LLMClient(Runnable):
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = 0.1,
        tools: list["Tool"] | None = None,
        verify_ssl: bool | None = None,
        logger: "RunLogger | None" = None,
        extra_body: dict[str, Any] | None = None,
    ):
        _load_dotenv()
        self.model = model or os.getenv("ECNU_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        self.temperature = temperature
        self.extra_body = copy.deepcopy(extra_body)
        self._api_key = api_key or os.getenv("ECNU_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        self._base_url = base_url or os.getenv("ECNU_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        if verify_ssl is None:
            verify_ssl = os.getenv("ECNU_VERIFY_SSL", "true").strip().lower() not in ("false", "0", "no")
        self._verify_ssl = verify_ssl
        self.tools: list["Tool"] = list(tools) if tools else []
        self.logger = logger
        self._client = None

    # --- composition ---------------------------------------------------------

    def bind_tools(self, tools: list["Tool"]) -> "LLMClient":
        """Return a copy of this client with `tools` available for the model to call."""
        new = copy.copy(self)
        new.tools = list(tools)
        new._client = None  # lazy-rebuild not strictly needed; sharing is fine too
        new._client = self._client
        return new

    # --- main entry points ---------------------------------------------------

    async def invoke(self, input: Any) -> Message:
        messages = _coerce_messages(input)
        client = self._ensure_client()
        msg_dicts = to_openai(messages)
        tool_schemas = [_tool_schema(t) for t in self.tools] if self.tools else None
        if self.logger:
            self.logger.log_llm_request(msg_dicts, tool_schemas)
        kwargs: dict = {
            "model": self.model,
            "messages": msg_dicts,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.extra_body is not None:
            kwargs["extra_body"] = self.extra_body
        if tool_schemas:
            kwargs["tools"] = tool_schemas
        resp = await client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        out = _from_openai_message(choice.message)
        if self.logger:
            self.logger.log_llm_response(
                out.to_openai(), choice.finish_reason, usage=getattr(resp, "usage", None)
            )
        return out

    # Alias preserved for ergonomics.
    chat = invoke

    async def stream(self, input: Any) -> AsyncIterator[StreamEvent]:
        """Yield text deltas, then done=True after collecting final API usage."""
        messages = _coerce_messages(input)
        client = self._ensure_client()
        msg_dicts = to_openai(messages)
        if self.logger:
            self.logger.log_llm_request(msg_dicts)
        s = await client.chat.completions.create(
            model=self.model,
            messages=msg_dicts,
            **({"temperature": self.temperature} if self.temperature is not None else {}),
            **({"extra_body": self.extra_body} if self.extra_body is not None else {}),
            stream=True,
            stream_options={"include_usage": True},
        )
        accumulated = ""
        usage = None
        finish_reason = None
        try:
            async for chunk in s:
                if getattr(chunk, "usage", None) is not None:
                    # Usage chunks contain request totals, not per-chunk deltas.
                    usage = chunk.usage
                if not chunk.choices:  # The final usage-only chunk has no choices.
                    continue
                ch = chunk.choices[0]
                finish_reason = ch.finish_reason or finish_reason
                delta = ch.delta.content or ""
                accumulated += delta
                if delta:
                    yield StreamEvent(delta=delta, accumulated=accumulated)
        finally:
            if self.logger:
                self.logger.log_llm_response(
                    Message(role="assistant", content=accumulated).to_openai(),
                    finish_reason, usage=usage,
                )
            await s.close()
        yield StreamEvent(delta="", accumulated=accumulated, done=True)

    # --- internals -----------------------------------------------------------

    def _ensure_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            if not self._api_key:
                raise RuntimeError(
                    "Missing API key. Set ECNU_API_KEY in .env or export it before running."
                )
            kwargs: dict = {"api_key": self._api_key, "base_url": self._base_url}
            if not self._verify_ssl:
                import httpx
                kwargs["http_client"] = httpx.AsyncClient(verify=False)
            self._client = AsyncOpenAI(**kwargs)
        return self._client


# --- helpers --------------------------------------------------------------------

def _load_dotenv() -> None:
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:
        return

    path = find_dotenv(usecwd=True)
    if path:
        load_dotenv(path, override=False)


def _coerce_messages(input: Any) -> list[Message]:
    if isinstance(input, str):
        return [user(input)]
    if isinstance(input, Message):
        return [input]
    if isinstance(input, list):
        out: list[Message] = []
        for item in input:
            if isinstance(item, Message):
                out.append(item)
            elif isinstance(item, dict):
                out.append(Message(**item))
            else:
                raise TypeError(f"unsupported message: {type(item).__name__}")
        return out
    raise TypeError(f"unsupported input: {type(input).__name__}")


def _from_openai_message(choice) -> Message:
    tool_calls: list[ToolCall] = []
    if getattr(choice, "tool_calls", None):
        for tc in choice.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc.function.arguments}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
    return Message(role="assistant", content=choice.content or "", tool_calls=tool_calls)


def _tool_schema(tool: "Tool") -> dict:
    params = getattr(tool, "input_schema", None)
    if params is None:
        params = tool.args_model.model_json_schema() if tool.args_model else {"type": "object"}
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": params,
        },
    }
