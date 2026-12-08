"""Any OpenAI-compatible Chat Completions endpoint with function calling.

Covers OpenAI itself, Groq, Together, OpenRouter, and local models served by Ollama
(base_url http://localhost:11434/v1). Local models have small context windows, so this provider
lets the agent trim old turns.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import openai

from analyst.llm.base import (
    LLMError,
    LLMProvider,
    LLMResponse,
    TextCallback,
    ToolCall,
    ToolResultPayload,
    ToolSpec,
)
from analyst.observability import Usage

MAX_RATE_LIMIT_WAIT_S = 65.0


def _retry_after_seconds(exc: openai.RateLimitError, default: float) -> float:
    """Seconds to wait before retrying: the Retry-After header, else 'try again in 7.5s' in the message."""
    wait = None
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    if header:
        try:
            wait = float(header)
        except ValueError:
            wait = None
    if wait is None:
        match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(exc))
        if match:
            wait = int(match.group(1) or 0) * 60 + float(match.group(2))
    return max(wait if wait is not None else default, 0.5) + 0.5


class OpenAICompatibleProvider(LLMProvider):
    name = "openai"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.1,
        max_history_chars: int = 60_000,
        rate_limit_retries: int = 6,
        client: openai.OpenAI | None = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.trims_history = True
        self.max_history_chars = max_history_chars
        self.rate_limit_retries = rate_limit_retries
        self.base_url = base_url
        if base_url and "11434" in base_url:
            self.name = "ollama"
        elif base_url and "groq.com" in base_url:
            self.name = "groq"
        self.client = client or openai.OpenAI(api_key=api_key or "not-needed-for-local", base_url=base_url,
                                              timeout=300.0, max_retries=2)

    def user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": text}

    def tool_result_messages(self, results: list[ToolResultPayload], note: str | None = None) -> list[Any]:
        msgs: list[dict[str, Any]] = [
            {"role": "tool", "tool_call_id": r.tool_call_id,
             "content": ("ERROR: " if r.is_error else "") + r.content}
            for r in results
        ]
        if note:
            msgs.append({"role": "user", "content": note})
        return msgs

    @staticmethod
    def _tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": t.parameters}} for t in tools]

    def _create_with_backoff(self, request: dict[str, Any]) -> Any:
        """Open the stream, waiting out per-minute rate limits (free tiers such as Groq's 8k tokens/min are
        hit within one multi-step question). Safe to retry: a 429 arrives before any output is streamed."""
        for attempt in range(self.rate_limit_retries + 1):
            try:
                try:
                    return self.client.chat.completions.create(**request)
                except openai.BadRequestError:
                    if "stream_options" not in request:
                        raise
                    request.pop("stream_options")  # some compatible servers reject it
                    return self.client.chat.completions.create(**request)
            except openai.RateLimitError as exc:
                wait = _retry_after_seconds(exc, default=5.0 * (attempt + 1))
                if wait > MAX_RATE_LIMIT_WAIT_S:  # a daily quota, not a per-minute one: waiting won't help
                    detail = str(getattr(exc, "message", exc)).split(" Need more tokens?")[0]
                    detail = re.sub(r" in organization `[^`]*`", "", detail)
                    raise LLMError(f"The model provider's quota is used up ({detail[:300]}). "
                                   "Pick another model in the sidebar or try later.") from exc
                if attempt == self.rate_limit_retries:
                    raise
                time.sleep(wait)
        raise AssertionError("unreachable")

    def complete(
        self,
        system: str,
        messages: list[Any],
        tools: list[ToolSpec],
        on_text: TextCallback | None = None,
        on_thinking: TextCallback | None = None,
    ) -> LLMResponse:
        request = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "tools": self._tools(tools),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        try:
            stream = self._create_with_backoff(request)
            text_parts: list[str] = []
            calls: dict[int, dict[str, str]] = {}
            finish = "stop"
            usage = Usage()
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage = Usage(input_tokens=chunk.usage.prompt_tokens or 0,
                                  output_tokens=chunk.usage.completion_tokens or 0)
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if delta and delta.content:
                    text_parts.append(delta.content)
                    if on_text:
                        on_text(delta.content)
                for tc in (delta.tool_calls or []) if delta else []:
                    slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["arguments"] += tc.function.arguments
                if choice.finish_reason:
                    finish = choice.finish_reason
        except openai.AuthenticationError as exc:
            raise LLMError("The API key was rejected by the OpenAI-compatible endpoint.") from exc
        except openai.NotFoundError as exc:
            raise LLMError(f"Model '{self.model}' not found at this endpoint (for Ollama: `ollama pull {self.model}`).") from exc
        except openai.RateLimitError as exc:
            raise LLMError("Rate limited by the model provider. Try again shortly.", retryable=True) from exc
        except openai.APIConnectionError as exc:
            where = self.base_url or "api.openai.com"
            raise LLMError(f"Could not connect to {where}. Is the server running?", retryable=True) from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"Model endpoint error {exc.status_code}: {exc.message}") from exc

        tool_calls: list[ToolCall] = []
        native_calls = []
        for i, slot in sorted(calls.items()):
            call_id = slot["id"] or f"call_{i}"
            raw = slot["arguments"].strip() or "{}"
            try:
                args = json.loads(raw)
                err = None if isinstance(args, dict) else "Arguments must be a JSON object."
                args = args if isinstance(args, dict) else {}
            except json.JSONDecodeError:
                args, err = {}, f"Arguments were not valid JSON: {raw[:300]}"
            if finish == "length":
                err = "Tool arguments were truncated (max tokens reached)."
            tool_calls.append(ToolCall(id=call_id, name=slot["name"], arguments=args, parse_error=err))
            native_calls.append({"id": call_id, "type": "function",
                                 "function": {"name": slot["name"], "arguments": raw}})

        text = "".join(text_parts).strip()
        assistant: dict[str, Any] = {"role": "assistant", "content": text or None}
        if native_calls:
            assistant["tool_calls"] = native_calls
        stop = "tool_use" if tool_calls else ("max_tokens" if finish == "length" else "end_turn")
        return LLMResponse(text=text, tool_calls=tool_calls, stop_reason=stop, assistant_message=assistant,
                           usage=usage, model=self.model)
