"""Claude via the official Anthropic Python SDK (Messages API, streaming, manual tool loop).

Notes on the request shape:
* Adaptive thinking with summarized display: the summary is shown in the UI as the model's reasoning.
  Thinking depth is controlled with `output_config.effort` (default "medium").
* Prompt caching: top-level `cache_control` caches the stable prefix (tools + system prompt with the
  schema), so follow-up questions in a session are cheaper and faster.
* Server-side refusal fallbacks (beta) are enabled for the models that support them, so a policy
  decline is retried on a fallback model inside the same call instead of failing the turn.
* Tools stream their inputs eagerly; inputs are validated by the tool registry before execution and
  a truncated or unparseable input is never executed.
"""

from __future__ import annotations

from typing import Any

import anthropic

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

FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")
# Older models that do not accept adaptive thinking / effort.
_LEGACY_PREFIXES = ("claude-3", "claude-haiku-4", "claude-sonnet-4-5", "claude-sonnet-4-0", "claude-opus-4-5",
                    "claude-opus-4-1", "claude-opus-4-0")


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        api_key: str | None = None,
        effort: str = "medium",
        max_tokens: int = 16000,
        client: anthropic.Anthropic | None = None,
    ):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        # With no key the SDK resolves credentials itself (ANTHROPIC_API_KEY, or an `ant auth login` profile).
        self.client = client or (anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic())

    # ----- message helpers --------------------------------------------------------------------------
    def user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": text}

    def tool_result_messages(self, results: list[ToolResultPayload], note: str | None = None) -> list[Any]:
        content: list[dict[str, Any]] = [
            {"type": "tool_result", "tool_use_id": r.tool_call_id, "content": r.content, "is_error": r.is_error}
            for r in results
        ]
        if note:
            content.append({"type": "text", "text": note})
        return [{"role": "user", "content": content}]

    # ----- request ----------------------------------------------------------------------------------
    def _tools(self, tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "input_schema": t.parameters, "eager_input_streaming": True}
            for t in tools
        ]

    def _request(self, system: str, messages: list[Any], tools: list[ToolSpec]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
            "tools": self._tools(tools),
            "cache_control": {"type": "ephemeral"},
        }
        if not self.model.startswith(_LEGACY_PREFIXES):
            kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
            kwargs["output_config"] = {"effort": self.effort}
        if self.model in _FALLBACK_MODELS:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def complete(
        self,
        system: str,
        messages: list[Any],
        tools: list[ToolSpec],
        on_text: TextCallback | None = None,
        on_thinking: TextCallback | None = None,
    ) -> LLMResponse:
        kwargs = self._request(system, messages, tools)
        json_retries = 0
        while True:
            try:
                with self.client.beta.messages.stream(**kwargs) as stream:
                    for event in stream:
                        if event.type == "text" and on_text:
                            on_text(event.text)
                        elif event.type == "thinking" and on_thinking:
                            on_thinking(event.thinking)
                    message = stream.get_final_message()
                break
            except ValueError as exc:
                # The SDK could not parse a streamed tool input at all; there is no tool_use id to
                # answer, so re-issue the turn (bounded). API errors are not ValueError.
                json_retries += 1
                if json_retries > 2:
                    raise LLMError("The model produced malformed tool input repeatedly; please retry.") from exc
            except anthropic.AuthenticationError as exc:
                raise LLMError("Anthropic rejected the API key. Check ANTHROPIC_API_KEY or the key in the sidebar.") from exc
            except anthropic.PermissionDeniedError as exc:
                raise LLMError(f"This API key cannot use model '{self.model}'.") from exc
            except anthropic.NotFoundError as exc:
                raise LLMError(f"Model '{self.model}' was not found. Check ANTHROPIC_MODEL.") from exc
            except anthropic.RateLimitError as exc:
                raise LLMError("Rate limited by Anthropic (after retries). Wait a moment and try again.",
                               retryable=True) from exc
            except anthropic.BadRequestError as exc:
                raise LLMError(f"Anthropic rejected the request: {exc.message}") from exc
            except anthropic.APIStatusError as exc:
                raise LLMError(f"Anthropic API error {exc.status_code}. Try again shortly.",
                               retryable=exc.status_code >= 500) from exc
            except anthropic.APIConnectionError as exc:
                raise LLMError("Could not reach the Anthropic API. Check your network connection.",
                               retryable=True) from exc
            except TypeError as exc:
                # Raised by the SDK before sending when no credentials can be resolved.
                if "authentication" in str(exc).lower():
                    raise LLMError("No Anthropic credentials found. Set ANTHROPIC_API_KEY (or run "
                                   "`ant auth login`), or paste a key in the sidebar.") from exc
                raise

        return self._parse(message)

    def _parse(self, message: Any) -> LLMResponse:
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in message.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "thinking":
                thinking_parts.append(getattr(block, "thinking", "") or "")
            elif block.type == "tool_use":
                args = block.input if isinstance(block.input, dict) else {}
                parse_error = None if isinstance(block.input, dict) else "Tool input was not a JSON object."
                calls.append(ToolCall(id=block.id, name=block.name, arguments=args, parse_error=parse_error))

        stop = message.stop_reason or "end_turn"
        if stop == "max_tokens" and calls:
            # A tool input cut off at max_tokens may parse as a valid partial object: never run it.
            for c in calls:
                c.parse_error = "Tool input was truncated (max_tokens reached). Send a shorter input."
        u = message.usage
        usage = Usage(
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        text = "".join(text_parts).strip()
        if stop == "refusal" and not text:
            text = "I can't help with that request."
        return LLMResponse(
            text=text,
            tool_calls=[] if stop == "refusal" else calls,
            stop_reason="tool_use" if calls and stop != "refusal" else stop,
            # Pass the content back unchanged (thinking and fallback blocks included).
            assistant_message={"role": "assistant", "content": message.content},
            usage=usage,
            thinking="\n".join(p for p in thinking_parts if p).strip(),
            model=getattr(message, "model", self.model),
        )
