"""Provider-neutral types for a tool-calling chat model.

The agent only talks to `LLMProvider`. Each provider keeps conversation history in its *own* native
message format (so provider-specific blocks such as Claude's thinking blocks are passed back exactly
as received) and exposes small helpers to build user and tool-result messages.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from analyst.observability import Usage

TextCallback = Callable[[str], None]


class LLMError(RuntimeError):
    """A model call failed. `user_message` is safe to show in the UI (never contains secrets)."""

    def __init__(self, user_message: str, *, retryable: bool = False):
        super().__init__(user_message)
        self.user_message = user_message
        self.retryable = retryable


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema (object)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    parse_error: str | None = None  # set when the model produced invalid JSON arguments


@dataclass
class ToolResultPayload:
    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str  # end_turn | tool_use | max_tokens | refusal
    assistant_message: Any  # provider-native message to append to history
    usage: Usage = field(default_factory=Usage)
    thinking: str = ""
    model: str = ""


class LLMProvider(ABC):
    name: str = "base"
    model: str = ""
    #: Whether the agent may drop old turns to fit a small context window.
    trims_history: bool = False
    max_history_chars: int = 400_000

    @abstractmethod
    def complete(
        self,
        system: str,
        messages: list[Any],
        tools: list[ToolSpec],
        on_text: TextCallback | None = None,
        on_thinking: TextCallback | None = None,
    ) -> LLMResponse:
        """Run one model turn (streaming text through the callbacks) and return the full response."""

    @abstractmethod
    def user_message(self, text: str) -> Any: ...

    @abstractmethod
    def tool_result_messages(self, results: list[ToolResultPayload], note: str | None = None) -> list[Any]:
        """Messages that answer every tool call of the previous assistant turn (plus an optional note)."""

    def describe(self) -> str:
        return f"{self.name}:{self.model}"
