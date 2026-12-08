"""A deterministic, scripted provider for tests and offline demos of the agent loop."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from analyst.llm.base import LLMProvider, LLMResponse, TextCallback, ToolCall, ToolResultPayload, ToolSpec
from analyst.observability import Usage

# A script step is either a final text answer, or a list of (tool_name, arguments) calls.
ScriptStep = str | list[tuple[str, dict[str, Any]]] | Callable[[list[Any]], Any]


class ScriptedProvider(LLMProvider):
    name = "scripted"

    def __init__(self, script: list[ScriptStep], model: str = "scripted-model"):
        self.script = list(script)
        self.model = model
        self.calls: list[dict[str, Any]] = []  # what the agent sent on each call (for assertions)
        self._counter = 0

    def user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": text}

    def tool_result_messages(self, results: list[ToolResultPayload], note: str | None = None) -> list[Any]:
        msgs: list[Any] = [{"role": "tool", "tool_call_id": r.tool_call_id, "content": r.content,
                            "is_error": r.is_error} for r in results]
        if note:
            msgs.append({"role": "user", "content": note})
        return msgs

    def complete(self, system: str, messages: list[Any], tools: list[ToolSpec],
                 on_text: TextCallback | None = None, on_thinking: TextCallback | None = None) -> LLMResponse:
        self.calls.append({"system": system, "messages": list(messages), "tools": [t.name for t in tools]})
        if not self.script:
            step: ScriptStep = "No more scripted responses."
        else:
            step = self.script.pop(0)
        if callable(step):
            step = step(messages)
        if isinstance(step, str):
            if on_text:
                for word in step.split(" "):
                    on_text(word + " ")
            return LLMResponse(text=step, tool_calls=[], stop_reason="end_turn",
                               assistant_message={"role": "assistant", "content": step},
                               usage=Usage(input_tokens=100, output_tokens=len(step.split())), model=self.model)
        calls = []
        for name, args in step:
            self._counter += 1
            calls.append(ToolCall(id=f"call_{self._counter}", name=name, arguments=args))
        return LLMResponse(text="", tool_calls=calls, stop_reason="tool_use",
                           assistant_message={"role": "assistant", "content": None,
                                              "tool_calls": [{"id": c.id, "name": c.name, "args": c.arguments}
                                                             for c in calls]},
                           usage=Usage(input_tokens=100, output_tokens=20), model=self.model)
