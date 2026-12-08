"""The agent loop: question -> (model <-> tools)* -> answer, with streaming events and a trace.

Design choices
* Manual tool loop (not a framework): every step is visible, logged, bounded and testable.
* Conversation memory: provider-native history persists across questions, so follow-ups work.
  If a model call fails mid-question, history is rolled back so the conversation stays valid.
* Bounded: at most `max_steps` tool rounds per question; then the model is told to answer with what it has.
* Tool failures are returned to the model as error results so it can self-correct.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from analyst.agent.prompts import STEP_BUDGET_NOTE, build_system_prompt
from analyst.agent.tools import Artifact, ToolBox, format_args_for_log
from analyst.data.catalog import DataCatalog
from analyst.llm.base import LLMError, LLMProvider, ToolResultPayload
from analyst.observability import Trace, get_logger, log_event

log = get_logger("agent")


@dataclass
class AgentEvent:
    kind: str  # llm_start | text | thinking | tool_start | tool_end | error
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepRecord:
    tool: str
    purpose: str
    arguments: dict[str, Any]
    ok: bool
    summary: str
    duration_ms: float


@dataclass
class AgentTurn:
    question: str
    answer: str = ""
    reasoning: str = ""
    thinking: str = ""
    steps: list[StepRecord] = field(default_factory=list)
    artifacts: list[Artifact] = field(default_factory=list)
    trace: Trace = field(default_factory=Trace)
    error: str | None = None
    model: str = ""

    @property
    def sql_queries(self) -> list[str]:
        seen: list[str] = []
        for a in self.artifacts:
            if a.kind == "code" and a.meta.get("language") == "sql" and a.payload not in seen:
                seen.append(a.payload)
        return seen


# A line that is just a "Reasoning" heading: "**Reasoning:**", "### Reasoning", "Reasoning:" ...
_REASONING_RE = re.compile(r"^[ \t]*(?:#{1,6}[ \t]*)?\*{0,2}Reasoning:?\*{0,2}:?[ \t]*$", re.I | re.M)


def split_reasoning(text: str) -> tuple[str, str]:
    """Split the final answer into (answer, reasoning) at the last 'Reasoning' heading line."""
    matches = list(_REASONING_RE.finditer(text))
    if not matches:
        return text.strip(), ""
    m = matches[-1]
    return text[: m.start()].strip(), text[m.end():].strip()


class DataAnalystAgent:
    def __init__(self, provider: LLMProvider, catalog: DataCatalog, *, max_steps: int = 8,
                 max_rows_to_llm: int = 50):
        self.provider = provider
        self.catalog = catalog
        self.tools = ToolBox(catalog, max_rows_to_llm=max_rows_to_llm)
        self.max_steps = max_steps
        self.history: list[Any] = []
        self.turns: list[AgentTurn] = []

    def reset(self) -> None:
        self.history.clear()
        self.turns.clear()

    def set_provider(self, provider: LLMProvider) -> None:
        """Switching providers clears memory: history formats are provider-specific."""
        if provider.describe() != self.provider.describe():
            self.history.clear()
        self.provider = provider

    # ----- main entry point ---------------------------------------------------------------------------
    def ask(self, question: str, on_event: Callable[[AgentEvent], None] | None = None) -> AgentTurn:
        emit = on_event or (lambda e: None)
        turn = AgentTurn(question=question, model=self.provider.describe())
        trace = turn.trace
        question = question.strip()
        if not question:
            turn.error = "Please type a question."
            return turn
        if self.catalog.is_empty():
            turn.error = "Upload a CSV file (or load the sample dataset) first."
            return turn

        checkpoint = len(self.history)
        system = build_system_prompt(self.catalog.schema_text())
        self.history.append(self.provider.user_message(question))
        self._trim_history()
        log_event(log, "question", trace_id=trace.trace_id, provider=self.provider.describe(),
                  chars=len(question))

        thinking_parts: list[str] = []
        try:
            for step in range(self.max_steps + 1):
                emit(AgentEvent("llm_start", {"step": step}))
                with trace.span("llm", self.provider.model, step=step) as span:
                    resp = self.provider.complete(
                        system, self.history, self.tools.specs,
                        on_text=lambda t: emit(AgentEvent("text", {"text": t})),
                        on_thinking=lambda t: emit(AgentEvent("thinking", {"text": t})),
                    )
                    span.detail.update(input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens,
                                       cache_read=resp.usage.cache_read_tokens, stop=resp.stop_reason)
                trace.usage.add(resp.usage)
                if resp.thinking:
                    thinking_parts.append(resp.thinking)
                self.history.append(resp.assistant_message)

                if not resp.tool_calls:
                    turn.answer = resp.text or "(The model returned an empty answer.)"
                    if resp.stop_reason == "max_tokens":
                        turn.answer += "\n\n_(Answer was cut off at the output limit.)_"
                    break

                results = [self._run_tool(call, turn, emit) for call in resp.tool_calls]
                note = STEP_BUDGET_NOTE if step == self.max_steps - 1 else None
                if step == self.max_steps:
                    # The model ignored the budget note; close the loop with valid history.
                    results = [ToolResultPayload(r.tool_call_id, "Tool budget exhausted; not executed.", True)
                               for r in results]
                    self.history.extend(self.provider.tool_result_messages(results))
                    turn.answer = ("I ran out of analysis steps before finishing. Try a narrower question, "
                                   "or ask me to continue.")
                    break
                self.history.extend(self.provider.tool_result_messages(results, note))
        except LLMError as exc:
            del self.history[checkpoint:]
            turn.error = exc.user_message
            log.warning("llm error", extra={"fields": {"trace_id": trace.trace_id, "error": exc.user_message}})
            emit(AgentEvent("error", {"message": exc.user_message}))
        except Exception as exc:  # never leave the UI in a broken state
            del self.history[checkpoint:]
            turn.error = f"Unexpected error: {type(exc).__name__}: {exc}"
            log.exception("agent failure", extra={"fields": {"trace_id": trace.trace_id}})
            emit(AgentEvent("error", {"message": turn.error}))

        turn.thinking = "\n\n".join(thinking_parts)
        turn.answer, turn.reasoning = split_reasoning(turn.answer)
        trace.finish()
        log_event(log, "answer", trace_id=trace.trace_id, ok=turn.error is None, steps=len(turn.steps),
                  duration_ms=trace.duration_ms, input_tokens=trace.usage.input_tokens,
                  output_tokens=trace.usage.output_tokens, cache_read=trace.usage.cache_read_tokens,
                  cache_hits=self.catalog.cache_hits)
        self.turns.append(turn)
        return turn

    def _run_tool(self, call, turn: AgentTurn, emit: Callable[[AgentEvent], None]) -> ToolResultPayload:
        purpose = str(call.arguments.get("purpose", "")).strip()
        emit(AgentEvent("tool_start", {"tool": call.name, "purpose": purpose, "arguments": call.arguments}))
        start = time.perf_counter()
        if call.parse_error:
            content, ok, summary, artifacts = f"INVALID_INPUT: {call.parse_error}", False, call.parse_error, []
        else:
            with turn.trace.span("tool", call.name):
                out = self.tools.execute(call.name, call.arguments)
            content, ok, summary, artifacts = out.content, not out.is_error, out.summary, out.artifacts
        duration = round((time.perf_counter() - start) * 1000, 1)
        turn.artifacts.extend(artifacts)
        turn.steps.append(StepRecord(call.name, purpose, call.arguments, ok, summary, duration))
        log_event(log, "tool", trace_id=turn.trace.trace_id, tool=call.name, ok=ok, duration_ms=duration,
                  args=format_args_for_log(call.arguments))
        emit(AgentEvent("tool_end", {"tool": call.name, "ok": ok, "summary": summary, "duration_ms": duration}))
        return ToolResultPayload(call.id, content, is_error=not ok)

    def _trim_history(self) -> None:
        """For small-context providers, drop the oldest whole turns until history fits the budget."""
        if not self.provider.trims_history:
            return

        def size() -> int:
            return sum(len(str(m)) for m in self.history)

        while size() > self.provider.max_history_chars:
            # Find the start of the second user *question* and drop everything before it.
            starts = [i for i, m in enumerate(self.history)
                      if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)]
            if len(starts) < 2:
                break
            del self.history[: starts[1]]
