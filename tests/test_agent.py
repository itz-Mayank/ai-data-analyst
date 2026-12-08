from analyst.agent.core import DataAnalystAgent, split_reasoning
from analyst.agent.prompts import STEP_BUDGET_NOTE
from analyst.data.catalog import DataCatalog
from analyst.llm.base import LLMError
from analyst.llm.fake import ScriptedProvider

FINAL = "West generated the most revenue.\n\n- West leads.\n\n**Reasoning:**\n- Summed revenue by region."


def test_tool_loop_produces_answer_steps_and_artifacts(catalog):
    provider = ScriptedProvider([
        [("run_sql", {"sql": "SELECT region, SUM(revenue) AS rev FROM sales GROUP BY 1 ORDER BY 2 DESC",
                      "purpose": "Sum revenue by region"})],
        FINAL,
    ])
    agent = DataAnalystAgent(provider, catalog)
    events = []
    turn = agent.ask("Which region generated the highest revenue?", on_event=events.append)

    assert turn.error is None
    assert turn.answer.startswith("West generated")
    assert turn.reasoning == "- Summed revenue by region."
    assert [s.tool for s in turn.steps] == ["run_sql"] and turn.steps[0].ok
    assert turn.sql_queries and "GROUP BY" in turn.sql_queries[0]
    assert {e.kind for e in events} >= {"llm_start", "tool_start", "tool_end", "text"}
    # The model saw the schema in the system prompt and the tool result in history.
    assert 'TABLE "sales"' in provider.calls[0]["system"]
    tool_msgs = [m for m in provider.calls[1]["messages"] if m.get("role") == "tool"]
    assert "West" in tool_msgs[0]["content"]


def test_conversation_memory_carries_over(catalog):
    provider = ScriptedProvider([FINAL, "Follow-up answer."])
    agent = DataAnalystAgent(provider, catalog)
    agent.ask("Which region is best?")
    agent.ask("And the worst?")
    second_call_messages = provider.calls[1]["messages"]
    assert second_call_messages[0]["content"] == "Which region is best?"
    assert second_call_messages[-1]["content"] == "And the worst?"
    assert len(agent.turns) == 2


def test_tool_errors_are_fed_back_for_self_correction(catalog):
    provider = ScriptedProvider([
        [("run_sql", {"sql": "SELECT nope FROM sales", "purpose": "bad"})],
        [("run_sql", {"sql": "SELECT COUNT(*) AS n FROM sales", "purpose": "fixed"})],
        "Done.",
    ])
    turn = DataAnalystAgent(provider, catalog).ask("How many rows?")
    assert [s.ok for s in turn.steps] == [False, True]
    error_result = [m for m in provider.calls[1]["messages"] if m.get("role") == "tool"][0]
    assert error_result["is_error"] and "QueryError" in error_result["content"]


def test_step_budget_is_enforced(catalog):
    looping = [("run_sql", {"sql": "SELECT 1 AS x", "purpose": "loop"})]
    provider = ScriptedProvider([looping] * 10)
    agent = DataAnalystAgent(provider, catalog, max_steps=2)
    turn = agent.ask("Loop forever")
    assert len(provider.calls) == 3  # max_steps + 1 model calls
    notes = [m for m in provider.calls[2]["messages"] if m.get("content") == STEP_BUDGET_NOTE]
    assert notes, "the model must be told to stop calling tools"
    assert "ran out of analysis steps" in turn.answer


def test_llm_failure_rolls_back_history(catalog):
    def boom(_messages):
        raise LLMError("provider down")

    provider = ScriptedProvider([FINAL, boom])
    agent = DataAnalystAgent(provider, catalog)
    agent.ask("first")
    before = list(agent.history)
    turn = agent.ask("second")
    assert turn.error == "provider down"
    assert agent.history == before


def test_guards_empty_question_and_no_data():
    agent = DataAnalystAgent(ScriptedProvider([]), DataCatalog())
    assert agent.ask("  ").error
    assert "Upload" in agent.ask("hello").error


def test_split_reasoning_variants():
    assert split_reasoning("A\n\n### Reasoning\n- b") == ("A", "- b")
    assert split_reasoning("A\nReasoning:\n- b") == ("A", "- b")
    assert split_reasoning("No section") == ("No section", "")
