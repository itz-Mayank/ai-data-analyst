"""Provider adapters, tested against fake SDK clients (no network, no API keys)."""

from types import SimpleNamespace as NS

from analyst.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider
from analyst.llm.base import ToolResultPayload, ToolSpec
from analyst.llm.openai_provider import OpenAICompatibleProvider

TOOLS = [ToolSpec("run_sql", "Run SQL", {"type": "object", "properties": {"sql": {"type": "string"}},
                                         "required": ["sql"]})]


# ----- Anthropic -----------------------------------------------------------------------------------------
class _FakeStream:
    def __init__(self, message, events):
        self.message, self.events = message, events

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(self.events)

    def get_final_message(self):
        return self.message


class _FakeAnthropic:
    def __init__(self, message, events=()):
        self.kwargs = None
        outer = self

        class _Messages:
            def stream(self, **kwargs):
                outer.kwargs = kwargs
                return _FakeStream(message, list(events))

        self.beta = NS(messages=_Messages())


def _usage():
    return NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=100, cache_creation_input_tokens=0)


def test_anthropic_request_shape_and_tool_parsing():
    content = [NS(type="thinking", thinking="plan"), NS(type="text", text="Let me check."),
               NS(type="tool_use", id="toolu_1", name="run_sql", input={"sql": "SELECT 1"})]
    msg = NS(content=content, stop_reason="tool_use", usage=_usage(), model="claude-opus-5-5")
    fake = _FakeAnthropic(msg, [NS(type="text", text="Let me check.")])
    p = AnthropicProvider("claude-opus-5-5", client=fake)
    streamed = []
    resp = p.complete("sys", [p.user_message("q")], TOOLS, on_text=streamed.append)

    kw = fake.kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["system"] == "sys"
    assert kw["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert kw["output_config"] == {"effort": "medium"}
    assert kw["cache_control"] == {"type": "ephemeral"}
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["tools"][0]["input_schema"]["required"] == ["sql"] and kw["tools"][0]["eager_input_streaming"]

    assert streamed == ["Let me check."]
    assert resp.stop_reason == "tool_use" and resp.tool_calls[0].arguments == {"sql": "SELECT 1"}
    assert resp.thinking == "plan" and resp.usage.cache_read_tokens == 100
    assert resp.assistant_message["content"] is content  # passed back unchanged


def test_anthropic_truncated_tool_input_is_not_executed():
    msg = NS(content=[NS(type="tool_use", id="t", name="run_sql", input={"sql": "SEL"})], stop_reason="max_tokens",
             usage=_usage(), model="m")
    resp = AnthropicProvider("claude-opus-5-5", client=_FakeAnthropic(msg)).complete("s", [], TOOLS)
    assert resp.tool_calls[0].parse_error and "truncated" in resp.tool_calls[0].parse_error


def test_anthropic_refusal_runs_no_tools():
    msg = NS(content=[NS(type="tool_use", id="t", name="run_sql", input={})], stop_reason="refusal",
             usage=_usage(), model="m")
    resp = AnthropicProvider("claude-opus-5-5", client=_FakeAnthropic(msg)).complete("s", [], TOOLS)
    assert resp.tool_calls == [] and resp.stop_reason == "refusal" and resp.text


def test_anthropic_legacy_model_omits_adaptive_thinking():
    msg = NS(content=[NS(type="text", text="hi")], stop_reason="end_turn", usage=_usage(), model="m")
    fake = _FakeAnthropic(msg)
    AnthropicProvider("claude-haiku-4-5", client=fake).complete("s", [], TOOLS)
    assert "thinking" not in fake.kwargs and "fallbacks" not in fake.kwargs


def test_anthropic_tool_results_message():
    p = AnthropicProvider("claude-opus-5-5", client=_FakeAnthropic(None))
    [msg] = p.tool_result_messages([ToolResultPayload("toolu_1", "ok"), ToolResultPayload("toolu_2", "bad", True)],
                                   note="stop now")
    assert msg["role"] == "user"
    assert [b["type"] for b in msg["content"]] == ["tool_result", "tool_result", "text"]
    assert msg["content"][1]["is_error"] is True


# ----- OpenAI-compatible -------------------------------------------------------------------------------
def _chunk(content=None, tool_calls=None, finish=None, usage=None):
    choices = [NS(delta=NS(content=content, tool_calls=tool_calls), finish_reason=finish)] if not usage else []
    return NS(choices=choices, usage=usage)


class _FakeOpenAI:
    def __init__(self, chunks):
        self.kwargs = None
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.kwargs = kwargs
                return iter(chunks)

        self.chat = NS(completions=_Completions())


def test_openai_streams_and_assembles_tool_calls():
    chunks = [
        _chunk(tool_calls=[NS(index=0, id="call_a", function=NS(name="run_sql", arguments='{"sql": "SEL'))]),
        _chunk(tool_calls=[NS(index=0, id=None, function=NS(name=None, arguments='ECT 1"}'))]),
        _chunk(finish="tool_calls"),
        _chunk(usage=NS(prompt_tokens=50, completion_tokens=7)),
    ]
    fake = _FakeOpenAI(chunks)
    p = OpenAICompatibleProvider("qwen2.5:7b", base_url="http://localhost:11434/v1", client=fake)
    resp = p.complete("sys", [p.user_message("q")], TOOLS)
    assert p.name == "ollama" and p.trims_history
    assert fake.kwargs["messages"][0] == {"role": "system", "content": "sys"}
    assert fake.kwargs["tools"][0]["function"]["name"] == "run_sql"
    assert resp.tool_calls[0].arguments == {"sql": "SELECT 1"} and resp.usage.input_tokens == 50
    assert resp.assistant_message["tool_calls"][0]["id"] == "call_a"


def test_openai_invalid_json_arguments_flagged():
    chunks = [_chunk(tool_calls=[NS(index=0, id="c", function=NS(name="run_sql", arguments="{not json"))]),
              _chunk(finish="tool_calls")]
    resp = OpenAICompatibleProvider("m", client=_FakeOpenAI(chunks)).complete("s", [], TOOLS)
    assert resp.tool_calls[0].parse_error


def test_openai_text_answer_streams():
    chunks = [_chunk(content="Hello "), _chunk(content="world"), _chunk(finish="stop")]
    got = []
    resp = OpenAICompatibleProvider("m", client=_FakeOpenAI(chunks)).complete("s", [], TOOLS, on_text=got.append)
    assert resp.text == "Hello world" and got == ["Hello ", "world"] and resp.stop_reason == "end_turn"


def _rate_limit_error(retry_after: str | None = None, message: str = "Rate limit reached"):
    import httpx2 as httpx
    import openai

    headers = {"retry-after": retry_after} if retry_after else {}
    response = httpx.Response(429, headers=headers, request=httpx.Request("POST", "https://x/v1/chat/completions"))
    return openai.RateLimitError(message, response=response, body=None)


def test_openai_waits_out_rate_limits(monkeypatch):
    import analyst.llm.openai_provider as mod

    slept = []
    monkeypatch.setattr(mod.time, "sleep", slept.append)
    chunks = [_chunk(content="ok"), _chunk(finish="stop")]
    fake = _FakeOpenAI(chunks)
    real_create = fake.chat.completions.create
    errors = [_rate_limit_error("2"), _rate_limit_error(message="Please try again in 1m3.5s.")]

    def flaky_create(**kwargs):
        if errors:
            raise errors.pop(0)
        return real_create(**kwargs)

    fake.chat.completions.create = flaky_create
    p = OpenAICompatibleProvider("m", base_url="https://api.groq.com/openai/v1", client=fake)
    assert p.complete("s", [], TOOLS).text == "ok"
    assert p.name == "groq" and slept == [2.5, 64.0]


def test_openai_gives_up_after_retries(monkeypatch):
    import pytest

    import analyst.llm.openai_provider as mod
    from analyst.llm.base import LLMError

    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    fake = _FakeOpenAI([])

    def always_limited(**kwargs):
        raise _rate_limit_error("1")

    fake.chat.completions.create = always_limited
    with pytest.raises(LLMError, match="Rate limited"):
        OpenAICompatibleProvider("m", client=fake, rate_limit_retries=2).complete("s", [], TOOLS)


def test_openai_daily_quota_fails_fast(monkeypatch):
    import pytest

    import analyst.llm.openai_provider as mod
    from analyst.llm.base import LLMError

    slept = []
    monkeypatch.setattr(mod.time, "sleep", slept.append)
    fake = _FakeOpenAI([])

    def quota(**kwargs):
        raise _rate_limit_error(message="Rate limit reached in organization `org_x` on tokens per day (TPD). "
                                        "Please try again in 7m7.2s. Need more tokens? Upgrade")

    fake.chat.completions.create = quota
    with pytest.raises(LLMError, match="quota is used up") as info:
        OpenAICompatibleProvider("m", client=fake).complete("s", [], TOOLS)
    assert slept == [] and "org_x" not in info.value.user_message and "Upgrade" not in info.value.user_message
