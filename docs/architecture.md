# Architecture

## Components

```mermaid
flowchart LR
    U([User]) -->|upload CSVs, ask questions| UI

    subgraph UI["Streamlit UI · app/"]
        ASK[Ask tab<br/>streaming chat]
        DASH[Dashboard tab]
        DQ[Data quality tab]
        EXP[Report export<br/>MD / HTML]
    end

    subgraph CORE["Core package · analyst/"]
        AG["DataAnalystAgent<br/>agent/core.py<br/>tool loop · memory · step budget"]
        TB["ToolBox<br/>agent/tools.py<br/>schemas · validation"]
        subgraph LLM["LLM providers · llm/"]
            AP[Anthropic Claude<br/>official SDK]
            OP[OpenAI-compatible<br/>OpenAI · Groq · Ollama]
        end
        subgraph DATA["Data layer · data/"]
            LD["Loader<br/>validate · encoding · delimiter · types"]
            CAT["DataCatalog<br/>DuckDB in-memory, sandboxed<br/>SQL guard · timeout · cache"]
        end
        subgraph AN["Analytics · analytics/ (deterministic)"]
            ANO[Anomalies<br/>robust z / rolling baseline]
            FC[Forecast<br/>trend + seasonality]
            QA[Data quality]
            CH[Charts<br/>Plotly, validated palette]
            DB[Auto dashboard]
        end
        OBS["Observability<br/>JSON logs · per-turn trace"]
    end

    ASK --> AG
    AG <-->|messages + tool specs| LLM
    AG --> TB
    TB --> CAT
    TB --> ANO & FC & QA & CH
    LD --> CAT
    DASH --> DB --> ANO & CH
    DQ --> QA
    AG -.-> OBS
    TB -.-> OBS
```

## One question, end to end

```mermaid
sequenceDiagram
    autonumber
    participant UI as Streamlit
    participant A as Agent
    participant M as LLM
    participant T as ToolBox
    participant D as DuckDB (sandboxed)

    UI->>A: ask("Which region generated the highest revenue?")
    A->>M: system prompt (schema + join keys) + history + tool specs
    M-->>A: tool_use run_sql(sql, purpose)
    A->>T: validate arguments against the tool schema
    T->>D: SQL guard (single read-only SELECT) -> execute with timeout + row cap
    D-->>T: DataFrame
    T-->>A: compact text for the model (<= 50 rows) + artifacts for the UI (table, SQL)
    A-->>UI: event: tool_end (live step log)
    A->>M: tool_result
    M-->>A: streamed final answer (Markdown, ends with "Reasoning:")
    A-->>UI: text deltas, then the full turn (answer, charts, tables, SQL, steps, tokens, cost)
```

## Key decisions

| Decision | Why |
|---|---|
| **The LLM never computes numbers.** Every figure comes from a tool (SQL or a deterministic analytics function). | Hallucinated numbers are the main failure mode of "chat with your data". Tools make results reproducible and checkable, and the SQL is shown. |
| **DuckDB in-memory instead of executing LLM-written pandas.** | SQL is declarative and can be validated. Running generated Python would need a real sandbox. DuckDB is also fast on millions of rows. Pandas code is still *generated* for the user on request, not executed. |
| **Two independent safety layers for SQL.** | A guard accepts only one read-only statement and blocks file and extension functions. Underneath, the engine runs with `enable_external_access=false` and a locked configuration, so even a guard bypass cannot read files or reach the network (tested). |
| **Manual tool loop, no agent framework.** | Each step is bounded (`MAX_AGENT_STEPS`), logged, streamed to the UI and unit-testable with a scripted provider. Tool errors go back to the model so it can correct itself. |
| **Provider-neutral `LLMProvider` interface.** | Claude is the default. Any OpenAI-compatible endpoint (OpenAI, Groq, local Ollama) works for free or offline use. Each provider keeps history in its native format, so provider-specific blocks (e.g. Claude's thinking blocks) are passed back unchanged. |
| **Tool outputs split into `content` (for the model) and `artifacts` (for the UI).** | The model sees at most 50 rows and 12k characters per tool call, which bounds cost and context. The user sees full tables (up to 5,000 rows), interactive charts and CSV downloads. |
| **Deterministic analytics for anomalies, forecasts and quality.** | They return the same answer every time, come with an explanation and are covered by tests. The LLM's job is choosing the method and explaining the result, not doing the arithmetic. |
| **Robust statistics (median / MAD) on a log scale for skewed business data.** | Mean and standard deviation are pulled by the very outliers being hunted, and a big laptop order is not an error. On the sample data, this finds exactly the planted anomalies (see `tests/test_analytics.py`). |

## Claude-specific request settings

`analyst/llm/anthropic_provider.py`:

- **Model:** `claude-opus-5-5` by default. Change it with `ANTHROPIC_MODEL`.
- **Thinking:** adaptive thinking with summarized display. The summary appears under "Agent steps". Depth is set by `output_config.effort` (`ANTHROPIC_EFFORT`, default `medium`).
- **Prompt caching:** top-level `cache_control`. Tools and the system prompt (which holds the schema) form a stable prefix, so follow-up questions read it from cache. The UI shows cached token counts.
- **Refusal fallbacks:** server-side fallbacks (`fallbacks: "default"`, beta) for models that support them.
- **Streaming:** streamed responses with eager tool-input streaming. A tool input cut off at `max_tokens`, or one that can't be parsed, is never executed.
