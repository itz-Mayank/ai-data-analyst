# AI Data Analyst

Upload one or more CSV files and ask questions in plain English. The app answers with real numbers computed by SQL, charts, anomaly explanations, forecasts and the SQL/pandas code behind each answer, and it explains how it reached every result.

Under the hood an LLM agent plans the analysis and calls tools: read-only SQL on DuckDB, charting, anomaly detection, forecasting and data-quality checks. The LLM never invents numbers.

![CI](https://github.com/itz-Mayank/ai-data-analyst/actions/workflows/ci.yml/badge.svg)

## Demo

<!-- DEMO -->

| Auto dashboard | Data quality, with one-click safe fixes |
|---|---|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Data quality](docs/screenshots/data_quality.png) |
| **Ask: chat with example questions** | **Data: schema, join keys, preview** |
| ![Ask](docs/screenshots/ask_empty.png) | ![Data](docs/screenshots/data.png) |

## Features

**Core requirements**

| Requirement | How it is met |
|---|---|
| Upload and validate one or more CSVs | Multi-file upload. Validation covers size limit, binary/empty files, encoding (UTF-8/Windows-1252/Latin-1), delimiter (`, ; \t \|`), missing or duplicate headers, malformed lines, empty rows/columns, and type inference (dates, `$1,234` → number). Every repair is reported to the user. |
| Answer questions in natural language | Tool-calling agent (Claude by default) with the schema, value samples and detected join keys in its prompt. |
| Business insights and summaries | Answers lead with the result, then 2–5 business insights. The Dashboard tab generates KPIs and insights automatically. |
| Charts (bar, line, pie, scatter, …) | `create_chart` tool: bar, horizontal bar, line, area, pie, scatter, histogram, box. Uses one CVD-validated palette, never dual axes, and folds the long tail into "Other". |
| SQL and/or pandas code | Every executed query is shown and downloadable. The model includes SQL and pandas equivalents when asked. |
| Detect anomalies and explain why | Robust statistics (median/MAD, rolling baselines, log scale for skewed money columns). Every flag comes with a reason such as *"week of 2025-07-20: 345,163 vs expected ~36,352 (+849%)"*, and anomaly charts show the expected band. |
| Explain the reasoning | Every answer ends with a **Reasoning** section (tables, method, assumptions, caveats). Each tool call states its purpose in a live step log, and Claude's reasoning summary is shown. |
| Conversation context | Full conversation memory, so follow-ups like *"now by region"* or *"show the SQL for that"* work. History is rolled back if a model call fails mid-question. |

**Bonus features implemented:** multi-file analysis with automatic join-key detection · dashboard generation · data quality checks with safe auto-fix · forecasting with a 95% range and backtest error · agentic workflow with tool calling · streaming responses · SQL result caching and prompt caching · optional password authentication · report export (Markdown, and HTML with interactive charts) · observability (JSON logs, per-turn traces, tokens and cost) · an evaluation framework · Docker and CI.

## Quick start

### Option A: Docker (recommended)

```bash
cp .env.example .env            # then set ANTHROPIC_API_KEY (or another provider)
docker compose up --build
# open http://localhost:8501 and click "Load sample dataset"
```

### Option B: Local Python (3.11+)

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # set your API key
streamlit run app/streamlit_app.py
```

### Choosing a model

Pick the provider in the sidebar, or set `LLM_PROVIDER` in `.env`:

| Provider | Setup | Notes |
|---|---|---|
| **Anthropic Claude** (default) | `ANTHROPIC_API_KEY` | `claude-opus-5-5` with adaptive thinking, prompt caching and refusal fallbacks |
| OpenAI | `OPENAI_API_KEY` | any tool-calling model, e.g. `gpt-4o-mini` |
| Groq | `GROQ_API_KEY` | free tier, default `openai/gpt-oss-120b`; waits out the 8k tokens/min limit, so multi-step answers are slower |
| Ollama (local, free) | `ollama pull qwen2.5:7b` | no key and no data leaves the machine; small models are less reliable at multi-step analysis |

An API key can also be pasted into the sidebar. It is used only for that browser session and is never logged.

The **Dashboard**, **Data quality** and **Data** tabs work without any model.

## Sample data

`data/samples/` holds a two-year retail dataset (2024–2025): `sales.csv` (7,156 order lines), `customers.csv` (300) and `products.csv` (12). Regenerate it with `python scripts/generate_sample_data.py` (fixed seed).

Some patterns are planted on purpose, so every feature has something real to find:

- growth of about 18% a year and a November/December peak
- an underperforming product: the Nimbus Smart Speaker declines through 2025
- a bulk-order spike on 2025-07-14 and an outage week (2024-09-09 to 2024-09-15)
- keying errors: quantities of 350, 480 and 615, plus two negative prices
- data quality problems: 4 duplicate rows, mis-cased region labels, 1.2% missing discounts

The tests assert that the detectors find exactly these.

## Architecture

```mermaid
flowchart LR
    U([User]) --> UI[Streamlit UI<br/>chat · dashboard · quality · export]
    UI --> AG[Agent<br/>tool loop · memory · step budget]
    AG <--> LLM[LLM provider<br/>Claude · OpenAI · Groq · Ollama]
    AG --> TB[ToolBox<br/>schema-validated tools]
    TB --> SQL[(DuckDB in-memory<br/>read-only guard + sandbox)]
    TB --> AN[Deterministic analytics<br/>anomalies · forecast · quality · charts]
    CSV[/CSV files/] --> LD[Loader<br/>validate · clean · infer types] --> SQL
    AG -.-> OBS[JSON logs + traces]
```

The LLM plans the analysis and writes the explanation. All numbers come from tools.

See **[docs/architecture.md](docs/architecture.md)** for the component diagram, the request sequence, design decisions and the Claude request settings.

```
analyst/
  agent/       core.py (tool loop, memory, events) · tools.py (6 tools + validation) · prompts.py
  llm/         base.py (provider interface) · anthropic_provider.py · openai_provider.py · fake.py (tests)
  data/        loader.py (CSV validation) · catalog.py (DuckDB, cache, timeout) · sql_guard.py
  analytics/   anomalies.py · forecast.py · quality.py · charts.py · dashboard.py
  report.py · observability.py · auth.py · config.py
app/           streamlit_app.py (UI) · render.py
evals/         cases.json (benchmark) · run_evals.py · scoring.py
tests/         unit and integration tests (no network needed)
scripts/       generate_sample_data.py · capture_screens.py
```

## Testing and evaluation

```bash
pip install -r requirements-dev.txt
pytest -q          # 94 tests, offline: LLM providers are tested against fake SDK clients
ruff check .
```

Tests cover CSV edge cases, the SQL guard and the engine sandbox (a bypass attempt cannot read files), query timeouts and caching, planted anomalies and quality issues, all chart types, tool argument validation, the agent loop (self-correction after tool errors, step budget, memory, rollback on failure) and the request shape of each provider.

**End-to-end evals:** `python -m evals.run_evals [--provider anthropic|ollama|openai|groq]` asks the agent the 10 benchmark questions, including the six from the brief. Answers are scored against ground truth computed by SQL at run time (numbers within a tolerance, entities, tool usage, the reasoning section, multi-turn context and refusing to make up data). A JSON report is saved to `evals/results/`.

<!-- EVAL_RESULTS -->

## Safety and error handling

- **SQL:** only a single read-only `SELECT`/`WITH` statement is allowed. File and extension functions are blocked. DuckDB runs with external access disabled and its configuration locked. Each query has a timeout (`QUERY_TIMEOUT_S`) and a row cap.
- **LLM output is untrusted:** tool arguments are validated against JSON schemas before execution. A truncated or invalid tool input is never executed. Tool errors go back to the model, which retries.
- **Bounded cost:** a step budget per question (`MAX_AGENT_STEPS`) and capped tool output to the model (50 rows / 12k characters) limit token use.
- **Failures are contained:** provider errors (bad key, rate limit, network, unknown model) become clear messages in the UI, and the conversation history stays valid.
- **Secrets:** keys come from the environment or a session-only sidebar field. They are never logged, and the logs record only token counts, timings and tool names.
- **Optional auth:** set `APP_PASSWORD` to require a password (compared in constant time).

## Assumptions and implementation notes

- **Data size:** files up to 50 MB each (configurable). Data lives in memory for the browser session, so nothing is persisted server-side.
- **Data quality:** the uploaded data is analysed as-is. Issues are reported, and *Apply safe fixes* only removes exact duplicates and unifies labels that differ by case or spacing. Outliers and negative values are flagged, never silently changed, because deciding whether they are errors is a business call.
- **Vague questions:** for terms like "underperforming" or "best", the agent is instructed to state the criterion it chose (for example lowest revenue or declining year over year).
- **Forecasts:** deliberately simple and transparent (linear trend plus seasonality, residual-based range, backtest error). They are a baseline, not a production forecasting system.
- **Context:** the full conversation is kept for Claude, which has a 1M-token context. For small local models, the oldest turns are trimmed to fit.
- **Charts:** the palette is checked for colour-vision deficiency, and the app never uses dual axes. Each chart encodes one measure.

## Possible next steps

- Persist sessions and uploads (Postgres or S3) for multi-user deployment.
- Add Parquet/Excel inputs and database connectors (DuckDB already supports them; the sandbox would need a per-source allowlist).
- Add semantic column search for very wide schemas, so only relevant columns go into the prompt.
- Run evals on every prompt change in CI, with a cheaper model as the judge for free-text quality.
