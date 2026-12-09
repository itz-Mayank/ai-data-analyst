"""AI Data Analyst - Streamlit front end.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `streamlit run app/streamlit_app.py` without installing the package
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from analyst.agent.core import AgentEvent, DataAnalystAgent  # noqa: E402
from analyst.analytics.dashboard import build_dashboard  # noqa: E402
from analyst.analytics.quality import apply_safe_fixes, assess_quality  # noqa: E402
from analyst.auth import check_password  # noqa: E402
from analyst.config import get_settings  # noqa: E402
from analyst.data.catalog import DataCatalog  # noqa: E402
from analyst.data.loader import CSVValidationError, LoadedTable, load_csv  # noqa: E402
from analyst.llm.base import LLMError  # noqa: E402
from analyst.llm.factory import DEFAULT_MODELS, KEY_ENV, make_provider  # noqa: E402
from analyst.observability import setup_logging  # noqa: E402
from analyst.report import to_html, to_markdown  # noqa: E402
from app.render import render_turn  # noqa: E402

SAMPLES = ROOT / "data" / "samples"
PROVIDER_LABELS = {
    "anthropic": "Anthropic Claude",
    "ollama": "Ollama (local, free)",
    "openai": "OpenAI",
    "groq": "Groq",
}
EXAMPLES = [
    "Which region generated the highest revenue?",
    "Show monthly sales trends.",
    "Which products are underperforming?",
    "What are the top five customers?",
    "Detect anomalies in the dataset.",
    "Forecast revenue for the next 6 months.",
]

settings = get_settings()
setup_logging(settings.log_dir, settings.log_level)
st.set_page_config(page_title="AI Data Analyst", page_icon=":material/analytics:", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      [data-testid="stMetricValue"] {font-size: 1.6rem;}
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {line-height: 1.35;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----- auth --------------------------------------------------------------------------------------------
def require_login() -> None:
    if not settings.app_password or st.session_state.get("authed"):
        return
    st.title("AI Data Analyst")
    with st.form("login"):
        pw = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in"):
            if check_password(pw, settings.app_password):
                st.session_state.authed = True
                st.rerun()
            st.error("Wrong password.")
    st.stop()


require_login()


# ----- session state ---------------------------------------------------------------------------------
def state():
    ss = st.session_state
    if "catalog" not in ss:
        ss.catalog = DataCatalog(max_result_rows=settings.max_result_rows, query_timeout_s=settings.query_timeout_s)
        ss.loaded_files = set()
        ss.agent = None
        ss.provider_sig = None
        ss.load_messages = []
    return ss


ss = state()
catalog: DataCatalog = ss.catalog


def add_table(table: LoadedTable) -> None:
    catalog.add_table(table)
    ss.dashboards = {}


def load_samples() -> None:
    for path in sorted(SAMPLES.glob("*.csv")):
        if path.stem in catalog.table_names:
            continue
        add_table(load_csv(path.read_bytes(), path.name, existing_tables=set(catalog.table_names)))
    ss.load_messages = [("success", "Loaded the sample retail dataset (sales, customers, products).")]


# ----- sidebar -------------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## :material/analytics: AI Data Analyst")
    st.caption("Upload CSVs, ask questions in plain English, get answers with SQL, charts and reasoning.")

    st.markdown("#### 1 · Data")
    uploads = st.file_uploader("Upload CSV files", type=["csv", "tsv", "txt"], accept_multiple_files=True,
                               label_visibility="collapsed")
    for up in uploads or []:
        sig = (up.name, up.size)
        if sig in ss.loaded_files:
            continue
        ss.loaded_files.add(sig)
        try:
            table = load_csv(up.getvalue(), up.name, max_bytes=settings.max_upload_mb * 1024 * 1024,
                             existing_tables=set(catalog.table_names))
            add_table(table)
            msg = f"Loaded **{table.name}** ({len(table.df):,} rows x {table.df.shape[1]} cols)."
            ss.load_messages.append(("success", msg))
            ss.load_messages.extend(("warning", f"{table.name}: {w}") for w in table.warnings)
        except CSVValidationError as exc:
            ss.load_messages.append(("error", str(exc)))
    if st.button("Load sample dataset", width="stretch", disabled=all(
            p.stem in catalog.table_names for p in SAMPLES.glob("*.csv"))):
        load_samples()
        st.rerun()
    for level, msg in ss.load_messages[-6:]:
        getattr(st, level)(msg, icon={"success": ":material/check_circle:", "warning": ":material/warning:",
                                       "error": ":material/error:"}[level])

    for info in catalog.tables:
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"`{info.name}`  \n<small>{info.rows:,} rows · {info.columns} cols</small>",
                    unsafe_allow_html=True)
        if c2.button("", icon=":material/close:", key=f"rm-{info.name}", help=f"Remove {info.name}"):
            catalog.remove_table(info.name)
            ss.loaded_files = {s for s in ss.loaded_files if not s[0].startswith(info.source_filename)}
            ss.dashboards = {}
            st.rerun()

    st.markdown("#### 2 · Model")
    providers = list(PROVIDER_LABELS)
    default_provider = settings.llm_provider if settings.llm_provider in providers else "anthropic"
    provider = st.selectbox("Provider", providers, index=providers.index(default_provider),
                            format_func=PROVIDER_LABELS.get)
    default_model = {
        "anthropic": settings.anthropic_model,
        "openai": settings.openai_model,
        "ollama": os.getenv("OLLAMA_MODEL", DEFAULT_MODELS["ollama"]),
    }.get(provider, DEFAULT_MODELS[provider])
    model = st.text_input("Model", value=default_model, key=f"model-{provider}")
    env_key = KEY_ENV.get(provider)
    api_key = None
    if env_key and not os.getenv(env_key):
        api_key = st.text_input(f"API key ({env_key})", type="password", key=f"key-{provider}",
                                help="Used only in this browser session; never stored or logged.")
    elif env_key:
        st.caption(f"Using {env_key} from the environment.")
    else:
        st.caption("Runs locally through Ollama: no key, no data leaves your machine.")

    sig = (provider, model, bool(api_key), hash(api_key or ""))
    if ss.provider_sig != sig:
        try:
            llm = make_provider(provider, model=model, api_key=api_key or None, settings=settings)
            if ss.agent is None:
                ss.agent = DataAnalystAgent(llm, catalog, max_steps=settings.max_agent_steps,
                                            max_rows_to_llm=settings.max_rows_to_llm)
            else:
                ss.agent.set_provider(llm)
            ss.provider_sig = sig
            ss.provider_error = None
        except LLMError as exc:
            ss.provider_error = exc.user_message
    if ss.get("provider_error"):
        st.warning(ss.provider_error)

    agent: DataAnalystAgent | None = ss.agent
    st.markdown("#### 3 · Session")
    if agent and agent.turns:
        tokens = sum(t.trace.usage.total for t in agent.turns)
        m1, m2 = st.columns(2)
        m1.metric("Questions", len(agent.turns))
        m2.metric("Tokens", f"{tokens / 1000:.1f}K")
        st.caption(f"SQL cache hits: {catalog.cache_hits} · memory: {len(agent.history)} messages")
        d1, d2 = st.columns(2)
        d1.download_button("Report .md", to_markdown(agent.turns, catalog.tables).encode("utf-8"),
                           file_name="analysis_report.md", mime="text/markdown", width="stretch")
        d2.download_button("Report .html", to_html(agent.turns, catalog.tables).encode("utf-8"),
                           file_name="analysis_report.html", mime="text/html", width="stretch")
        if st.button("Clear conversation", width="stretch"):
            agent.reset()
            st.rerun()
    else:
        st.caption("Ask a question to start. Reports can be exported here.")


# ----- main area -----------------------------------------------------------------------------------------
st.title("AI Data Analyst")
if catalog.is_empty():
    st.info("Upload one or more CSV files in the sidebar, or start with the sample retail dataset.")
    if st.button("Load sample dataset", type="primary", key="empty-load"):
        load_samples()
        st.rerun()
    st.stop()

tab_ask, tab_dash, tab_quality, tab_data = st.tabs([":material/chat: Ask", ":material/dashboard: Dashboard",
                                                    ":material/health_and_safety: Data quality", ":material/table_view: Data"])


def run_question(question: str) -> None:
    """Run one question with live progress (steps + streamed answer), then render the full result."""
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        status = st.status("Thinking…", expanded=True)
        answer_box = st.empty()
        buf: list[str] = []

        def on_event(ev: AgentEvent) -> None:
            if ev.kind == "llm_start":
                if buf and "".join(buf).strip():
                    status.markdown(f"_{''.join(buf).strip()[:300]}_")
                buf.clear()
                answer_box.empty()
            elif ev.kind == "text":
                buf.append(ev.data["text"])
                answer_box.markdown("".join(buf) + "▌")
            elif ev.kind == "thinking":
                status.update(label="Thinking…")
            elif ev.kind == "tool_start":
                purpose = ev.data.get("purpose") or ev.data["tool"]
                status.update(label=f"{purpose[:80]}")
                status.markdown(f":blue[:material/progress_activity:] `{ev.data['tool']}` - {purpose}")
            elif ev.kind == "tool_end":
                icon = ":green[:material/check_circle:]" if ev.data["ok"] else ":orange[:material/warning:]"
                status.markdown(f"{icon} {ev.data['summary']} · {ev.data['duration_ms']:.0f} ms")

        turn = agent.ask(question, on_event=on_event)
        answer_box.empty()
        status.update(label=f"Done in {turn.trace.duration_ms / 1000:.1f}s · {len(turn.steps)} steps",
                      state="error" if turn.error else "complete", expanded=False)
        render_turn(turn, key=f"turn-{len(agent.turns)}")


with tab_ask:
    if agent is None:
        st.warning("Configure a model in the sidebar to start asking questions. "
                   "The Dashboard, Data quality and Data tabs work without one.")
    else:
        for i, turn in enumerate(agent.turns):
            with st.chat_message("user"):
                st.markdown(turn.question)
            with st.chat_message("assistant"):
                render_turn(turn, key=f"turn-{i}")

        picked = None
        if not agent.turns:
            st.markdown("**Try asking**")
            cols = st.columns(3)
            for i, q in enumerate(EXAMPLES):
                if cols[i % 3].button(q, key=f"ex-{i}", width="stretch"):
                    picked = q
        question = st.chat_input("Ask a question about your data…")
        question = question or picked
        if question:
            run_question(question)
            st.rerun()  # re-render from history so follow-ups keep a consistent layout

names = catalog.table_names
largest = names.index(max(names, key=lambda n: next(t.rows for t in catalog.tables if t.name == n)))

with tab_dash:
    table = st.selectbox("Table", names, index=largest, key="dash-table")
    cache = ss.setdefault("dashboards", {})
    key = (table, catalog.version)
    if key not in cache:
        with st.spinner("Building dashboard…"):
            cache[key] = build_dashboard(catalog.frame(table), table)
    dash = cache[key]
    cols = st.columns(len(dash.kpis))
    for col, k in zip(cols, dash.kpis, strict=True):
        col.metric(k.label, k.value, k.delta, help=k.help)
    with st.container(border=True):
        st.markdown("**Automatic insights**")
        for line in dash.insights:
            st.markdown(f"- {line}")
    st.caption(f"Detected roles · date: `{dash.roles.date}` · measures: {', '.join(dash.roles.measures[:4]) or '-'}"
               f" · dimensions: {', '.join(dash.roles.dimensions[:4]) or '-'}")
    grid = st.columns(2)
    for i, fig in enumerate(dash.charts):
        with grid[i % 2]:
            st.plotly_chart(fig, width="stretch", key=f"dash-{table}-{i}", config={"displaylogo": False})

with tab_quality:
    table = st.selectbox("Table", names, index=largest, key="dq-table")
    rep = assess_quality(catalog.frame(table), table)
    c1, c2, c3 = st.columns(3)
    c1.metric("Quality score", f"{rep.score}/100")
    c2.metric("Issues", len(rep.issues))
    c3.metric("Rows · columns", f"{rep.rows:,} · {rep.columns}")
    if rep.issues:
        st.dataframe([vars(i) for i in rep.issues], width="stretch", hide_index=True)
        st.caption("Safe fixes remove exact duplicates and unify labels that differ only by case or spacing. "
                   "Outliers and negative values are reported, not changed: whether they are errors is a "
                   "business decision.")
        if st.button("Apply safe fixes", type="primary"):
            fixed, notes = apply_safe_fixes(catalog.frame(table))
            info = next(t for t in catalog.tables if t.name == table)
            add_table(LoadedTable(name=table, df=fixed, source_filename=info.source_filename,
                                  warnings=info.warnings + notes))
            ss.load_messages.append(("success", f"{table}: " + (" ".join(notes) or "nothing to fix.")))
            st.rerun()
    else:
        st.success("No issues found.")
    with st.expander("Column profile"):
        st.dataframe(rep.column_stats, width="stretch", hide_index=True)

with tab_data:
    rels = catalog.relationships()
    if rels:
        st.markdown("**Detected relationships:** " + " · ".join(f"`{r}`" for r in rels))
    for info in catalog.tables:
        with st.expander(f"{info.name} · {info.rows:,} rows · {info.columns} columns (from {info.source_filename})",
                         expanded=len(catalog.tables) == 1):
            if info.warnings:
                st.caption("Load notes: " + " ".join(info.warnings))
            st.dataframe(catalog.frame(info.name).head(200), width="stretch", hide_index=True)
