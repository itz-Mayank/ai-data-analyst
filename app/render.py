"""Rendering helpers for the Streamlit UI (kept separate from app state and control flow)."""

from __future__ import annotations

import streamlit as st

from analyst.agent.core import AgentTurn

# USD per million tokens: (input, output, cache read, cache write). Used only for the cost estimate shown.
PRICING = {
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "gpt-4o-mini": (0.15, 0.60, 0.075, 0.15),
}


def estimate_cost(turn: AgentTurn) -> float | None:
    model = turn.model.split(":", 1)[-1]
    price = PRICING.get(model)
    if not price:
        return None
    u = turn.trace.usage
    return (u.input_tokens * price[0] + u.output_tokens * price[1] + u.cache_read_tokens * price[2]
            + u.cache_write_tokens * price[3]) / 1e6


def render_turn(turn: AgentTurn, key: str) -> None:
    if turn.error:
        st.error(turn.error)
        return
    st.markdown(turn.answer)

    charts = [a for a in turn.artifacts if a.kind == "chart"]
    for i, chart in enumerate(charts):
        st.plotly_chart(chart.payload, width="stretch", key=f"{key}-chart-{i}",
                        config={"displaylogo": False})

    if turn.reasoning:
        with st.container(border=True):
            st.markdown("**How I got this**")
            st.markdown(turn.reasoning)

    tables = [a for a in turn.artifacts if a.kind == "table"]
    if tables:
        with st.expander(f"Result tables ({len(tables)})"):
            for i, t in enumerate(tables):
                st.markdown(f"**{t.title}**" + (" _(truncated)_" if t.meta.get("truncated") else ""))
                st.dataframe(t.payload, width="stretch", hide_index=True, key=f"{key}-table-{i}")
                st.download_button("Download CSV", t.payload.to_csv(index=False).encode("utf-8"),
                                   file_name=f"result_{i + 1}.csv", mime="text/csv", key=f"{key}-dl-{i}")

    if turn.sql_queries:
        with st.expander(f"SQL ({len(turn.sql_queries)} quer{'y' if len(turn.sql_queries) == 1 else 'ies'})"):
            for q in turn.sql_queries:
                st.code(q, language="sql")

    with st.expander(f"Agent steps ({len(turn.steps)})"):
        if not turn.steps:
            st.caption("Answered without tools.")
        for i, s in enumerate(turn.steps, 1):
            icon = ":green[:material/check_circle:]" if s.ok else ":orange[:material/warning:]"
            purpose = f" - {s.purpose}" if s.purpose else ""
            st.markdown(f"{icon} **{i}. `{s.tool}`**{purpose}  \n<small>{s.summary} · {s.duration_ms:.0f} ms</small>",
                        unsafe_allow_html=True)
        if turn.thinking:
            st.markdown("**Model reasoning summary**")
            st.caption(turn.thinking[:4000])

    u = turn.trace.usage
    cost = estimate_cost(turn)
    bits = [turn.model, f"{turn.trace.duration_ms / 1000:.1f}s", f"{len(turn.steps)} steps",
            f"{u.input_tokens + u.cache_read_tokens + u.cache_write_tokens:,} in / {u.output_tokens:,} out tokens"]
    if u.cache_read_tokens:
        bits.append(f"{u.cache_read_tokens:,} cached")
    if cost is not None:
        bits.append(f"~${cost:.3f}")
    st.caption(" · ".join(bits))
