"""Export the analysis session as a Markdown or a self-contained HTML report (charts stay interactive)."""

from __future__ import annotations

import html
from datetime import datetime

import markdown as md

from analyst.agent.core import AgentTurn
from analyst.data.catalog import TableInfo

_CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;background:#f9f9f9;margin:0}
main{max-width:980px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:28px;margin:0 0 4px} .muted{color:#666666}
section{background:#fff;border:1px solid rgba(11,11,11,.1);border-radius:12px;padding:20px 24px;margin:20px 0}
h2{font-size:18px;margin:0 0 12px} h3{font-size:14px;color:#666666;text-transform:uppercase;letter-spacing:.04em}
pre{background:#f4f4f4;border-radius:8px;padding:12px;overflow:auto;font-size:13px}
table{border-collapse:collapse;font-size:13px;margin:8px 0} td,th{border-bottom:1px solid #e7e7e7;padding:4px 10px;text-align:left}
th{color:#666666;font-weight:600} .err{color:#dc3c3d}
"""


def _tables_md(tables: list[TableInfo]) -> str:
    return "\n".join(f"- `{t.name}` from {t.source_filename}: {t.rows:,} rows x {t.columns} columns" for t in tables)


def to_markdown(turns: list[AgentTurn], tables: list[TableInfo], title: str = "AI Data Analyst report") -> str:
    out = [f"# {title}", f"_Generated {datetime.now():%Y-%m-%d %H:%M}_", "", "## Data", _tables_md(tables), ""]
    for i, t in enumerate(turns, 1):
        out.append(f"## {i}. {t.question}")
        if t.error:
            out.append(f"> Error: {t.error}")
            continue
        out.append(t.answer)
        for a in t.artifacts:
            if a.kind == "table":
                out.append(f"\n**{a.title}**\n\n{a.payload.head(20).to_markdown(index=False)}")
        if t.sql_queries:
            out.append("\n**SQL**\n")
            out.extend(f"```sql\n{q}\n```" for q in t.sql_queries)
        if t.reasoning:
            out.append(f"\n**Reasoning**\n\n{t.reasoning}")
        out.append("")
    return "\n".join(out)


def to_html(turns: list[AgentTurn], tables: list[TableInfo], title: str = "AI Data Analyst report") -> str:
    parts = [f"<h1>{html.escape(title)}</h1>",
             f"<p class='muted'>Generated {datetime.now():%Y-%m-%d %H:%M}</p>",
             "<section><h2>Data</h2>" + md.markdown(_tables_md(tables)) + "</section>"]
    plotly_loaded = False
    for i, t in enumerate(turns, 1):
        body = [f"<h2>{i}. {html.escape(t.question)}</h2>"]
        if t.error:
            body.append(f"<p class='err'>Error: {html.escape(t.error)}</p>")
        else:
            body.append(md.markdown(t.answer, extensions=["fenced_code", "tables"]))
            for a in t.artifacts:
                if a.kind == "chart":
                    body.append(a.payload.to_html(full_html=False, include_plotlyjs="cdn" if not plotly_loaded else False,
                                                  config={"displaylogo": False}))
                    plotly_loaded = True
                elif a.kind == "table":
                    body.append(f"<h3>{html.escape(a.title)}</h3>" + a.payload.head(20).to_html(index=False, border=0))
            for q in t.sql_queries:
                body.append(f"<h3>SQL</h3><pre>{html.escape(q)}</pre>")
            if t.reasoning:
                body.append("<h3>Reasoning</h3>" + md.markdown(t.reasoning))
        parts.append("<section>" + "".join(body) + "</section>")
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{_CSS}</style></head>"
            f"<body><main>{''.join(parts)}</main></body></html>")
