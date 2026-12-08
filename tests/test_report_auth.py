from analyst.agent.core import DataAnalystAgent
from analyst.auth import check_password
from analyst.llm.fake import ScriptedProvider
from analyst.report import to_html, to_markdown


def test_reports_include_question_answer_sql_and_chart(catalog):
    provider = ScriptedProvider([
        [("create_chart", {"sql": "SELECT region, SUM(revenue) AS rev FROM sales GROUP BY 1 ORDER BY 2 DESC",
                           "chart_type": "bar", "x": "region", "y": "rev", "title": "Revenue by region",
                           "purpose": "compare"})],
        "West leads.\n\n**Reasoning:**\n- grouped by region",
    ])
    agent = DataAnalystAgent(provider, catalog)
    agent.ask("Revenue by region?")
    md_text = to_markdown(agent.turns, catalog.tables)
    assert "Revenue by region?" in md_text and "```sql" in md_text and "grouped by region" in md_text
    html_text = to_html(agent.turns, catalog.tables)
    assert html_text.startswith("<!DOCTYPE html>") and "plotly" in html_text.lower() and "West leads" in html_text


def test_password_gate():
    assert check_password("anything", None)
    assert check_password("s3cret", "s3cret")
    assert not check_password("wrong", "s3cret")
