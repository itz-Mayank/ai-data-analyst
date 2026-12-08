from analyst.agent.tools import ToolBox


def test_specs_are_valid_json_schema_objects(catalog):
    box = ToolBox(catalog)
    names = {s.name for s in box.specs}
    assert names == {"run_sql", "create_chart", "describe_table", "detect_anomalies", "forecast", "check_data_quality"}
    for s in box.specs:
        assert s.parameters["type"] == "object"
        assert "purpose" in s.parameters["required"]


def test_run_sql_returns_text_and_artifacts(catalog):
    out = ToolBox(catalog).execute("run_sql", {
        "sql": "SELECT region, SUM(revenue) AS rev FROM sales GROUP BY 1 ORDER BY 2 DESC", "purpose": "test"})
    assert not out.is_error
    assert out.content.splitlines()[1] == "region,rev"
    assert "West" in out.content.splitlines()[2]
    kinds = [a.kind for a in out.artifacts]
    assert kinds == ["code", "table"]


def test_errors_are_returned_not_raised(catalog):
    box = ToolBox(catalog)
    assert box.execute("run_sql", {"sql": "DROP TABLE sales", "purpose": "x"}).is_error
    assert box.execute("run_sql", {"purpose": "x"}).is_error  # missing sql
    assert box.execute("nope", {}).is_error
    bad = box.execute("create_chart", {"sql": "SELECT 1 AS a", "chart_type": "bar", "x": "a", "y": "zzz",
                                       "title": "t", "purpose": "x"})
    assert bad.is_error and "not in the query result" in bad.content


def test_argument_validation_enums_and_ranges(catalog):
    box = ToolBox(catalog)
    out = box.execute("detect_anomalies", {"mode": "weird", "purpose": "x"})
    assert out.is_error and "must be one of" in out.content
    out = box.execute("forecast", {"table": "sales", "date_column": "order_date", "value_column": "revenue",
                                   "periods": 99, "purpose": "x"})
    assert out.is_error and "<= 36" in out.content
    # numeric strings are coerced
    out = box.execute("forecast", {"table": "sales", "date_column": "order_date", "value_column": "revenue",
                                   "periods": "3", "freq": "MS", "purpose": "x"})
    assert not out.is_error


def test_chart_anomaly_forecast_quality_tools(catalog):
    box = ToolBox(catalog)
    chart = box.execute("create_chart", {
        "sql": "SELECT date_trunc('month', order_date) AS month, SUM(revenue) AS revenue FROM sales GROUP BY 1 ORDER BY 1",
        "chart_type": "line", "x": "month", "y": "revenue", "title": "Monthly revenue", "purpose": "trend"})
    assert not chart.is_error and any(a.kind == "chart" for a in chart.artifacts)

    anomalies = box.execute("detect_anomalies", {"table": "sales", "mode": "timeseries", "date_column": "order_date",
                                                 "value_column": "revenue", "freq": "W", "purpose": "x"})
    assert not anomalies.is_error and "2025-07-20" in anomalies.content

    via_sql = box.execute("detect_anomalies", {
        "sql": "SELECT s.quantity, p.category FROM sales s JOIN products p USING (product_id)",
        "mode": "point", "value_column": "quantity", "group_by": "category", "purpose": "x"})
    assert not via_sql.is_error and "615" in via_sql.content

    quality = box.execute("check_data_quality", {"table": "sales", "purpose": "x"})
    assert "score" in quality.content and "duplicate" in quality.content


def test_large_results_are_truncated_for_the_llm(catalog):
    out = ToolBox(catalog, max_rows_to_llm=10).execute("run_sql", {"sql": "SELECT * FROM sales", "purpose": "x"})
    assert "more rows not shown" in out.content
    assert len(out.content) <= 12_100
