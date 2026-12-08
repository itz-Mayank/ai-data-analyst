import pandas as pd
import pytest

from analyst.analytics.anomalies import (
    detect_point_anomalies,
    detect_timeseries_anomalies,
    robust_z,
    scan_numeric_columns,
)
from analyst.analytics.charts import ChartError, ChartSpec, build_chart
from analyst.analytics.dashboard import build_dashboard, infer_roles
from analyst.analytics.forecast import forecast_series
from analyst.analytics.quality import apply_safe_fixes, assess_quality

# ----- anomalies ---------------------------------------------------------------------------------------


def test_robust_z_ignores_the_outlier_it_scores():
    s = pd.Series([10, 11, 9, 10, 12, 10, 1000])
    z = robust_z(s)
    assert z.iloc[-1] > 100 and z.iloc[:-1].abs().max() < 3


def test_timeseries_spike_found_with_reason(small_df):
    rep = detect_timeseries_anomalies(small_df, "day", "sales", freq="D")
    assert pd.Timestamp("2024-03-01") in set(rep.flagged["period"])
    assert "Spike" in rep.flagged["reason"].iloc[0]
    assert {"expected_low", "expected_high"} <= set(rep.baseline.columns)


def test_planted_sample_anomalies_are_detected(sample_tables):
    sales = sample_tables["sales"].df
    weekly = detect_timeseries_anomalies(sales, "order_date", "revenue", freq="W")
    periods = set(weekly.flagged["period"].dt.strftime("%Y-%m-%d"))
    assert "2025-07-20" in periods  # bulk-order spike week (2025-07-14)
    assert "2024-09-15" in periods  # outage week (2024-09-09..15)

    qty = detect_point_anomalies(sales, "quantity")
    assert sorted(qty.flagged["quantity"].tolist()) == [350, 480, 615]

    price = detect_point_anomalies(sales, "unit_price", group_by="product_id")
    assert (price.flagged["unit_price"] < 0).sum() == 2
    assert "negative" in price.flagged["reason"].iloc[0]


def test_point_anomaly_errors():
    df = pd.DataFrame({"a": ["x", "y"]})
    with pytest.raises(TypeError):
        detect_point_anomalies(df, "a")
    with pytest.raises(KeyError):
        detect_point_anomalies(df, "missing")


def test_scan_numeric_columns(sample_tables):
    out = scan_numeric_columns(sample_tables["sales"].df)
    assert {"column", "anomalies"} <= set(out.columns)
    assert "quantity" in set(out["column"])


# ----- forecast ----------------------------------------------------------------------------------------


def test_forecast_monthly_with_seasonality(sample_tables):
    res = forecast_series(sample_tables["sales"].df, "order_date", "revenue", periods=6, freq="MS")
    fut = res.frame[res.frame["kind"] == "forecast"]
    assert len(fut) == 6
    assert (fut["upper"] >= fut["forecast"]).all() and (fut["lower"] <= fut["forecast"]).all()
    assert "seasonality" in res.explanation and res.mape is not None


def test_forecast_needs_history():
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=3, freq="MS"), "v": [1, 2, 3]})
    with pytest.raises(ValueError, match="at least 6"):
        forecast_series(df, "d", "v", freq="MS")


# ----- quality -----------------------------------------------------------------------------------------


def test_quality_finds_planted_issues(sample_tables):
    rep = assess_quality(sample_tables["sales"].df, "sales")
    checks = {(i.column, i.check) for i in rep.issues}
    assert ("(all)", "duplicate rows") in checks
    assert ("region", "inconsistent labels") in checks
    assert ("discount", "missing values") in checks
    assert ("unit_price", "unexpected negatives") in checks
    assert 0 <= rep.score < 100


def test_safe_fixes_dedupe_and_unify_labels(sample_tables):
    fixed, notes = apply_safe_fixes(sample_tables["sales"].df)
    assert fixed.duplicated().sum() == 0
    assert set(fixed["region"].dropna()) == {"North", "South", "East", "West", "Central"}
    assert len(notes) == 2
    # negatives are a business decision: left untouched
    assert (fixed["unit_price"] < 0).sum() == 2


# ----- charts ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("chart_type", ["bar", "horizontal_bar", "line", "area", "pie", "scatter"])
def test_chart_types_build(chart_type):
    df = pd.DataFrame({"k": ["a", "b", "c"], "v": [3.0, 1.0, 2.0]})
    fig = build_chart(df, ChartSpec(chart_type, "k" if chart_type != "scatter" else "v", "v", title="t"))
    assert fig.layout.title.text == "t"
    assert len(fig.data) >= 1


def test_chart_validation_messages():
    df = pd.DataFrame({"k": ["a"], "v": [1]})
    with pytest.raises(ChartError, match="not in the query result"):
        build_chart(df, ChartSpec("bar", "k", "nope"))
    with pytest.raises(ChartError, match="no rows"):
        build_chart(df.iloc[0:0], ChartSpec("bar", "k", "v"))
    with pytest.raises(ChartError, match="Unknown chart_type"):
        build_chart(df, ChartSpec("radar", "k", "v"))


def test_many_series_fold_into_other():
    df = pd.DataFrame({"x": list(range(12)), "y": [1.0] * 12, "s": [f"s{i}" for i in range(12)]})
    fig = build_chart(df, ChartSpec("line", "x", "y", color="s"))
    names = {t.name for t in fig.data}
    assert len(names) <= 8 and "Other" in names


# ----- dashboard ---------------------------------------------------------------------------------------


def test_dashboard_roles_and_content(sample_tables):
    sales = sample_tables["sales"].df
    roles = infer_roles(sales)
    assert roles.date == "order_date" and roles.measures[0] == "revenue"
    assert "region" in roles.dimensions and "order_id" not in roles.dimensions
    dash = build_dashboard(sales, "sales")
    assert len(dash.kpis) >= 3 and len(dash.charts) >= 3
    assert any("West" in line for line in dash.insights)


def test_inconsistent_label_count_is_only_the_variants(sample_tables):
    rep = assess_quality(sample_tables["sales"].df, "sales")
    issue = next(i for i in rep.issues if i.check == "inconsistent labels")
    assert issue.affected_rows == 9  # the planted mis-cased region labels
