import pandas as pd
import pytest

from analyst.data.catalog import DataCatalog, QueryError
from analyst.data.loader import LoadedTable
from analyst.data.sql_guard import UnsafeSQLError


def test_query_returns_typed_frame(catalog):
    res = catalog.query("SELECT date_trunc('month', order_date) AS m, SUM(revenue) AS rev FROM sales GROUP BY 1 ORDER BY 1")
    assert len(res.df) == 24
    assert pd.api.types.is_datetime64_any_dtype(res.df["m"])
    assert not res.truncated


def test_row_cap_and_truncation(catalog):
    res = catalog.query("SELECT * FROM sales", max_rows=100)
    assert len(res.df) == 100 and res.truncated


def test_cache_hits_and_invalidation(catalog):
    sql = "SELECT COUNT(*) AS n FROM products"
    first = catalog.query(sql)
    second = catalog.query(sql)
    assert not first.cached and second.cached
    catalog.add_table(LoadedTable("extra", pd.DataFrame({"a": [1]}), "extra.csv"))
    assert not catalog.query(sql).cached  # tables changed -> cache cleared


def test_errors_are_readable(catalog):
    with pytest.raises(QueryError, match="no_such_table|does not exist"):
        catalog.query("SELECT * FROM no_such_table")
    with pytest.raises(UnsafeSQLError):
        catalog.query("DROP TABLE sales")


def test_engine_blocks_file_access_even_if_guard_bypassed(catalog):
    import duckdb

    cur = catalog._con.cursor()
    with pytest.raises(duckdb.Error):
        cur.execute("SELECT * FROM read_csv('pyproject.toml')")
    with pytest.raises(duckdb.Error):
        cur.execute("SET enable_external_access = true")


def test_schema_text_mentions_tables_and_join_keys(catalog):
    text = catalog.schema_text()
    assert 'TABLE "sales"' in text and 'TABLE "customers"' in text
    assert '"sales".customer_id = "customers".customer_id' in text
    assert '"sales".product_id = "products".product_id' in text


def test_remove_table():
    cat = DataCatalog()
    cat.add_table(LoadedTable("t", pd.DataFrame({"a": [1, 2]}), "t.csv"))
    cat.remove_table("t")
    assert cat.is_empty()
    with pytest.raises(QueryError):
        cat.query("SELECT * FROM t")
