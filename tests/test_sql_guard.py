import pytest

from analyst.data.sql_guard import UnsafeSQLError, validate_read_only


@pytest.mark.parametrize("sql", [
    "SELECT * FROM sales",
    "  select region, sum(revenue) from sales group by 1;  ",
    "WITH t AS (SELECT 1 AS x) SELECT * FROM t",
    "SELECT 'drop table x; delete' AS note",  # keywords inside strings are fine
    'SELECT "update" FROM sales',  # quoted identifier that is a keyword
    "SELECT replace(region, 'a', 'b') FROM sales",
    "-- a comment with DROP\nSELECT 1",
])
def test_allows_read_only(sql):
    assert validate_read_only(sql)


@pytest.mark.parametrize("sql,fragment", [
    ("DROP TABLE sales", "read-only"),
    ("DELETE FROM sales", "read-only"),
    ("SELECT 1; DROP TABLE sales", "single SQL statement"),
    ("SELECT * FROM read_csv('/etc/passwd')", "read_csv"),
    ("SELECT * FROM glob('*')", "glob"),
    ("COPY sales TO 'out.csv'", "read-only"),
    ("ATTACH 'x.db'", "read-only"),
    ("WITH x AS (SELECT 1) INSERT INTO sales SELECT * FROM x", "INSERT"),
    ("PRAGMA database_list", "read-only"),
    ("", "empty"),
])
def test_blocks_unsafe(sql, fragment):
    with pytest.raises(UnsafeSQLError, match=fragment):
        validate_read_only(sql)
