import pandas as pd
import pytest

from analyst.data.loader import CSVValidationError, load_csv, table_name_from_filename, to_identifier


def test_basic_csv_types_are_inferred():
    raw = b"Order Date,Region,Revenue\n2024-01-05,North,\"$1,200.50\"\n2024-01-06,South,$300\n"
    t = load_csv(raw, "My Sales.csv")
    assert t.name == "my_sales"
    assert list(t.df.columns) == ["order_date", "region", "revenue"]
    assert pd.api.types.is_datetime64_any_dtype(t.df["order_date"])
    assert t.df["revenue"].tolist() == [1200.5, 300.0]
    assert any("currency" in w for w in t.warnings)


def test_semicolon_delimiter_and_latin1_encoding():
    raw = "name;city;amount\nJosé;Málaga;10\nAna;Sevilla;20\n".encode("latin-1")
    t = load_csv(raw, "people.csv")
    assert t.df.shape == (2, 3)
    assert t.df.loc[0, "name"] == "José"
    assert any("delimiter" in w for w in t.warnings)


def test_duplicate_and_missing_headers_are_repaired():
    raw = b"a,a,,b\n1,2,3,4\n"
    t = load_csv(raw, "x.csv")
    assert list(t.df.columns) == ["a", "a_2", "column_3", "b"]


def test_empty_rows_and_columns_dropped():
    raw = b"a,b,c\n1,,x\n,,\n2,,y\n"
    t = load_csv(raw, "x.csv")
    assert list(t.df.columns) == ["a", "c"]
    assert len(t.df) == 2


def test_malformed_lines_are_skipped_with_warning():
    raw = b"a,b\n1,2\n3,4,5,6\n7,8\n"
    t = load_csv(raw, "x.csv")
    assert len(t.df) == 2
    assert any("malformed" in w for w in t.warnings)


@pytest.mark.parametrize("raw,name,msg", [
    (b"", "x.csv", "empty"),
    (b"a,b\n1,2", "x.xlsx", "not a CSV"),
    (b"\x00\x01\x02binary", "x.csv", "binary"),
    (b"   \n  ", "x.csv", "whitespace"),
    (b"a,b\n", "x.csv", "header row and at least one data row"),
])
def test_invalid_files_rejected(raw, name, msg):
    with pytest.raises(CSVValidationError, match=msg):
        load_csv(raw, name)


def test_size_limit():
    with pytest.raises(CSVValidationError, match="limit"):
        load_csv(b"a\n" + b"1\n" * 100, "x.csv", max_bytes=50)


def test_ids_are_not_turned_into_dates():
    t = load_csv(b"year,code\n2021,0012\n2022,0013\n", "x.csv")
    assert not pd.api.types.is_datetime64_any_dtype(t.df["year"])


def test_identifier_helpers():
    assert to_identifier("  Total Revenue ($) ") == "total_revenue"
    assert to_identifier("2024 sales") == "col_2024_sales"
    assert table_name_from_filename("data/Sales Q1.csv", {"sales_q1"}) == "sales_q1_2"


def test_sample_data_loads_cleanly(sample_tables):
    sales = sample_tables["sales"].df
    assert len(sales) > 5000
    assert pd.api.types.is_datetime64_any_dtype(sales["order_date"])
    assert pd.api.types.is_numeric_dtype(sales["revenue"])


def test_trailing_delimiters_are_tolerated():
    t = load_csv(b"x,y\n1,2,\n3,4,\n", "x.csv")
    assert t.df.shape == (2, 2) and not any("malformed" in w for w in t.warnings)
