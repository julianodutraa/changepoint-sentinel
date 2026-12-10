"""Tests for reading a real metric: every format, and every way it can be wrong."""

import json

import numpy as np
import pytest

from sentinel.ingest import FORMATS, IngestError, Metric, load_metric


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_csv_header_and_named_column(tmp_path):
    path = write(tmp_path, "m.csv", "minute,p95,requests\n0,10.5,3\n1,11.0,4\n2,9.5,5\n")
    m = load_metric(path, column="p95")
    assert isinstance(m, Metric)
    assert m.field == "p95"
    assert np.allclose(m.values, [10.5, 11.0, 9.5])


def test_csv_without_header_uses_the_only_column(tmp_path):
    path = write(tmp_path, "m.csv", "1\n2\n3\n")
    m = load_metric(path)
    assert np.allclose(m.values, [1.0, 2.0, 3.0])
    assert m.field is None


def test_csv_without_header_and_several_columns_uses_index(tmp_path):
    path = write(tmp_path, "m.csv", "0,10\n1,11\n2,12\n")
    m = load_metric(path, column="1")
    assert np.allclose(m.values, [10.0, 11.0, 12.0])


def test_csv_column_index_out_of_range(tmp_path):
    path = write(tmp_path, "m.csv", "a,b\n1,2\n")
    with pytest.raises(IngestError, match="column index 5 out of range"):
        load_metric(path, column="5")


def test_csv_unknown_column_lists_the_headers(tmp_path):
    path = write(tmp_path, "m.csv", "a,b\n1,2\n")
    with pytest.raises(IngestError, match="no column 'p95'.*'a', 'b'"):
        load_metric(path, column="p95")


def test_csv_several_columns_and_no_choice_is_an_error(tmp_path):
    path = write(tmp_path, "m.csv", "a,b\n1,2\n")
    with pytest.raises(IngestError, match="no obvious value column"):
        load_metric(path)


def test_csv_finds_a_conventional_value_column(tmp_path):
    path = write(tmp_path, "m.csv", "ts,value\n1,7\n2,8\n")
    assert np.allclose(load_metric(path).values, [7.0, 8.0])


def test_tsv_and_semicolon_delimiters(tmp_path):
    tsv = write(tmp_path, "m.tsv", "t\tv\n1\t5\n2\t6\n")
    assert np.allclose(load_metric(tsv, column="v").values, [5.0, 6.0])
    semi = write(tmp_path, "m.csv", "t;v\n1;5\n2;6\n")
    assert np.allclose(load_metric(semi, column="v").values, [5.0, 6.0])


def test_blank_rows_are_skipped_and_counted(tmp_path):
    path = write(tmp_path, "m.csv", "v\n1\n\n2\n\n3\n")
    m = load_metric(path)
    assert np.allclose(m.values, [1.0, 2.0, 3.0])
    assert m.skipped_rows == 2


def test_json_array_of_numbers(tmp_path):
    path = write(tmp_path, "m.json", json.dumps([1.5, 2.5, 3.5]))
    assert np.allclose(load_metric(path).values, [1.5, 2.5, 3.5])


def test_json_object_with_values_key(tmp_path):
    path = write(tmp_path, "m.json", json.dumps({"series": "lag", "values": [1, 2, 3]}))
    m = load_metric(path)
    assert m.field == "values"
    assert np.allclose(m.values, [1.0, 2.0, 3.0])


def test_json_array_of_objects_needs_a_key(tmp_path):
    path = write(tmp_path, "m.json", json.dumps([{"t": 0, "lag": 4}, {"t": 1, "lag": 5}]))
    m = load_metric(path, column="lag")
    assert np.allclose(m.values, [4.0, 5.0])
    with pytest.raises(IngestError, match="no field 'nope'"):
        load_metric(path, column="nope")


def test_json_that_is_not_a_series(tmp_path):
    path = write(tmp_path, "m.json", json.dumps({"values": "oops"}))
    with pytest.raises(IngestError, match="expected a list of numbers"):
        load_metric(path)


def test_json_syntax_error_names_the_line(tmp_path):
    path = write(tmp_path, "m.json", "[1, 2,\n3\n")
    with pytest.raises(IngestError, match="invalid JSON at line"):
        load_metric(path)


def test_jsonl_one_object_per_line(tmp_path):
    path = write(tmp_path, "m.jsonl", '{"y": 1}\n{"y": 2}\n\n{"y": 3}\n')
    assert np.allclose(load_metric(path, column="y").values, [1.0, 2.0, 3.0])


def test_plain_text_one_value_per_line(tmp_path):
    path = write(tmp_path, "m.txt", "1.0\n2.0\n3.0\n")
    assert np.allclose(load_metric(path).values, [1.0, 2.0, 3.0])


def test_non_numeric_cell_reports_the_row(tmp_path):
    path = write(tmp_path, "m.csv", "v\n1\nn/a\n3\n")
    with pytest.raises(IngestError, match="row 3: column 0 is 'n/a'"):
        load_metric(path)


def test_non_finite_values_are_rejected_with_their_rows(tmp_path):
    path = write(tmp_path, "m.csv", "v\n1\nNaN\n3\ninf\n")
    with pytest.raises(IngestError) as info:
        load_metric(path)
    message = str(info.value)
    assert "2 non-finite value(s) at row(s) 3, 5" in message


def test_empty_file_is_an_error(tmp_path):
    path = write(tmp_path, "m.csv", "\n\n")
    with pytest.raises(IngestError, match="no data"):
        load_metric(path)


def test_missing_file_is_an_error(tmp_path):
    with pytest.raises(IngestError, match="cannot read"):
        load_metric(tmp_path / "nope.csv")


def test_unknown_format_is_rejected(tmp_path):
    with pytest.raises(IngestError, match="unknown format 'xlsx'"):
        load_metric(write(tmp_path, "m.csv", "1\n"), fmt="xlsx")
    assert "xlsx" not in FORMATS


def test_explicit_format_overrides_the_suffix(tmp_path):
    path = write(tmp_path, "metric.dat", "1\n2\n3\n")
    assert np.allclose(load_metric(path, fmt="text").values, [1.0, 2.0, 3.0])


def test_stdin_is_read_when_the_path_is_a_dash(tmp_path, monkeypatch):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("4\n5\n6\n"))
    m = load_metric("-")
    assert m.source == "<stdin>"
    assert np.allclose(m.values, [4.0, 5.0, 6.0])


def test_sha256_follows_the_values_not_the_formatting(tmp_path):
    a = load_metric(write(tmp_path, "a.csv", "1\n2\n3\n"))
    b = load_metric(write(tmp_path, "b.json", "[1.0, 2.0, 3.0]"))
    assert a.sha256 == b.sha256
    c = load_metric(write(tmp_path, "c.json", "[1.0, 2.0, 4.0]"))
    assert a.sha256 != c.sha256
    assert len(a.sha256) == 64
