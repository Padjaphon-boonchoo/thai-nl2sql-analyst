"""Unit tests for AST-based SQL safety guardrails."""

from __future__ import annotations

import pytest

from thai_nl2sql_analyst.guardrails import SQLSecurityError, validate_and_normalize_sql

ALLOWED = frozenset({"provinces", "tourism_monthly", "economic_indicators"})


def test_allows_select_and_applies_default_limit() -> None:
    res = validate_and_normalize_sql(
        "SELECT name_en, region FROM provinces ORDER BY name_en",
        max_rows=200,
        allowed_tables=ALLOWED,
    )
    assert "SELECT" in res.sql
    assert "LIMIT 200" in res.sql
    assert res.tables_referenced == ("provinces",)
    assert res.limit_applied == 200


def test_caps_excessive_limit_and_preserves_smaller_limit() -> None:
    capped = validate_and_normalize_sql("SELECT * FROM provinces LIMIT 9999", max_rows=200, allowed_tables=ALLOWED)
    assert capped.limit_applied == 200
    assert "LIMIT 200" in capped.sql

    small = validate_and_normalize_sql("SELECT * FROM provinces LIMIT 5", max_rows=200, allowed_tables=ALLOWED)
    assert small.limit_applied == 5
    assert "LIMIT 5" in small.sql


def test_allows_cte_and_strips_markdown_fences() -> None:
    raw = """```sql
    WITH yearly AS (
        SELECT province_id, SUM(tourism_revenue_m_thb) AS rev
        FROM tourism_monthly
        GROUP BY province_id
    )
    SELECT p.name_en, y.rev
    FROM yearly y
    JOIN provinces p ON y.province_id = p.province_id
    ```"""
    res = validate_and_normalize_sql(raw, max_rows=50, allowed_tables=ALLOWED)
    assert set(res.tables_referenced) == {"tourism_monthly", "provinces"}
    assert res.limit_applied == 50


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "",
        "   ",
        "DROP TABLE provinces",
        "DELETE FROM tourism_monthly WHERE year = 2022",
        "INSERT INTO provinces VALUES (99, 'a', 'b', 'North', 1, 1.0)",
        "UPDATE provinces SET population = 0",
        "ALTER TABLE provinces ADD COLUMN x INT",
        "CREATE TABLE evil (id INT)",
        "PRAGMA database_list",
        "COPY provinces TO '/tmp/out.csv'",
        "SELECT * FROM provinces; DROP TABLE provinces;",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_parquet('secret.parquet')",
        "SELECT getenv('GEMINI_API_KEY')",
        "SELECT * FROM secret_table",
        "NOT VALID SQL ???",
    ],
)
def test_blocks_unsafe_or_invalid_sql(malicious_sql: str) -> None:
    with pytest.raises(SQLSecurityError):
        validate_and_normalize_sql(malicious_sql, max_rows=200, allowed_tables=ALLOWED)
