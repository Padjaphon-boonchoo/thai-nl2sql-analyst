"""Regression tests: LLM outages, DoS limits, and function allowlist probes."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from thai_nl2sql_analyst.agent import AnalysisExecutionError, AnalystService
from thai_nl2sql_analyst.api import create_app
from thai_nl2sql_analyst.config import Settings
from thai_nl2sql_analyst.db import (
    DatabaseExecutionError,
    QueryResult,
    QueryTimeoutError,
    TableSchema,
    execute_readonly,
)
from thai_nl2sql_analyst.guardrails import SQLSecurityError, ValidatedSQL, validate_and_normalize_sql
from thai_nl2sql_analyst.llm import GeminiSQLGenerator, HeuristicFallbackGenerator, SQLProposal
from thai_nl2sql_analyst.seed import build_database

ALLOWED = frozenset({"provinces", "tourism_monthly", "economic_indicators"})


class _FailingModels:
    def generate_content(self, **kwargs):
        raise errors.ServerError(503, {"error": {"code": 503, "message": "model overloaded", "status": "UNAVAILABLE"}})


class _FailingClient:
    models = _FailingModels()


def _broken_gemini() -> GeminiSQLGenerator:
    generator = GeminiSQLGenerator(api_key="test-key")
    generator._client = _FailingClient()  # type: ignore[assignment]
    return generator


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return build_database(tmp_path / "warehouse.duckdb")


def test_gemini_api_error_falls_back_to_heuristic(db: Path) -> None:
    service = AnalystService(Settings(db_path=db), generator=_broken_gemini())
    res = service.ask("จังหวัดไหนมีรายได้ท่องเที่ยวรวมปี 2025 สูงที่สุด")
    assert res.mode == "fallback"
    assert "Gemini unavailable" in res.rationale
    assert res.result.rows[0]["name_en"] == "Bangkok"
    assert res.answer  # heuristic summary instead of a crash


def test_gemini_summary_error_uses_heuristic_summary(db: Path) -> None:
    class SQLOkSummaryBroken(HeuristicFallbackGenerator):
        def summarize_answer(self, question: str, sql: str, result: QueryResult) -> str:
            return _broken_gemini().summarize_answer(question, sql, result)

    res = AnalystService(Settings(db_path=db), generator=SQLOkSummaryBroken()).ask("Top provinces by revenue in 2025")
    assert res.answer.startswith("พบข้อมูลทั้งหมด")


def test_api_returns_200_not_500_when_gemini_is_down(db: Path) -> None:
    app = create_app(Settings(db_path=db))
    app.state.service._generator = _broken_gemini()
    with TestClient(app) as client:
        resp = client.post("/query", json={"question": "Top provinces by revenue in 2025"})
    assert resp.status_code == 200
    assert resp.json()["mode"] == "fallback"


@pytest.mark.parametrize(
    "probe",
    [
        "SELECT LIST_SUM(RANGE(0, 10000000000))",
        "SELECT * FROM range(1000000000)",
        "SELECT * FROM generate_series(1, 1000000000)",
        "SELECT unnest(range(10))",
        "SELECT * FROM query_table('secret')",
        "SELECT (SELECT COUNT(*) FROM query_table('secret'))",
        "SELECT * FROM query('SELECT 1')",
        "SELECT * FROM parquet_metadata('x')",
        "SELECT * FROM parquet_schema('x')",
        "SELECT * FROM glob('*')",
        "SELECT * FROM duckdb_tables()",
        "SELECT repeat('x', 1000000000)",
        "SELECT current_setting('memory_limit')",
        "SELECT COUNT(*) FROM provinces a, provinces b, provinces c, provinces d",
        "SELECT COUNT(*) FROM provinces CROSS JOIN tourism_monthly",
        "SELECT COUNT(*) FROM provinces a JOIN provinces b ON TRUE",
        "SELECT COUNT(*) FROM provinces NATURAL JOIN tourism_monthly",
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT COUNT(*) FROM r",
    ],
)
def test_blocks_dos_and_catalog_probes(probe: str) -> None:
    with pytest.raises(SQLSecurityError):
        validate_and_normalize_sql(probe, allowed_tables=ALLOWED)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT p.region, ROUND(AVG(t.hotel_occupancy_pct), 1) AS occ FROM tourism_monthly t "
        "JOIN provinces p ON t.province_id = p.province_id WHERE t.year = 2025 AND t.month <= 6 GROUP BY p.region",
        "SELECT name_en, RANK() OVER (ORDER BY population DESC) AS r, COALESCE(area_km2, 0) FROM provinces",
        "SELECT year, SUM(gpp_m_thb) FILTER (WHERE year > 2022), CAST(year AS VARCHAR) FROM economic_indicators "
        "GROUP BY year",
        "SELECT p.name_en FROM provinces p JOIN economic_indicators e USING (province_id) WHERE p.name_en ILIKE 'b%'",
    ],
)
def test_allowlist_keeps_normal_analytics(sql: str) -> None:
    validate_and_normalize_sql(sql, allowed_tables=ALLOWED)


def test_long_query_is_interrupted(db: Path) -> None:
    slow = ValidatedSQL(
        sql="SELECT COUNT(*) FROM tourism_monthly a JOIN tourism_monthly b ON a.year <= b.year "
        "JOIN tourism_monthly c ON b.year <= c.year JOIN tourism_monthly d ON c.year <= d.year",
        tables_referenced=("tourism_monthly",),
        limit_applied=1,
    )
    with pytest.raises(QueryTimeoutError):
        execute_readonly(db, slow, timeout_s=0.3)


def test_connection_has_no_file_access(db: Path) -> None:
    sneaky = ValidatedSQL(sql="SELECT * FROM read_csv('/etc/passwd')", tables_referenced=(), limit_applied=1)
    with pytest.raises(DatabaseExecutionError):
        execute_readonly(db, sneaky)


def test_service_stops_on_timeout_without_retrying(db: Path) -> None:
    class SlowGenerator:
        calls = 0

        def generate_sql(self, question: str, schemas: list[TableSchema], *, previous_error=None) -> SQLProposal:
            self.calls += 1
            return SQLProposal(
                sql="SELECT COUNT(*) FROM tourism_monthly a JOIN tourism_monthly b ON a.year <= b.year "
                "JOIN tourism_monthly c ON b.year <= c.year JOIN tourism_monthly d ON c.year <= d.year",
                chart_type="table",
                rationale="slow",
                mode="test",
            )

        def summarize_answer(self, question: str, sql: str, result: QueryResult) -> str:
            return ""

    generator = SlowGenerator()
    service = AnalystService(Settings(db_path=db, query_timeout_s=0.3), generator=generator)
    with pytest.raises(AnalysisExecutionError, match="time limit"):
        service.ask("slow question")
    assert generator.calls == 1
