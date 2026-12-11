"""Integration tests for DuckDB seeding, AnalystService retry loop, and chart generation."""

from __future__ import annotations

from pathlib import Path

import pytest

from thai_nl2sql_analyst.agent import AnalysisExecutionError, AnalystService, QuestionValidationError
from thai_nl2sql_analyst.charts import build_chart
from thai_nl2sql_analyst.config import Settings
from thai_nl2sql_analyst.db import QueryResult, TableSchema, inspect_schema
from thai_nl2sql_analyst.llm import SQLProposal
from thai_nl2sql_analyst.seed import build_database


class FlakyGenerator:
    """Test double that fails twice (security + DuckDB column error) before succeeding."""

    def __init__(self) -> None:
        self.calls: list[str | None] = []

    def generate_sql(
        self,
        question: str,
        schemas: list[TableSchema],
        *,
        previous_error: str | None = None,
    ) -> SQLProposal:
        del question, schemas
        self.calls.append(previous_error)
        if len(self.calls) == 1:
            return SQLProposal(sql="DROP TABLE provinces", chart_type="table", rationale="bad", mode="test")
        if len(self.calls) == 2:
            return SQLProposal(
                sql="SELECT nonexistent_col FROM provinces", chart_type="bar", rationale="bad col", mode="test"
            )
        return SQLProposal(
            sql="SELECT name_en, population FROM provinces ORDER BY population DESC LIMIT 3",
            chart_type="bar",
            rationale="valid",
            mode="test",
        )

    def summarize_answer(self, question: str, sql: str, result: QueryResult) -> str:
        del question, sql
        return f"Top province: {result.rows[0]['name_en']}"


class AlwaysBrokenGenerator:
    """Test double that always emits unsafe SQL."""

    def generate_sql(
        self,
        question: str,
        schemas: list[TableSchema],
        *,
        previous_error: str | None = None,
    ) -> SQLProposal:
        del question, schemas, previous_error
        return SQLProposal(sql="DELETE FROM provinces", chart_type="table", rationale="always bad", mode="test")

    def summarize_answer(self, question: str, sql: str, result: QueryResult) -> str:
        del question, sql, result
        return ""


def test_seed_and_inspect_schema(tmp_path: Path) -> None:
    db_path = build_database(tmp_path / "test.duckdb")
    schemas = inspect_schema(db_path)
    counts = {s.name: s.row_count for s in schemas}
    assert counts == {
        "economic_indicators": 48,
        "provinces": 12,
        "tourism_monthly": 576,
    }


def test_self_healing_retry_loop(tmp_path: Path) -> None:
    db_path = build_database(tmp_path / "test.duckdb")
    settings = Settings(db_path=db_path, max_retries=2)
    gen = FlakyGenerator()
    service = AnalystService(settings, generator=gen)

    response = service.ask("Top provinces by population")
    assert response.attempts == 3
    assert len(gen.calls) == 3
    assert gen.calls[0] is None
    assert "Only read-only SELECT" in (gen.calls[1] or "")
    assert "nonexistent_col" in (gen.calls[2] or "")
    assert response.result.row_count == 3
    assert response.answer == "Top province: Bangkok"


def test_raises_after_retries_exhausted(tmp_path: Path) -> None:
    db_path = build_database(tmp_path / "test.duckdb")
    settings = Settings(db_path=db_path, max_retries=1)
    service = AnalystService(settings, generator=AlwaysBrokenGenerator())

    with pytest.raises(AnalysisExecutionError):
        service.ask("Delete everything")


def test_question_validation(tmp_path: Path) -> None:
    settings = Settings(db_path=tmp_path / "test.duckdb", max_question_length=20)
    service = AnalystService(settings)

    with pytest.raises(QuestionValidationError):
        service.ask("   ")
    with pytest.raises(QuestionValidationError):
        service.ask("x" * 21)


def test_fallback_thai_query_and_charts(tmp_path: Path) -> None:
    db_path = build_database(tmp_path / "test.duckdb")
    service = AnalystService(Settings(db_path=db_path))

    bar_res = service.ask("จังหวัดไหนมีรายได้ท่องเที่ยวรวมปี 2025 สูงที่สุด")
    assert bar_res.result.rows[0]["name_en"] == "Bangkok"
    assert build_chart(bar_res.result, preferred_type=bar_res.chart_type) is not None

    line_res = service.ask("แนวโน้มนักท่องเที่ยวรายเดือนของภูเก็ตในปี 2568")
    assert line_res.chart_type == "line"
    assert line_res.result.row_count == 12
    assert build_chart(line_res.result, preferred_type=line_res.chart_type) is not None

    single_row = QueryResult(
        columns=("name_en", "val"),
        rows=[{"name_en": "Bangkok", "val": 1}],
        row_count=1,
        execution_ms=0.5,
        truncated=False,
    )
    assert build_chart(single_row, preferred_type="bar") is None
