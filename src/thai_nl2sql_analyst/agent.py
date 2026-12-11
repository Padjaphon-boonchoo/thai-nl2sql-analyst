"""Orchestration service for NL-to-SQL validation, DuckDB execution, and self-healing retries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from thai_nl2sql_analyst.charts import ChartType, infer_chart_type
from thai_nl2sql_analyst.config import Settings
from thai_nl2sql_analyst.db import DatabaseExecutionError, QueryResult, TableSchema, execute_readonly, inspect_schema
from thai_nl2sql_analyst.guardrails import SQLSecurityError, ValidatedSQL, validate_and_normalize_sql
from thai_nl2sql_analyst.llm import GeminiSQLGenerator, HeuristicFallbackGenerator, SQLGenerator
from thai_nl2sql_analyst.seed import ensure_database


class QuestionValidationError(ValueError):
    """Raised when the natural-language question is empty or exceeds max length."""


class AnalysisExecutionError(RuntimeError):
    """Raised when SQL generation, validation, or execution fails after all retries."""


@dataclass(frozen=True)
class AnalysisResponse:
    """Complete analytical response returned to API and UI layers."""

    question: str
    sql: str
    tables_referenced: tuple[str, ...]
    chart_type: ChartType
    answer: str
    rationale: str
    mode: str
    attempts: int
    result: QueryResult


class AnalystService:
    """Coordinates schema inspection, SQL generation, guardrails, retries, and summarization."""

    def __init__(self, settings: Settings, generator: SQLGenerator | None = None) -> None:
        self._settings = settings
        if generator is not None:
            self._generator = generator
        elif settings.gemini_api_key:
            self._generator = GeminiSQLGenerator(api_key=settings.gemini_api_key, model=settings.gemini_model)
        else:
            self._generator = HeuristicFallbackGenerator()

    @property
    def db_path(self) -> Path:
        """Path to the DuckDB warehouse."""
        return self._settings.db_path

    def get_schema(self) -> list[TableSchema]:
        """Ensure the database exists and return its table metadata."""
        ensure_database(self._settings.db_path)
        return inspect_schema(self._settings.db_path)

    def ask(self, question: str) -> AnalysisResponse:
        """Answer a natural-language data question with self-healing SQL validation and execution."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise QuestionValidationError("Question must not be empty.")
        if len(cleaned_question) > self._settings.max_question_length:
            raise QuestionValidationError(
                f"Question exceeds maximum length of {self._settings.max_question_length} characters."
            )

        schemas = self.get_schema()
        allowed_tables = frozenset(t.name.lower() for t in schemas)

        last_error: str | None = None
        validated: ValidatedSQL | None = None
        query_result: QueryResult | None = None
        proposal_mode = "fallback"
        proposal_rationale = ""
        preferred_chart: ChartType = "bar"
        attempts = 0

        for attempt in range(1, self._settings.max_retries + 2):
            attempts = attempt
            try:
                proposal = self._generator.generate_sql(
                    cleaned_question,
                    schemas,
                    previous_error=last_error,
                )
                proposal_mode = proposal.mode
                proposal_rationale = proposal.rationale
                preferred_chart = proposal.chart_type
                validated = validate_and_normalize_sql(
                    proposal.sql,
                    max_rows=self._settings.max_rows,
                    allowed_tables=allowed_tables,
                )
                query_result = execute_readonly(self._settings.db_path, validated)
                break
            except (SQLSecurityError, DatabaseExecutionError, ValueError) as exc:
                last_error = str(exc)

        if validated is None or query_result is None:
            raise AnalysisExecutionError(f"Failed after {attempts} attempts: {last_error}")

        answer = self._generator.summarize_answer(cleaned_question, validated.sql, query_result)
        resolved_chart = infer_chart_type(query_result, preferred=preferred_chart)

        return AnalysisResponse(
            question=cleaned_question,
            sql=validated.sql,
            tables_referenced=validated.tables_referenced,
            chart_type=resolved_chart,
            answer=answer,
            rationale=proposal_rationale,
            mode=proposal_mode,
            attempts=attempts,
            result=query_result,
        )
