"""Orchestration service for NL-to-SQL validation, DuckDB execution, and self-healing retries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from thai_nl2sql_analyst.charts import ChartType, infer_chart_type
from thai_nl2sql_analyst.config import Settings
from thai_nl2sql_analyst.db import (
    DatabaseExecutionError,
    QueryResult,
    QueryTimeoutError,
    TableSchema,
    execute_readonly,
    inspect_schema,
)
from thai_nl2sql_analyst.guardrails import SQLSecurityError, ValidatedSQL, validate_and_normalize_sql
from thai_nl2sql_analyst.llm import (
    GeminiSQLGenerator,
    HeuristicFallbackGenerator,
    LLMUnavailableError,
    SQLGenerator,
    SQLProposal,
)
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
        self._fallback = HeuristicFallbackGenerator()

    @property
    def db_path(self) -> Path:
        """Path to the DuckDB warehouse."""
        return self._settings.db_path

    def get_schema(self) -> list[TableSchema]:
        """Ensure the database exists and return its table metadata."""
        ensure_database(self._settings.db_path)
        return inspect_schema(self._settings.db_path)

    def _propose(self, question: str, schemas: list[TableSchema], previous_error: str | None) -> SQLProposal:
        """Ask the configured generator for SQL; if the LLM is unavailable, use the offline heuristic."""
        try:
            return self._generator.generate_sql(question, schemas, previous_error=previous_error)
        except LLMUnavailableError as exc:
            proposal = self._fallback.generate_sql(question, schemas, previous_error=previous_error)
            return SQLProposal(
                sql=proposal.sql,
                chart_type=proposal.chart_type,
                rationale=f"{proposal.rationale} (Gemini unavailable, used offline fallback: {exc})",
                mode="fallback",
            )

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
                proposal = self._propose(cleaned_question, schemas, last_error)
                proposal_mode = proposal.mode
                proposal_rationale = proposal.rationale
                preferred_chart = proposal.chart_type
                validated = validate_and_normalize_sql(
                    proposal.sql,
                    max_rows=self._settings.max_rows,
                    allowed_tables=allowed_tables,
                )
                query_result = execute_readonly(
                    self._settings.db_path,
                    validated,
                    timeout_s=self._settings.query_timeout_s,
                    memory_limit=self._settings.query_memory_limit,
                    threads=self._settings.query_threads,
                )
                break
            except QueryTimeoutError as exc:
                # Retrying an expensive query only burns more CPU: stop here.
                raise AnalysisExecutionError(str(exc)) from exc
            except (SQLSecurityError, DatabaseExecutionError, ValueError) as exc:
                last_error = str(exc)

        if validated is None or query_result is None:
            raise AnalysisExecutionError(f"Failed after {attempts} attempts: {last_error}")

        try:
            answer = self._generator.summarize_answer(cleaned_question, validated.sql, query_result)
        except LLMUnavailableError:
            answer = self._fallback.summarize_answer(cleaned_question, validated.sql, query_result)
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
