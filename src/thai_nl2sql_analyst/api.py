"""FastAPI REST service for thai-nl2sql-analyst."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from thai_nl2sql_analyst import __version__
from thai_nl2sql_analyst.agent import AnalysisExecutionError, AnalystService, QuestionValidationError
from thai_nl2sql_analyst.config import Settings
from thai_nl2sql_analyst.seed import ensure_database

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "จังหวัดไหนมีรายได้ท่องเที่ยวรวมปี 2025 สูงที่สุด 5 อันดับแรก",
    "เปรียบเทียบอัตราการเข้าพักโรงแรมและนักท่องเที่ยวต่างชาติรายภูมิภาคในปี 2025",
    "แนวโน้มนักท่องเที่ยวรายเดือนของภูเก็ตในปี 2024 ถึง 2025 เป็นอย่างไร",
    "Top 5 provinces by GPP per capita in 2025",
    "Compare yearly tourism revenue recovery from 2022 to 2025",
)


class QueryRequest(BaseModel):
    """Natural-language analytics request payload."""

    question: str = Field(..., min_length=1, max_length=500, description="Question in Thai or English.")


class ColumnInfo(BaseModel):
    """Column metadata exposed via /schema."""

    name: str
    data_type: str
    nullable: bool


class TableInfo(BaseModel):
    """Table metadata exposed via /schema."""

    name: str
    row_count: int
    columns: list[ColumnInfo]


class QueryAPIResponse(BaseModel):
    """Structured analytics response."""

    question: str
    sql: str
    tables_referenced: list[str]
    chart_type: str
    answer: str
    rationale: str
    mode: str
    attempts: int
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    execution_ms: float
    truncated: bool


class HealthResponse(BaseModel):
    """Service liveness and readiness status."""

    status: str
    version: str
    mode: str
    tables: int


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_settings = settings or Settings.from_env()
    service = AnalystService(resolved_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ensure_database(resolved_settings.db_path)
        logger.info("DuckDB warehouse ready at %s", resolved_settings.db_path)
        yield

    app = FastAPI(
        title="Thai NL-to-SQL AI Data Analyst",
        description="Read-only natural-language analytics over DuckDB with AST SQL safety guardrails.",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.service = service

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        schemas = service.get_schema()
        mode = "gemini" if resolved_settings.gemini_api_key else "fallback"
        return HealthResponse(status="ok", version=__version__, mode=mode, tables=len(schemas))

    @app.get("/schema", response_model=list[TableInfo], tags=["metadata"])
    def schema() -> list[TableInfo]:
        schemas = service.get_schema()
        return [
            TableInfo(
                name=t.name,
                row_count=t.row_count,
                columns=[ColumnInfo(name=c.name, data_type=c.data_type, nullable=c.nullable) for c in t.columns],
            )
            for t in schemas
        ]

    @app.get("/examples", response_model=list[str], tags=["metadata"])
    def examples() -> list[str]:
        return list(EXAMPLE_QUESTIONS)

    @app.post("/query", response_model=QueryAPIResponse, tags=["analytics"])
    def query(payload: QueryRequest) -> QueryAPIResponse:
        try:
            response = service.ask(payload.question)
        except QuestionValidationError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
        except AnalysisExecutionError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        return QueryAPIResponse(
            question=response.question,
            sql=response.sql,
            tables_referenced=list(response.tables_referenced),
            chart_type=response.chart_type,
            answer=response.answer,
            rationale=response.rationale,
            mode=response.mode,
            attempts=response.attempts,
            columns=list(response.result.columns),
            rows=response.result.rows,
            row_count=response.result.row_count,
            execution_ms=response.result.execution_ms,
            truncated=response.result.truncated,
        )

    return app


app = create_app()
