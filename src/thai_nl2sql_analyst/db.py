"""Read-only DuckDB schema inspection and query execution."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from thai_nl2sql_analyst.guardrails import ValidatedSQL


class DatabaseExecutionError(RuntimeError):
    """Raised when DuckDB fails to inspect schema or execute a validated query."""


@dataclass(frozen=True)
class ColumnSchema:
    """Metadata for a single DuckDB column."""

    name: str
    data_type: str
    nullable: bool


@dataclass(frozen=True)
class TableSchema:
    """Metadata and row count for a DuckDB table."""

    name: str
    row_count: int
    columns: tuple[ColumnSchema, ...]


@dataclass(frozen=True)
class QueryResult:
    """Structured read-only query output."""

    columns: tuple[str, ...]
    rows: list[dict[str, Any]]
    row_count: int
    execution_ms: float
    truncated: bool


def _serialize_value(value: Any) -> Any:
    """Convert DuckDB Python values into JSON-safe primitives."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    return value


def inspect_schema(db_path: Path) -> list[TableSchema]:
    """Inspect all base tables in the DuckDB file in read-only mode."""
    if not db_path.exists():
        raise DatabaseExecutionError(f"DuckDB file not found: {db_path}")

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        table_rows = conn.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'main' AND table_type = 'BASE TABLE'
            ORDER BY table_name
            """
        ).fetchall()

        schemas: list[TableSchema] = []
        for (table_name,) in table_rows:
            col_rows = conn.execute(
                """
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = 'main' AND table_name = ?
                ORDER BY ordinal_position
                """,
                [table_name],
            ).fetchall()
            count_row = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
            row_count = int(count_row[0]) if count_row else 0
            columns = tuple(
                ColumnSchema(
                    name=str(col_name),
                    data_type=str(data_type),
                    nullable=(str(is_nullable).upper() == "YES"),
                )
                for col_name, data_type, is_nullable in col_rows
            )
            schemas.append(TableSchema(name=str(table_name), row_count=row_count, columns=columns))
        return schemas
    except duckdb.Error as exc:
        raise DatabaseExecutionError(f"Failed to inspect schema: {exc}") from exc
    finally:
        conn.close()


def format_schema_prompt(schemas: list[TableSchema]) -> str:
    """Format table schemas into a compact DDL-like text block for LLM prompts."""
    lines: list[str] = []
    for table in schemas:
        cols = ", ".join(f"{c.name} {c.data_type}" for c in table.columns)
        lines.append(f"- {table.name} ({table.row_count} rows): {cols}")
    return "\n".join(lines)


def execute_readonly(db_path: Path, validated: ValidatedSQL) -> QueryResult:
    """Execute a pre-validated SQL query against DuckDB in read-only mode."""
    if not db_path.exists():
        raise DatabaseExecutionError(f"DuckDB file not found: {db_path}")

    start = time.perf_counter()
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        cursor = conn.execute(validated.sql)
        description = cursor.description or []
        columns = tuple(col[0] for col in description)
        raw_rows = cursor.fetchall()
    except duckdb.Error as exc:
        raise DatabaseExecutionError(f"DuckDB query error: {exc}") from exc
    finally:
        conn.close()

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    rows: list[dict[str, Any]] = [
        {col: _serialize_value(val) for col, val in zip(columns, raw_row, strict=True)} for raw_row in raw_rows
    ]
    return QueryResult(
        columns=columns,
        rows=rows,
        row_count=len(rows),
        execution_ms=elapsed_ms,
        truncated=(len(rows) >= validated.limit_applied),
    )
