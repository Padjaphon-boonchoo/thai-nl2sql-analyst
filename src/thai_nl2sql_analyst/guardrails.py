"""AST-based SQL safety guardrails for read-only DuckDB execution."""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

ALLOWED_ROOT_NODES = (exp.Select, exp.Union, exp.Intersect, exp.Except)

FORBIDDEN_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Pragma,
    exp.Merge,
    exp.Set,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Use,
)

FORBIDDEN_FUNCTION_NAMES: frozenset[str] = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_json_objects",
        "read_ndjson",
        "read_text",
        "read_blob",
        "parquet_scan",
        "iceberg_scan",
        "delta_scan",
        "sqlite_scan",
        "postgres_scan",
        "mysql_scan",
        "glob",
        "http_get",
        "getenv",
        "current_setting",
        "duckdb_secrets",
        "which_secret",
        "system",
        "exec",
        "copy",
        "export_database",
        "import_database",
        "attach",
        "detach",
    }
)

_CODE_FENCE_RE = re.compile(r"^```(?:sql)?\s*(.*?)\s*```$", re.IGNORECASE | re.DOTALL)


class SQLSecurityError(ValueError):
    """Raised when generated or user SQL violates read-only safety rules."""


@dataclass(frozen=True)
class ValidatedSQL:
    """Result of AST validation and row-limit normalization."""

    sql: str
    tables_referenced: tuple[str, ...]
    limit_applied: int


def strip_markdown_fences(raw_sql: str) -> str:
    """Remove optional ```sql ... ``` markdown wrappers around SQL text."""
    text = raw_sql.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _extract_cte_names(tree: exp.Expression) -> set[str]:
    """Collect CTE names defined via WITH clauses so they are not treated as physical tables."""
    names: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        alias = cte.alias_or_name
        if alias:
            names.add(alias.lower())
    return names


def _extract_limit_value(tree: exp.Expression) -> int | None:
    """Return integer LIMIT on the root query if present and literal."""
    limit_expr = tree.args.get("limit")
    if isinstance(limit_expr, exp.Limit) and isinstance(limit_expr.expression, exp.Literal):
        try:
            return int(limit_expr.expression.this)
        except (TypeError, ValueError):
            return None
    return None


def validate_and_normalize_sql(
    raw_sql: str,
    *,
    max_rows: int = 200,
    allowed_tables: frozenset[str] | None = None,
) -> ValidatedSQL:
    """Validate SQL AST for strict read-only safety and enforce a maximum LIMIT.

    Args:
        raw_sql: Raw SQL string (optionally wrapped in markdown fences).
        max_rows: Maximum allowed LIMIT on returned rows.
        allowed_tables: Optional whitelist of physical table names (lowercase).

    Returns:
        ValidatedSQL with normalized DuckDB SQL, referenced physical tables, and applied limit.

    Raises:
        SQLSecurityError: If SQL is empty, multi-statement, non-SELECT, uses blocked functions,
            or references disallowed tables.
    """
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")

    cleaned = strip_markdown_fences(raw_sql)
    if not cleaned:
        raise SQLSecurityError("SQL query is empty.")

    try:
        statements = sqlglot.parse(cleaned, read="duckdb")
    except sqlglot.errors.ParseError as exc:
        raise SQLSecurityError(f"Invalid SQL syntax: {exc}") from exc

    non_empty = [stmt for stmt in statements if stmt is not None]
    if len(non_empty) != 1:
        raise SQLSecurityError("Exactly one SQL statement is allowed; multiple statements are blocked.")

    tree = non_empty[0]
    if not isinstance(tree, ALLOWED_ROOT_NODES):
        raise SQLSecurityError(f"Only read-only SELECT queries are allowed (got {type(tree).__name__}).")

    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise SQLSecurityError(f"Forbidden SQL operation detected: {type(node).__name__}.")

        if isinstance(node, exp.Func):
            candidates = {
                (node.name or "").lower(),
                (node.sql_name() or "").lower(),
            }
            for func_name in candidates:
                if not func_name:
                    continue
                if (
                    func_name in FORBIDDEN_FUNCTION_NAMES
                    or func_name.startswith(("read_", "duckdb_"))
                    or func_name.endswith("_scan")
                ):
                    raise SQLSecurityError(f"Forbidden function detected: {func_name}.")

    cte_names = _extract_cte_names(tree)
    physical_tables: list[str] = []
    seen_tables: set[str] = set()

    for table_node in tree.find_all(exp.Table):
        if not isinstance(table_node.this, exp.Identifier):
            raise SQLSecurityError("Table-valued functions or dynamic table expressions are not permitted.")
        table_name = (table_node.name or "").strip().lower()
        if not table_name or table_name in cte_names:
            continue
        if allowed_tables is not None and table_name not in allowed_tables:
            raise SQLSecurityError(f"Access to table '{table_name}' is not permitted.")
        if table_name not in seen_tables:
            seen_tables.add(table_name)
            physical_tables.append(table_name)

    existing_limit = _extract_limit_value(tree)
    if existing_limit is None or existing_limit > max_rows or existing_limit <= 0:
        tree = tree.limit(max_rows)
        applied_limit = max_rows
    else:
        applied_limit = existing_limit

    normalized_sql = tree.sql(dialect="duckdb")
    return ValidatedSQL(
        sql=normalized_sql,
        tables_referenced=tuple(physical_tables),
        limit_applied=applied_limit,
    )
