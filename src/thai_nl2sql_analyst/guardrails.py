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

# Allowlist of functions, by sqlglot's normalized name (the class name for functions sqlglot knows,
# the raw name for the rest). Anything else is rejected: DuckDB has hundreds of functions, and a
# blocklist misses some (query_table, *_metadata, range, ...). These cover what analytical SELECTs
# over this warehouse need: aggregates, window functions, math, strings, dates and conditionals.
# Deliberately absent: table functions and generators (range, generate_series, unnest), file and
# catalog access (read_*, glob, query, query_table, *_metadata, duckdb_*), settings and env
# (getenv, current_setting) and list/string builders that can allocate without bound (repeat).
ALLOWED_FUNCTION_NAMES: frozenset[str] = frozenset(
    {
        # aggregates
        "SUM", "AVG", "COUNT", "COUNT_IF", "MIN", "MAX", "MEDIAN", "MODE", "QUANTILE", "PERCENTILE_CONT",
        "PERCENTILE_DISC", "STDDEV", "STDDEV_POP", "STDDEV_SAMP", "VARIANCE", "VARIANCE_POP", "CORR",
        "COVAR_POP", "COVAR_SAMP", "REGR_SLOPE", "ANY_VALUE", "FIRST", "LAST", "ARG_MAX", "ARG_MIN",
        "GROUP_CONCAT", "LOGICAL_AND", "LOGICAL_OR", "APPROX_DISTINCT", "PRODUCT", "GEOMEAN",
        # window functions
        "ROW_NUMBER", "RANK", "DENSE_RANK", "PERCENT_RANK", "CUME_DIST", "NTILE", "LAG", "LEAD",
        "FIRST_VALUE", "LAST_VALUE", "NTH_VALUE",
        # math
        "ROUND", "ROUND_EVEN", "ABS", "CEIL", "FLOOR", "SQRT", "CBRT", "POWER", "LN", "LOG", "EXP",
        "GREATEST", "LEAST", "SIGN", "TRUNC", "PI", "IS_NAN", "IS_INF",
        # strings
        "LOWER", "UPPER", "LENGTH", "STRLEN", "CONCAT", "CONCAT_WS", "SUBSTRING", "TRIM", "REPLACE",
        "LEFT", "RIGHT", "STR_POSITION", "CONTAINS", "STARTS_WITH", "ENDS_WITH", "SPLIT_PART",
        "REVERSE", "INITCAP", "REGEXP_LIKE", "REGEXP_REPLACE", "REGEXP_EXTRACT", "ASCII", "CHR",
        "FORMAT", "LIKE_ESCAPE", "MD5",
        # dates
        "TIMESTAMP_TRUNC", "DATE_TRUNC", "DATE_PART", "DATEPART", "EXTRACT", "YEAR", "MONTH", "DAY",
        "QUARTER", "WEEK", "YEARWEEK", "HOUR", "MINUTE", "SECOND", "DAY_OF_WEEK", "DAYOFWEEK_ISO",
        "DAY_OF_MONTH", "DAY_OF_YEAR", "ISOYEAR", "DATE_FROM_PARTS", "TIMESTAMP_FROM_PARTS",
        "TIME_TO_STR", "STR_TO_TIME", "TO_DATE", "CURRENT_DATE", "CURRENT_TIMESTAMP", "NOW",
        "DATEDIFF", "DATE_ADD", "DATE_SUB", "LAST_DAY", "MONTHNAME", "DAYNAME", "AGE",
        "TIME_TO_UNIX", "UNIX_TO_TIME",
        # conditionals and casts
        "CASE", "IF", "COALESCE", "NULLIF", "CAST", "TRY_CAST", "TYPEOF",
    }
)  # fmt: skip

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


def _function_name(node: exp.Func) -> str:
    """Normalized upper-case function name: sqlglot's canonical name, or the raw one if unknown."""
    if isinstance(node, exp.Anonymous):
        return str(node.name or "").upper()
    return (node.sql_name() or "").upper()


def _check_join(join: exp.Join) -> None:
    """Reject joins without a column-based condition: they multiply rows (4-way cross join = DoS)."""
    kind = (join.args.get("kind") or "").upper()
    method = (join.args.get("method") or "").upper()
    if kind == "CROSS" or method in ("NATURAL", "POSITIONAL"):
        raise SQLSecurityError(f"{kind or method} JOIN is not permitted; use JOIN ... ON with a join condition.")
    on = join.args.get("on")
    using = join.args.get("using")
    if using:
        return
    if on is None:
        raise SQLSecurityError(
            "Joins without a join condition (comma joins / cross joins) are not permitted; use JOIN ... ON."
        )
    if not any(True for _ in on.find_all(exp.Column)):
        raise SQLSecurityError("Join condition must compare columns (e.g. ON a.id = b.id).")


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
        SQLSecurityError: If SQL is empty, multi-statement, non-SELECT, uses a function outside the
            allowlist, joins without a condition, or references disallowed tables.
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

        # AND / OR / XOR are modelled as functions by sqlglot but are plain boolean operators.
        if isinstance(node, exp.Func) and not isinstance(node, exp.Connector):
            func_name = _function_name(node)
            if func_name not in ALLOWED_FUNCTION_NAMES:
                raise SQLSecurityError(f"Function '{func_name.lower()}' is not on the allowlist.")

        if isinstance(node, exp.Join):
            _check_join(node)

        if isinstance(node, exp.With) and node.args.get("recursive"):
            raise SQLSecurityError("Recursive CTEs are not permitted.")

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
