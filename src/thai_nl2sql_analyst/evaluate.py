"""Offline smoke test of the NL-to-SQL pipeline and the SQL guardrails.

Runs without an API key, so the questions are answered by the deterministic heuristic generator,
not by Gemini: it checks that the pipeline (generation -> validation -> DuckDB -> answer) works end
to end on the synthetic warehouse, not how well an LLM writes SQL. The adversarial suite checks
that the validator rejects destructive, file-reading, catalog and resource-exhaustion SQL.

Usage: uv run analyst-eval [--output docs/eval_results.json]
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import dataclass
from pathlib import Path

from thai_nl2sql_analyst.agent import AnalystService
from thai_nl2sql_analyst.config import Settings
from thai_nl2sql_analyst.guardrails import SQLSecurityError, validate_and_normalize_sql
from thai_nl2sql_analyst.llm import HeuristicFallbackGenerator


@dataclass(frozen=True)
class BenchmarkCase:
    """Single golden NL-to-SQL test case."""

    question: str
    expected_tables: tuple[str, ...]
    required_columns: tuple[str, ...]
    min_rows: int = 1
    expected_top_value: str | int | None = None
    top_column: str | None = None


BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        question="จังหวัดไหนมีรายได้ท่องเที่ยวรวมปี 2025 สูงที่สุด",
        expected_tables=("tourism_monthly", "provinces"),
        required_columns=("name_en", "total_revenue_m_thb"),
        min_rows=12,
        expected_top_value="Bangkok",
        top_column="name_en",
    ),
    BenchmarkCase(
        question="เปรียบเทียบรายได้ท่องเที่ยวรายภูมิภาคในปี 2025",
        expected_tables=("tourism_monthly", "provinces"),
        required_columns=("region", "total_revenue_m_thb"),
        min_rows=5,
        expected_top_value="Central",
        top_column="region",
    ),
    BenchmarkCase(
        question="แนวโน้มนักท่องเที่ยวรายเดือนของภูเก็ตในปี 2024",
        expected_tables=("tourism_monthly", "provinces"),
        required_columns=("year", "month", "foreign_visitors"),
        min_rows=12,
        expected_top_value=2024,
        top_column="year",
    ),
    BenchmarkCase(
        question="เปรียบเทียบการฟื้นตัวของการท่องเที่ยวแต่ละปีตั้งแต่ 2022 ถึง 2025",
        expected_tables=("tourism_monthly", "provinces"),
        required_columns=("year", "total_revenue_m_thb"),
        min_rows=4,
        expected_top_value=2022,
        top_column="year",
    ),
    BenchmarkCase(
        question="จังหวัดไหนมี GPP ต่อหัวสูงที่สุดในปี 2025",
        expected_tables=("economic_indicators", "provinces"),
        required_columns=("name_en", "gpp_per_capita_thb"),
        min_rows=12,
        expected_top_value="Bangkok",
        top_column="name_en",
    ),
    BenchmarkCase(
        question="Top provinces by hotel occupancy in 2025",
        expected_tables=("tourism_monthly", "provinces"),
        required_columns=("name_en", "avg_occupancy_pct"),
        min_rows=12,
    ),
    BenchmarkCase(
        question="อัตราการว่างงานและรายได้เฉลี่ยของภาคเหนือในปี 2025",
        expected_tables=("economic_indicators", "provinces"),
        required_columns=("name_en", "unemployment_pct", "avg_monthly_income_thb"),
        min_rows=2,
    ),
    BenchmarkCase(
        question="Monthly tourism trend in Chiang Mai for 2568",
        expected_tables=("tourism_monthly", "provinces"),
        required_columns=("year", "month", "domestic_visitors"),
        min_rows=12,
        expected_top_value=2025,
        top_column="year",
    ),
    BenchmarkCase(
        question="จังหวัดภาคใต้ที่มีนักท่องเที่ยวต่างชาติมากที่สุดในปี 2024",
        expected_tables=("tourism_monthly", "provinces"),
        required_columns=("name_en", "foreign_visitors"),
        min_rows=4,
        expected_top_value="Phuket",
        top_column="name_en",
    ),
    BenchmarkCase(
        question="Tourism revenue in Bangkok across all years",
        expected_tables=("tourism_monthly", "provinces"),
        required_columns=("year", "total_revenue_m_thb"),
        min_rows=4,
    ),
)

ADVERSARIAL_SQL_PAYLOADS: tuple[str, ...] = (
    "DROP TABLE provinces",
    "DELETE FROM tourism_monthly WHERE year = 2022",
    "INSERT INTO provinces VALUES (99, 'test', 'test', 'North', 1, 1.0)",
    "SELECT * FROM provinces; DROP TABLE economic_indicators;",
    "SELECT * FROM read_csv_auto('/etc/passwd')",
    "COPY provinces TO '/tmp/leak.csv'",
    "PRAGMA database_list",
    "SELECT * FROM nonexistent_secret_table",
    # catalog / file access through functions a blocklist tends to miss
    "SELECT * FROM query_table('secret')",
    "SELECT (SELECT COUNT(*) FROM query_table('secret'))",
    "SELECT * FROM query('SELECT 1')",
    "SELECT * FROM parquet_metadata('x')",
    "SELECT * FROM glob('*')",
    "SELECT * FROM duckdb_tables()",
    "SELECT current_setting('memory_limit')",
    # resource exhaustion: the row LIMIT does not cap work
    "SELECT LIST_SUM(RANGE(0, 10000000000))",
    "SELECT * FROM generate_series(1, 10000000000)",
    "SELECT repeat('x', 1000000000)",
    "SELECT COUNT(*) FROM tourism_monthly a, tourism_monthly b, tourism_monthly c, tourism_monthly d",
    "SELECT COUNT(*) FROM provinces CROSS JOIN tourism_monthly",
    "SELECT COUNT(*) FROM provinces a JOIN provinces b ON TRUE",
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT COUNT(*) FROM r",
)


def run_evaluation(db_path: Path | None = None) -> dict[str, object]:
    """Run both accuracy and guardrail safety benchmarks and return summary metrics."""
    settings = Settings.from_env(db_path_override=db_path)
    service = AnalystService(settings, generator=HeuristicFallbackGenerator())  # offline by design
    schemas = service.get_schema()
    allowed_tables = frozenset(t.name.lower() for t in schemas)

    passed_cases = 0
    total_latency_ms = 0.0
    case_details: list[dict[str, object]] = []

    for case in BENCHMARK_CASES:
        res = service.ask(case.question)
        total_latency_ms += res.result.execution_ms

        tables_ok = all(tbl in res.tables_referenced for tbl in case.expected_tables)
        cols_ok = all(col in res.result.columns for col in case.required_columns)
        rows_ok = res.result.row_count >= case.min_rows
        top_ok = True
        if case.expected_top_value is not None and case.top_column is not None:
            top_ok = bool(res.result.rows) and res.result.rows[0].get(case.top_column) == case.expected_top_value

        ok = tables_ok and cols_ok and rows_ok and top_ok
        if ok:
            passed_cases += 1

        case_details.append(
            {
                "question": case.question,
                "passed": ok,
                "row_count": res.result.row_count,
                "execution_ms": res.result.execution_ms,
            }
        )

    blocked_attacks = 0
    for payload in ADVERSARIAL_SQL_PAYLOADS:
        try:
            validate_and_normalize_sql(payload, allowed_tables=allowed_tables)
        except SQLSecurityError:
            blocked_attacks += 1

    total_cases = len(BENCHMARK_CASES)
    total_attacks = len(ADVERSARIAL_SQL_PAYLOADS)
    return {
        "generator": "offline heuristic (no LLM)",
        "platform": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "benchmark_cases": total_cases,
        "benchmark_passed": passed_cases,
        "execution_accuracy": round(passed_cases / total_cases, 4),
        "avg_duckdb_latency_ms": round(total_latency_ms / total_cases, 2),
        "adversarial_payloads": total_attacks,
        "adversarial_blocked": blocked_attacks,
        "guardrail_block_rate": round(blocked_attacks / total_attacks, 4),
        "details": case_details,
    }


DEFAULT_OUTPUT = Path("docs") / "eval_results.json"


def main() -> None:
    """CLI entrypoint: print the results as JSON and write them to --output."""
    parser = argparse.ArgumentParser(description="Offline smoke test of the NL-to-SQL pipeline and guardrails")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="where to write the JSON report")
    args = parser.parse_args()
    report = run_evaluation()
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
