# Thai NL-to-SQL AI Data Analyst

Ask analytical questions in Thai or English and get AST-verified read-only DuckDB SQL, interactive Plotly charts, and grounded natural-language summaries through FastAPI or Streamlit.

[![CI](https://github.com/Padjaphon-boonchoo/thai-nl2sql-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/Padjaphon-boonchoo/thai-nl2sql-analyst/actions/workflows/ci.yml)

> Fourth project in my portfolio, following [thailand-pm25-dashboard](https://github.com/Padjaphon-boonchoo/thailand-pm25-dashboard) (EDA + dashboard), [pm25-forecast](https://github.com/Padjaphon-boonchoo/pm25-forecast) (tabular ML + FastAPI + Docker), and [thai-law-rag](https://github.com/Padjaphon-boonchoo/thai-law-rag) (hybrid RAG). This project focuses on safe Text-to-SQL analytics, AST guardrails, and self-healing query execution.

## Architecture

```mermaid
flowchart LR
    U["User Question (TH / EN)"] --> S["AnalystService"]
    S --> G["Gemini or Fallback SQLGenerator"]
    G --> V["sqlglot AST Guardrails"]
    V -- "Unsafe / Syntax Error" --> R["Self-Healing Retry Loop"]
    R --> G
    V -- "Validated SELECT + LIMIT" --> D["DuckDB (read_only=True)"]
    D -- "Execution Error" --> R
    D --> C["Plotly Chart + Thai/EN Summary"]
```

## Security & Production Guardrails

- **AST Allowlisting (`sqlglot`)**: Parses every generated SQL string in DuckDB dialect and permits only single-statement `SELECT` / `WITH ... SELECT` / set operations.
- **Dangerous Function & File Blocking**: Rejects DDL/DML (`DROP`, `DELETE`, `INSERT`, `UPDATE`, `ALTER`, `COPY`, `PRAGMA`) and local/network scan functions (`read_csv`, `read_parquet`, `http_get`, `getenv`).
- **Table Whitelisting & Row Caps**: Resolves CTE aliases separately and ensures physical tables belong to the inspected DuckDB schema, automatically enforcing `LIMIT <= 200`.
- **Read-Only Connection & Non-Root Container**: Opens DuckDB with `read_only=True` and runs inside Docker as a non-root user (`appuser`) with a `/health` probe.

## Benchmark Results (`uv run analyst-eval`)

Measured against the seeded DuckDB warehouse in offline heuristic mode:

| Metric | Result |
|---|---|
| NL-to-SQL Execution Accuracy (TH + EN) | **10 / 10 (100%)** |
| Adversarial SQL Guardrail Block Rate | **8 / 8 (100%)** |
| Average DuckDB Read-Only Query Latency | **13.17 ms** |
| Automated Test Suite (`pytest`) | **26 / 26 passed** |

## Warehouse Schema

Deterministic synthetic + public-profile Thai analytical dataset covering 12 provinces across 2022–2025:

- `provinces` (`12 rows`): `province_id`, `name_th`, `name_en`, `region`, `population`, `area_km2`
- `tourism_monthly` (`576 rows`): `province_id`, `year`, `month`, `domestic_visitors`, `foreign_visitors`, `hotel_occupancy_pct`, `tourism_revenue_m_thb`
- `economic_indicators` (`48 rows`): `province_id`, `year`, `gpp_m_thb`, `gpp_per_capita_thb`, `unemployment_pct`, `avg_monthly_income_thb`

## Quickstart

```zsh
# 1. Install dependencies
uv sync

# 2. Seed the local DuckDB warehouse
uv run analyst-seed

# 3. Run the evaluation benchmark
uv run analyst-eval

# 4. Launch FastAPI backend
uv run uvicorn thai_nl2sql_analyst.api:app --reload

# 5. Or launch Streamlit interactive UI
uv run streamlit run app.py
```

Optional Gemini mode:

```zsh
export GEMINI_API_KEY="your-api-key"
uv run uvicorn thai_nl2sql_analyst.api:app --reload
```

Docker:

```zsh
docker build -t thai-nl2sql-analyst .
docker run -p 8000:8000 thai-nl2sql-analyst
```

## Quality Checks

```zsh
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```
