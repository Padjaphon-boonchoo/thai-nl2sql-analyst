"""SQL and insight generation via Gemini API or zero-key deterministic fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from google import genai
from google.genai import types

from thai_nl2sql_analyst.charts import ChartType
from thai_nl2sql_analyst.db import QueryResult, TableSchema, format_schema_prompt


class LLMUnavailableError(RuntimeError):
    """Raised when the LLM call fails (API error, quota, network, malformed response)."""


@dataclass(frozen=True)
class SQLProposal:
    """Proposed SQL query and metadata generated from a natural-language question."""

    sql: str
    chart_type: ChartType
    rationale: str
    mode: str  # "gemini" | "fallback"


class SQLGenerator(Protocol):
    """Protocol for NL-to-SQL and insight generators."""

    def generate_sql(
        self,
        question: str,
        schemas: list[TableSchema],
        *,
        previous_error: str | None = None,
    ) -> SQLProposal:
        """Generate a DuckDB SELECT query for the user's question."""
        ...

    def summarize_answer(
        self,
        question: str,
        sql: str,
        result: QueryResult,
    ) -> str:
        """Summarize query results in plain Thai/English."""
        ...


_PROVINCE_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("กรุงเทพ", "กทม", "bangkok", "bkk"), "Bangkok"),
    (("ภูเก็ต", "phuket"), "Phuket"),
    (("เชียงใหม่", "chiang mai"), "Chiang Mai"),
    (("ชลบุรี", "พัทยา", "chonburi", "pattaya"), "Chonburi"),
    (("กระบี่", "krabi"), "Krabi"),
    (("สุราษฎร์", "สมุย", "surat"), "Surat Thani"),
    (("ขอนแก่น", "khon kaen"), "Khon Kaen"),
    (("นครราชสีมา", "โคราช", "korat", "nakhon ratchasima"), "Nakhon Ratchasima"),
    (("เชียงราย", "chiang rai"), "Chiang Rai"),
    (("สงขลา", "หาดใหญ่", "songkhla"), "Songkhla"),
    (("อยุธยา", "ayutthaya"), "Phra Nakhon Si Ayutthaya"),
    (("ประจวบ", "หัวหิน", "prachuap", "hua hin"), "Prachuap Khiri Khan"),
)

_REGION_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("ภาคกลาง", "central"), "Central"),
    (("ภาคเหนือ", "north", "northern"), "North"),
    (("ภาคใต้", "south", "southern"), "South"),
    (("ภาคตะวันออกเฉียงเหนือ", "อีสาน", "northeast"), "Northeast"),
    (("ภาคตะวันออก", "east", "eastern"), "East"),
    (("ภาคตะวันตก", "west", "western"), "West"),
)

_DOMAIN_HINTS = """
Domain notes:
- `provinces.name_en` values: Bangkok, Phuket, Chiang Mai, Chonburi, Krabi, Surat Thani,
  Khon Kaen, Nakhon Ratchasima, Chiang Rai, Songkhla, Phra Nakhon Si Ayutthaya, Prachuap Khiri Khan.
- `provinces.region` values: Central, South, North, East, Northeast, West.
- `tourism_monthly` covers years 2022..2025 and months 1..12; `tourism_revenue_m_thb` is in million THB.
- `economic_indicators` covers years 2022..2025; `gpp_m_thb` is Gross Provincial Product in million THB.
- Return ONLY a single valid read-only DuckDB SELECT (or WITH ... SELECT) query.
  Never use DDL/DML or file-reading functions.
"""


def _extract_year(text: str) -> int | None:
    match = re.search(r"\b(202[2-5])\b", text)
    if match:
        return int(match.group(1))
    # Support Thai Buddhist Era years 2565-2568
    be_match = re.search(r"\b(256[5-8])\b", text)
    if be_match:
        return int(be_match.group(1)) - 543
    return None


def _extract_province(text: str) -> str | None:
    lowered = text.lower()
    for aliases, name_en in _PROVINCE_ALIASES:
        if any(alias in lowered for alias in aliases):
            return name_en
    return None


def _extract_region(text: str) -> str | None:
    lowered = text.lower()
    for aliases, region in _REGION_ALIASES:
        if any(alias in lowered for alias in aliases):
            return region
    return None


class HeuristicFallbackGenerator:
    """Zero-API-key deterministic NL-to-SQL fallback for offline demos and testing."""

    def generate_sql(
        self,
        question: str,
        schemas: list[TableSchema],
        *,
        previous_error: str | None = None,
    ) -> SQLProposal:
        del schemas, previous_error
        q = question.strip().lower()
        year = _extract_year(q)
        province = _extract_province(q)
        region = _extract_region(q)

        # 1. Explicit economic / GPP / income / unemployment intent
        if any(k in q for k in ("gpp", "gdp", "เศรษฐกิจ", "รายได้เฉลี่ย", "income", "ว่างงาน", "unemployment")):
            target_year = year or 2025
            if "ต่อหัว" in q or "per capita" in q:
                sql = (
                    "SELECT p.name_th, p.name_en, p.region, e.year, "
                    "ROUND(e.gpp_per_capita_thb, 0) AS gpp_per_capita_thb, e.avg_monthly_income_thb "
                    "FROM economic_indicators e "
                    "JOIN provinces p ON e.province_id = p.province_id "
                    f"WHERE e.year = {target_year} "
                    "ORDER BY e.gpp_per_capita_thb DESC LIMIT 12"
                )
                return SQLProposal(
                    sql=sql, chart_type="bar", rationale="Compare GPP per capita across provinces.", mode="fallback"
                )

            where_parts = [f"e.year = {target_year}"]
            if region:
                where_parts.append(f"p.region = '{region}'")
            if province:
                where_parts.append(f"p.name_en = '{province}'")
            where_clause = " AND ".join(where_parts)
            sql = (
                "SELECT p.name_th, p.name_en, p.region, e.year, "
                "e.gpp_m_thb, e.avg_monthly_income_thb, e.unemployment_pct "
                "FROM economic_indicators e "
                "JOIN provinces p ON e.province_id = p.province_id "
                f"WHERE {where_clause} "
                "ORDER BY e.gpp_m_thb DESC LIMIT 12"
            )
            return SQLProposal(
                sql=sql, chart_type="bar", rationale="Rank provinces by GPP and income.", mode="fallback"
            )

        # 2. Monthly trend for a specific province or overall
        if any(k in q for k in ("รายเดือน", "แนวโน้ม", "trend", "monthly", "ฤดู", "season")):
            where_parts: list[str] = []
            if province:
                where_parts.append(f"p.name_en = '{province}'")
            if year:
                where_parts.append(f"t.year = {year}")
            where_sql = f"WHERE {' AND '.join(where_parts)} " if where_parts else ""
            if province:
                sql = (
                    "SELECT t.year, t.month, t.domestic_visitors, t.foreign_visitors, "
                    "t.hotel_occupancy_pct, t.tourism_revenue_m_thb "
                    "FROM tourism_monthly t "
                    "JOIN provinces p ON t.province_id = p.province_id "
                    f"{where_sql}"
                    "ORDER BY t.year, t.month LIMIT 48"
                )
            else:
                sql = (
                    "SELECT t.year, t.month, "
                    "SUM(t.domestic_visitors + t.foreign_visitors) AS total_visitors, "
                    "ROUND(SUM(t.tourism_revenue_m_thb), 2) AS total_revenue_m_thb "
                    "FROM tourism_monthly t "
                    "JOIN provinces p ON t.province_id = p.province_id "
                    f"{where_sql}"
                    "GROUP BY t.year, t.month ORDER BY t.year, t.month LIMIT 48"
                )
            return SQLProposal(
                sql=sql, chart_type="line", rationale="Monthly tourism time-series trend.", mode="fallback"
            )

        # 3. Regional summary
        if any(k in q for k in ("ภูมิภาค", "ภาค", "region")) and not region and not province:
            target_year = year or 2025
            sql = (
                "SELECT p.region, COUNT(DISTINCT p.province_id) AS province_count, "
                "SUM(t.domestic_visitors) AS domestic_visitors, "
                "SUM(t.foreign_visitors) AS foreign_visitors, "
                "ROUND(SUM(t.tourism_revenue_m_thb), 2) AS total_revenue_m_thb "
                "FROM tourism_monthly t "
                "JOIN provinces p ON t.province_id = p.province_id "
                f"WHERE t.year = {target_year} "
                "GROUP BY p.region ORDER BY total_revenue_m_thb DESC LIMIT 10"
            )
            return SQLProposal(
                sql=sql, chart_type="bar", rationale="Aggregate tourism metrics by region.", mode="fallback"
            )

        # 4. Yearly recovery / YoY comparison
        if any(
            k in q for k in ("แต่ละปี", "รายปี", "ทุกปี", "yoy", "yearly", "ฟื้นตัว", "recovery", "compare years", "all years")
        ):
            where_sql = f"WHERE p.name_en = '{province}' " if province else ""
            sql = (
                "SELECT t.year, "
                "SUM(t.domestic_visitors) AS domestic_visitors, "
                "SUM(t.foreign_visitors) AS foreign_visitors, "
                "ROUND(AVG(t.hotel_occupancy_pct), 1) AS avg_occupancy_pct, "
                "ROUND(SUM(t.tourism_revenue_m_thb), 2) AS total_revenue_m_thb "
                "FROM tourism_monthly t "
                "JOIN provinces p ON t.province_id = p.province_id "
                f"{where_sql}"
                "GROUP BY t.year ORDER BY t.year LIMIT 10"
            )
            return SQLProposal(sql=sql, chart_type="line", rationale="Yearly tourism comparison.", mode="fallback")

        # 5. Hotel occupancy / foreign share / top provinces default
        where_parts = []
        if year:
            where_parts.append(f"t.year = {year}")
        if region:
            where_parts.append(f"p.region = '{region}'")
        if province:
            where_parts.append(f"p.name_en = '{province}'")
        where_sql = f"WHERE {' AND '.join(where_parts)} " if where_parts else ""

        if any(k in q for k in ("โรงแรม", "เข้าพัก", "occupancy")):
            order_col = "avg_occupancy_pct"
        elif any(k in q for k in ("ต่างชาติ", "foreign")):
            order_col = "foreign_visitors"
        else:
            order_col = "total_revenue_m_thb"

        sql = (
            "SELECT p.name_th, p.name_en, p.region, "
            "SUM(t.domestic_visitors) AS domestic_visitors, "
            "SUM(t.foreign_visitors) AS foreign_visitors, "
            "ROUND(AVG(t.hotel_occupancy_pct), 1) AS avg_occupancy_pct, "
            "ROUND(SUM(t.tourism_revenue_m_thb), 2) AS total_revenue_m_thb "
            "FROM tourism_monthly t "
            "JOIN provinces p ON t.province_id = p.province_id "
            f"{where_sql}"
            f"GROUP BY p.name_th, p.name_en, p.region ORDER BY {order_col} DESC LIMIT 12"
        )
        return SQLProposal(sql=sql, chart_type="bar", rationale="Province-level tourism ranking.", mode="fallback")

    def summarize_answer(self, question: str, sql: str, result: QueryResult) -> str:
        del question, sql
        if result.row_count == 0:
            return "ไม่พบข้อมูลที่ตรงกับเงื่อนไขที่ระบุครับ"

        first = result.rows[0]
        parts = [f"{k}: {v}" for k, v in list(first.items())[:4]]
        return (
            f"พบข้อมูลทั้งหมด {result.row_count} แถว (ใช้เวลา {result.execution_ms:.2f} ms) "
            f"โดยรายการอันดับแรกคือ {', '.join(parts)}"
        )


class GeminiSQLGenerator:
    """Gemini-backed NL-to-SQL and insight generator using structured JSON output."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate_sql(
        self,
        question: str,
        schemas: list[TableSchema],
        *,
        previous_error: str | None = None,
    ) -> SQLProposal:
        schema_block = format_schema_prompt(schemas)
        retry_note = (
            f"\nPrevious SQL failed with error:\n{previous_error}\nFix the SQL query." if previous_error else ""
        )
        prompt = (
            "You are a senior DuckDB analytics engineer. Convert the user's question into a single safe "
            "read-only DuckDB SELECT query.\n\n"
            f"Database schema:\n{schema_block}\n\n"
            f"{_DOMAIN_HINTS}\n"
            f"User question: {question}\n"
            f"{retry_note}\n\n"
            'Respond strictly as JSON with keys: "sql" (string), "chart_type" ("bar"|"line"|"scatter"|"table"), '
            'and "rationale" (short string).'
        )
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            payload = json.loads(response.text or "{}")
        except Exception as exc:  # google-genai APIError, httpx network errors, bad JSON, ...
            raise LLMUnavailableError(f"Gemini SQL generation failed: {type(exc).__name__}: {exc}") from exc
        if not isinstance(payload, dict):
            raise LLMUnavailableError("Gemini returned JSON that is not an object.")
        raw_chart = str(payload.get("chart_type", "bar")).lower()
        chart_type: ChartType = raw_chart if raw_chart in ("bar", "line", "scatter", "table") else "bar"
        return SQLProposal(
            sql=str(payload.get("sql", "")).strip(),
            chart_type=chart_type,
            rationale=str(payload.get("rationale", "")).strip(),
            mode="gemini",
        )

    def summarize_answer(self, question: str, sql: str, result: QueryResult) -> str:
        sample_rows = result.rows[:15]
        prompt = (
            "You are a concise bilingual (Thai/English) data analyst. Answer the user's question using ONLY "
            "the SQL result below. Match the language of the question (Thai if Thai, English if English). "
            "Be precise with numbers and do not invent facts.\n\n"
            f"Question: {question}\n"
            f"SQL executed: {sql}\n"
            f"Total rows returned: {result.row_count}\n"
            f"Sample rows (JSON): {json.dumps(sample_rows, ensure_ascii=False)}\n"
        )
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1),
            )
        except Exception as exc:  # google-genai APIError, httpx network errors, ...
            raise LLMUnavailableError(f"Gemini summary failed: {type(exc).__name__}: {exc}") from exc
        return (response.text or "").strip() or HeuristicFallbackGenerator().summarize_answer(question, sql, result)
