"""Streamlit interactive UI for thai-nl2sql-analyst."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from thai_nl2sql_analyst.agent import AnalysisExecutionError, AnalystService, QuestionValidationError
from thai_nl2sql_analyst.api import EXAMPLE_QUESTIONS
from thai_nl2sql_analyst.charts import build_chart
from thai_nl2sql_analyst.config import Settings

st.set_page_config(
    page_title="Thai NL-to-SQL AI Data Analyst",
    layout="wide",
)

st.title("Thai NL-to-SQL AI Data Analyst")
st.caption(
    "Ask analytical questions in Thai or English over Thailand Tourism & Economic data in DuckDB "
    "with AST read-only SQL guardrails."
)

with st.sidebar:
    st.header("Configuration")
    api_key_input = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        help="Leave blank to use the built-in zero-key heuristic SQL mode.",
    )
    settings = Settings.from_env(api_key_override=api_key_input or None)
    service = AnalystService(settings)

    st.info(
        f"Mode: {'Gemini (' + settings.gemini_model + ')' if settings.gemini_api_key else 'Offline Heuristic Fallback'}"
    )

    st.subheader("Warehouse Schema")
    for table in service.get_schema():
        with st.expander(f"{table.name} ({table.row_count:,} rows)"):
            for col in table.columns:
                st.text(f"{col.name}: {col.data_type}")

st.subheader("Example Questions")
cols = st.columns(len(EXAMPLE_QUESTIONS))
for idx, example in enumerate(EXAMPLE_QUESTIONS):
    if cols[idx].button(example, use_container_width=True):
        st.session_state["question_input"] = example

question = st.text_input(
    "Ask a question about Thai provinces, tourism, or GPP",
    key="question_input",
    placeholder="เช่น จังหวัดไหนมีรายได้ท่องเที่ยวรวมปี 2025 สูงที่สุด",
)

if st.button("Run Analysis", type="primary") and question:
    try:
        with st.spinner("Generating and validating read-only SQL..."):
            res = service.ask(question)
    except (QuestionValidationError, AnalysisExecutionError) as exc:
        st.error(str(exc))
    else:
        st.success(res.answer)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows Returned", res.result.row_count)
        m2.metric("DuckDB Latency", f"{res.result.execution_ms:.2f} ms")
        m3.metric("SQL Attempts", res.attempts)
        m4.metric("Engine Mode", res.mode.upper())

        with st.expander("Validated Read-Only SQL", expanded=True):
            st.code(res.sql, language="sql")
            if res.rationale:
                st.caption(f"Rationale: {res.rationale}")

        fig = build_chart(res.result, preferred_type=res.chart_type, title=res.question)
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)

        df = pd.DataFrame(res.result.rows)
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="query_result.csv",
            mime="text/csv",
        )
