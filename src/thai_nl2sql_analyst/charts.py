"""Plotly chart builder from validated query results."""

from __future__ import annotations

from typing import Literal

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from thai_nl2sql_analyst.db import QueryResult

ChartType = Literal["bar", "line", "scatter", "table"]


def infer_chart_type(result: QueryResult, preferred: ChartType | None = None) -> ChartType:
    """Determine the most suitable chart type given query result shape."""
    if result.row_count <= 1 or len(result.columns) < 2:
        return "table"

    df = pd.DataFrame(result.rows)
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        return "table"

    if preferred in ("bar", "line", "scatter", "table"):
        if preferred == "scatter" and len(numeric_cols) < 2:
            return "bar"
        return preferred

    lowered = {c.lower() for c in result.columns}
    if "year" in lowered or "month" in lowered or "period" in lowered:
        return "line"
    return "bar"


def build_chart(result: QueryResult, *, preferred_type: ChartType | None = None, title: str = "") -> go.Figure | None:
    """Create a Plotly figure for ``result``, or return ``None`` if tabular display is best."""
    chart_type = infer_chart_type(result, preferred=preferred_type)
    if chart_type == "table":
        return None

    df = pd.DataFrame(result.rows)
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    non_numeric_cols = [c for c in df.columns if c not in numeric_cols]

    if chart_type == "scatter" and len(numeric_cols) >= 2:
        color_col = non_numeric_cols[0] if non_numeric_cols else None
        fig = px.scatter(
            df,
            x=numeric_cols[0],
            y=numeric_cols[1],
            color=color_col,
            title=title,
            template="plotly_white",
        )
        return fig

    x_col = non_numeric_cols[0] if non_numeric_cols else df.columns[0]
    y_candidates = [c for c in numeric_cols if c != x_col]
    y_col = y_candidates[0] if y_candidates else numeric_cols[0]

    # Combine year and month cleanly when both appear for time-series line charts
    if chart_type == "line" and "year" in df.columns and "month" in df.columns:
        df = df.copy()
        df["period"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2)
        x_col = "period"
        y_candidates = [c for c in numeric_cols if c not in ("year", "month")]
        y_col = y_candidates[0] if y_candidates else y_col

    color_col = non_numeric_cols[1] if len(non_numeric_cols) > 1 and chart_type == "line" else None

    if chart_type == "line":
        return px.line(df, x=x_col, y=y_col, color=color_col, markers=True, title=title, template="plotly_white")

    return px.bar(df, x=x_col, y=y_col, color=color_col, title=title, template="plotly_white")
