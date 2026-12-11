"""API endpoint and evaluation benchmark tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from thai_nl2sql_analyst.api import create_app
from thai_nl2sql_analyst.config import Settings
from thai_nl2sql_analyst.evaluate import run_evaluation
from thai_nl2sql_analyst.seed import build_database


def test_fastapi_endpoints(tmp_path: Path) -> None:
    db_path = build_database(tmp_path / "api.duckdb")
    app = create_app(Settings(db_path=db_path))

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["tables"] == 3

        schema = client.get("/schema")
        assert schema.status_code == 200
        assert len(schema.json()) == 3

        examples = client.get("/examples")
        assert examples.status_code == 200
        assert len(examples.json()) >= 5

        query = client.post("/query", json={"question": "Top provinces by GPP per capita in 2025"})
        assert query.status_code == 200
        body = query.json()
        assert body["row_count"] == 12
        assert body["rows"][0]["name_en"] == "Bangkok"
        assert "SELECT" in body["sql"]

        empty = client.post("/query", json={"question": "   "})
        assert empty.status_code == 422


def test_evaluation_benchmark(tmp_path: Path) -> None:
    db_path = build_database(tmp_path / "eval.duckdb")
    report = run_evaluation(db_path=db_path)
    assert report["execution_accuracy"] == 1.0
    assert report["guardrail_block_rate"] == 1.0


def test_streamlit_app_end_to_end(tmp_path: Path, monkeypatch) -> None:
    db_path = build_database(tmp_path / "st.duckdb")
    monkeypatch.setenv("ANALYST_DB_PATH", str(db_path))

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    at.text_input("question_input").set_value("จังหวัดไหนมีรายได้ท่องเที่ยวรวมปี 2025 สูงที่สุด").run()
    at.button[len(at.button) - 1].click().run()
    assert not at.exception
    assert "พบข้อมูลทั้งหมด 12 แถว" in at.success[0].value
    assert len(at.dataframe[0].value) == 12
