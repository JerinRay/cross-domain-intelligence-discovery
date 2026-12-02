"""Tests for the project assistant (src/assistant) on a small, self-contained project folder."""
import json

import pandas as pd
import pytest

from src.assistant.assistant import ProjectAssistant, _best_sentences, _stem
from src.assistant.knowledge_base import ValueIndex, build_documents


@pytest.fixture()
def project(tmp_path):
    processed = tmp_path / "datasets" / "processed"
    processed.mkdir(parents=True)
    pd.DataFrame({"order_id": [f"o{i:04d}" for i in range(50)],
                  "order_status": ["delivered"] * 45 + ["canceled"] * 5}).to_parquet(processed / "olist_orders_dataset.parquet")
    pd.DataFrame({"customer_id": [f"c{i}" for i in range(40)],
                  "customer_state": ["SP"] * 25 + ["RJ"] * 15}).to_parquet(processed / "olist_customers_dataset.parquet")
    pd.DataFrame({"return_id": ["r1", "r2"], "order_id": ["o0001", "o0002"]}).to_parquet(processed / "product_returns.parquet")

    pipe = tmp_path / "logs" / "pipeline"
    pipe.mkdir(parents=True)
    (pipe / "pipeline_execution_report.json").write_text(json.dumps({
        "summary": {"overall_status": "SUCCESS", "successful_stages": 2, "total_stages": 2, "end_time": "2026-11-26"},
        "stages": {"INGESTION": {"status": "SUCCESS", "result": {"datasets": 3}},
                   "ANOMALY_DETECTION": {"status": "SUCCESS",
                                         "result": {"anomaly_count": 7, "normal_count": 93, "method": "Isolation Forest"}}}}))
    kb = tmp_path / "knowledge_base"
    kb.mkdir()
    (kb / "state.json").write_text(json.dumps({
        "version": 1,
        "datasets": {"product_returns": {"domain": "uploads", "rows": 2, "columns": 2, "quality": "CLEAN", "version": 1}},
        "candidates": [{"dataset_a": "product_returns", "column_a": "order_id", "dataset_b": "olist_orders_dataset",
                        "column_b": "order_id", "status": "pending", "score": 0.97}],
        "history": [{"event": "upload", "dataset": "product_returns"}]}))
    return tmp_path


def test_documents_cover_project(project):
    ids = {d["id"] for d in build_documents(project)}
    assert {"pipeline", "dataset:olist_orders_dataset", "upload:product_returns", "uploads", "evolution",
            "link_model", "about"} <= ids


def test_value_index_counts_pandas3_strings(project):
    hits = dict(ValueIndex(project).find("how many orders were canceled"))
    assert ("olist_orders_dataset", "order_status", 5, 50) in hits["canceled"]


def test_value_answers(project):
    bot = ProjectAssistant(project)
    ans = bot.ask("how many customers are in SP")["answer"]
    assert "customer_state" in ans and "25 of 40" in ans


def test_dataset_columns_by_short_name(project):
    res = ProjectAssistant(project).ask("what columns does the orders dataset have")
    assert "order_status" in res["answer"]
    assert res["sources"][0]["title"] == "Dataset: olist_orders_dataset"


def test_upload_links(project):
    ans = ProjectAssistant(project).ask("what links were found for product_returns")["answer"]
    assert "order_id → olist_orders_dataset.order_id" in ans


def test_pipeline_and_failures(project):
    ans = ProjectAssistant(project).ask("did any pipeline stage fail")["answer"]
    assert "2 of 2" in ans and "No stage failed" in ans


def test_unknown_question_is_honest(project):
    res = ProjectAssistant(project).ask("what is the weather in Paris")
    assert "couldn't find" in res["answer"] and res["sources"] == []


def test_greeting(project):
    assert "Aurora" in ProjectAssistant(project).ask("hi")["answer"]


def test_live_facts_are_searchable(project):
    bot = ProjectAssistant(project, live_facts={"health_text": "All services operational",
                                                "health": [["Ingest", "OK"]], "datasets": 3, "records": 92})
    assert "All services operational" in bot.ask("is the system healthy?")["answer"]


def test_gemini_failure_falls_back(project, monkeypatch):
    bot = ProjectAssistant(project)
    monkeypatch.setattr(bot, "_gemini", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    res = bot.ask("how many orders were canceled", gemini_key="fake")
    assert res["mode"] == "local" and "Gemini unavailable" in res["answer"]


def test_helpers():
    assert _stem("failed") == "fail" and _stem("orders") == "order"
    text = "First sentence here. Something unrelated entirely. No stage failed. Another line follows."
    assert "No stage failed" in _best_sentences(text, "did any stage fail", 2)


def test_anomaly_reasons_and_order_lookup(project):
    pipe = project / "logs" / "pipeline"
    pd.DataFrame({"order_id": ["aaaaaaaabbbbbbbbccccccccdddddddd"], "anomaly_score": [-0.2],
                  "anomaly_type": ["Late delivery"], "severity": ["High"],
                  "explanation": ["It arrived 40.0 days after the estimated delivery date."]}
                 ).to_csv(pipe / "olist_anomaly_investigation.csv", index=False)
    (pipe / "olist_anomaly_explanations.json").write_text(json.dumps(
        {"types": {"Late delivery": 1}, "severity": {"High": 1},
         "integrity": {"issues": 2, "by_issue": {"Approval before purchase": 2}, "missed_by_model": 2}}))
    bot = ProjectAssistant(project)
    ans = bot.ask("why is order aaaaaaaabbbbbbbbccccccccdddddddd unusual")["answer"]
    assert "Late delivery" in ans and "40.0 days" in ans
    ans = bot.ask("why were orders flagged?")["answer"]
    assert "Late delivery 1 order" in ans and "2 impossible records" in ans
