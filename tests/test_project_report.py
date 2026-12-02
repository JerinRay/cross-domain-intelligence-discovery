"""Tests for the PDF project report."""
import json

import pandas as pd
import pytest

PdfReader = pytest.importorskip("pypdf").PdfReader

from src.reporting.project_report import build_report, clean


def _text(pdf_path):
    return " ".join(" ".join(page.extract_text() for page in PdfReader(pdf_path).pages).split())


def test_clean_escapes_and_replaces_glyphs():
    assert clean("a → b ★ <x> & y") == "a -&gt; b  stars &lt;x&gt; &amp; y"


def test_empty_project_still_builds(tmp_path):
    out = tmp_path / "r.pdf"
    pdf = build_report(tmp_path, out)
    assert pdf[:4] == b"%PDF" and out.exists()
    text = _text(out)
    assert "Executive summary" in text and "pipeline report is not available" in text


def test_report_contains_project_numbers(tmp_path):
    logs = tmp_path / "logs"
    (logs / "pipeline").mkdir(parents=True)
    (logs / "pipeline" / "pipeline_execution_report.json").write_text(json.dumps({
        "summary": {"overall_status": "SUCCESS", "successful_stages": 6, "total_stages": 6},
        "stages": {"ANOMALY_DETECTION": {"status": "SUCCESS", "result": {
            "anomaly_count": 20, "normal_count": 980, "total_records": 1000, "method": "Isolation Forest"}}}}))
    (logs / "pipeline" / "olist_anomaly_explanations.json").write_text(json.dumps({
        "types": {"Late delivery": 15, "Slow payment approval": 5}, "integrity": {"issues": 2, "missed_by_model": 2},
        "examples": [{"id": "abc123", "type": "Late delivery", "severity": "High",
                      "explanation": "It arrived 40.0 days after the estimated delivery date."}]}))
    (logs / "graph_intelligence").mkdir()
    (logs / "graph_intelligence" / "graph_intelligence.json").write_text(json.dumps({
        "nodes": 100, "edges": 150, "risk_counts": {"High": 1, "Low": 3},
        "concentration": {"top_1pct_sellers_revenue_share": 0.4, "top_10pct_products_sales_share": 0.5},
        "baseline": {"late_rate": 0.07, "review": 4.1, "repeat_customers": 3, "customers": 50},
        "top_sellers": [{"id": "s" * 32, "influence_score": 100, "orders": 40, "revenue": 5000.0, "customers": 38,
                         "review": 4.2, "risk_level": "Low"}],
        "top_products": [], "risky_sellers": [{"id": "b" * 32, "risk_level": "High", "orders": 30,
                                               "reason": "Late on 40% of 30 delivered orders (all sellers: 7%)"}]}))
    processed = tmp_path / "datasets" / "processed"
    processed.mkdir(parents=True)
    pd.DataFrame({"a": range(7)}).to_parquet(processed / "orders.parquet")
    out = tmp_path / "r.pdf"
    build_report(tmp_path, out, author="Test Author")
    text = _text(out)
    for expected in ("Prepared by Test Author", "6 of 6 stages succeeded", "flagged 20 of 1,000 orders",
                     "late delivery (15 orders", "Late on 40% of 30 delivered orders", "2 impossible records",
                     "orders"):
        assert expected in text, expected
