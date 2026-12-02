"""Tests for the plain-language anomaly explainer and the data-integrity rules."""
import json

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection.anomaly_reasons import (AnomalyReasoner, explain_and_save, find_integrity_issues,
                                                     fmt_days, fmt_hours)


@pytest.fixture()
def features():
    rng = np.random.default_rng(0)
    n = 5000
    hours = rng.choice(24, n, p=np.r_[[0.004] * 6, [0.976 / 18] * 18])
    return pd.DataFrame({
        "purchase_hour": hours,
        "approval_delay_hours": np.exp(rng.normal(np.log(0.35), 0.8, n)),
        "delivery_duration_days": rng.gamma(4.0, 3.0, n) + 1.5,
        "delivery_delay_days": rng.normal(-10, 5, n),
    })


@pytest.fixture()
def explainer(features):
    return AnomalyReasoner().fit(features)


def test_formatting():
    assert fmt_hours(0.5) == "30 minutes" and fmt_hours(5) == "5.0 hours" and fmt_hours(72) == "3.0 days"
    assert fmt_days(0.5) == "12.0 hours" and fmt_days(-3) == "3.0 days"


def test_late_delivery_is_the_reason(explainer):
    out = explainer.explain({"purchase_hour": 14, "approval_delay_hours": 0.3,
                             "delivery_duration_days": 70, "delivery_delay_days": 40})
    assert out["anomaly_type"] == "Late delivery"
    assert out["primary_factor"] == "delivery_delay_days"
    assert "after the estimated delivery date" in out["explanation"]
    assert "Delivery took 70.0 days" in out["explanation"]


def test_slow_approval(explainer):
    out = explainer.explain({"purchase_hour": 14, "approval_delay_hours": 96,
                             "delivery_duration_days": 12, "delivery_delay_days": -10})
    assert out["anomaly_type"] == "Slow payment approval"
    assert "4.0 days" in out["explanation"] and "minutes" in out["explanation"]


def test_odd_hour(explainer):
    out = explainer.explain({"purchase_hour": 3, "approval_delay_hours": 0.35,
                             "delivery_duration_days": 12, "delivery_delay_days": -10})
    assert out["anomaly_type"] == "Odd purchase time"
    assert "03:00" in out["explanation"]


def test_data_error_leads(explainer):
    out = explainer.explain({"purchase_hour": 14, "approval_delay_hours": 0.3,
                             "delivery_duration_days": -2, "delivery_delay_days": -30})
    assert out["anomaly_type"] == "Delivered before purchase"
    assert "data-entry or clock error" in out["explanation"]


def test_typical_values_give_combination(explainer):
    out = explainer.explain({"purchase_hour": 14, "approval_delay_hours": 0.35,
                             "delivery_duration_days": 13, "delivery_delay_days": -10})
    assert out["anomaly_type"] == "Unusual combination"


def test_missing_values(explainer):
    out = explainer.explain({"purchase_hour": None, "approval_delay_hours": float("nan")})
    assert out["anomaly_type"] in ("Unexplained", "Unusual combination")


def test_explain_frame_severity(explainer):
    report = pd.DataFrame({"anomaly_score": [-0.3, -0.2, -0.1],
                           "purchase_hour": [14, 3, 14], "approval_delay_hours": [96, 0.3, 0.3],
                           "delivery_duration_days": [12, 12, 70], "delivery_delay_days": [-10, -10, 40]})
    out = explainer.explain_frame(report)
    assert list(out["severity"]) == ["High", "Medium", "Low"]
    assert {"anomaly_type", "primary_factor", "explanation"} <= set(out.columns)


def test_integrity_rules_and_files(features, tmp_path):
    orders = pd.DataFrame({"order_id": [f"o{i}" for i in range(len(features))]})
    features = features.copy()
    features.loc[5, "approval_delay_hours"] = -3.0
    features.loc[9, "delivery_duration_days"] = -1.5
    issues = find_integrity_issues(orders, features)
    assert set(issues["order_id"]) == {"o5", "o9"}
    assert set(issues["issue"]) == {"Approval before purchase", "Delivered before purchase"}

    report = pd.DataFrame({"row_index": ["1", "5"], "order_id": ["o1", "o5"], "anomaly_score": [-0.2, -0.1]})
    report = pd.concat([report, features.loc[[1, 5]].reset_index(drop=True)], axis=1)
    csv = tmp_path / "olist_anomaly_investigation.csv"
    explained, summary = explain_and_save(report, features, csv, tmp_path / "summary.json", original=orders)
    assert "explanation" in pd.read_csv(csv).columns
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["integrity"]["issues"] == 2 and saved["integrity"]["missed_by_model"] == 1
    assert (tmp_path / "olist_data_integrity_issues.csv").exists()
    assert set(saved["baseline"]) == set(features.columns)


def test_baseline_roundtrip(explainer):
    again = AnomalyReasoner.from_dict(json.loads(json.dumps(explainer.to_dict())))
    row = {"purchase_hour": 14, "approval_delay_hours": 96, "delivery_duration_days": 12, "delivery_delay_days": -10}
    assert again.explain(row)["explanation"] == explainer.explain(row)["explanation"]
