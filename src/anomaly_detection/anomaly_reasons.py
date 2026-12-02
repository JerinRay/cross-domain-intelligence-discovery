"""
Plain-language explanations for Isolation Forest anomalies.

Isolation Forest says *that* an order is unusual, not *why*. The explainer compares
each flagged order with the typical order (the baseline: medians and percentiles of
every feature over all orders) and writes the reason in words, for example:

    "Delivery took 61 days; a typical order takes 10.2 days (slower than 99.6% of orders)."

For every flagged order it adds:
    anomaly_type    Late delivery, Slow delivery, Slow payment approval, Odd purchase time, ...
    severity        High / Medium / Low (by anomaly score among the flagged orders)
    primary_factor  the feature that is most out of line
    explanation     one to three sentences

Run on an existing anomaly file (no full pipeline run needed):

    python -m src.anomaly_detection.anomaly_reasons
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

QUANTILES = np.linspace(0, 1, 201)          # 0.5 % steps, enough for "slower than 99.5 % of orders"
MIN_Z = 2.0                                  # a value is "out of line" beyond 2 robust standard deviations
MIN_TAIL = 0.90                              # ... and in the outer 10 % of all orders

FEATURES = {
    "purchase_hour": {"label": "purchase time", "unit": "hour"},
    "approval_delay_hours": {"label": "payment approval time", "unit": "hours"},
    "delivery_duration_days": {"label": "delivery time", "unit": "days"},
    "delivery_delay_days": {"label": "arrival vs. estimated date", "unit": "days"},
}

TYPES = {
    ("delivery_delay_days", "high"): "Late delivery",
    ("delivery_delay_days", "low"): "Very early delivery",
    ("delivery_duration_days", "high"): "Slow delivery",
    ("delivery_duration_days", "low"): "Very fast delivery",
    ("approval_delay_hours", "high"): "Slow payment approval",
    ("approval_delay_hours", "low"): "Instant approval",
    ("purchase_hour", "high"): "Odd purchase time",
    ("purchase_hour", "low"): "Odd purchase time",
}


# ------------------------------------------------------------------ formatting
def fmt_hours(h):
    if h is None or not math.isfinite(h):
        return "unknown"
    a = abs(h)
    if a < 1:
        return f"{a * 60:.0f} minutes"
    if a < 48:
        return f"{a:.1f} hours"
    return f"{a / 24:.1f} days"


def fmt_days(d):
    if d is None or not math.isfinite(d):
        return "unknown"
    a = abs(d)
    if a < 1:
        return f"{a * 24:.1f} hours"
    return f"{a:.1f} days"


def _pct(p):
    return f"{min(p, 0.999) * 100:.1f}%"


# ------------------------------------------------------------------ explainer
class AnomalyReasoner:
    """Learns what a typical order looks like and explains how a flagged order differs."""

    def __init__(self, baseline=None):
        self.baseline = baseline or {}

    # ---- fit / save / load
    def fit(self, features):
        """features: the numeric feature table of ALL orders (normal + anomalous)."""
        base = {}
        for col in features.select_dtypes(include="number").columns:
            values = pd.to_numeric(features[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if values.empty:
                continue
            q = np.quantile(values, QUANTILES)
            q25, q50, q75 = np.quantile(values, [0.25, 0.5, 0.75])
            scale = (q75 - q25) / 1.349
            if not scale > 0:
                scale = float(values.std()) or 1.0
            entry = {"median": float(q50), "scale": float(scale), "quantiles": [float(x) for x in q],
                     "count": int(len(values))}
            if col == "purchase_hour":
                share = values.round().astype(int).clip(0, 23).value_counts(normalize=True)
                entry["hour_share"] = {str(h): float(share.get(h, 0.0)) for h in range(24)}
            base[col] = entry
        self.baseline = base
        return self

    def to_dict(self):
        return self.baseline

    @classmethod
    def from_dict(cls, data):
        return cls(dict(data or {}))

    # ---- one feature
    def percentile(self, col, value):
        """Share of all orders with a value below `value` (0..1)."""
        q = self.baseline[col]["quantiles"]
        return float(np.interp(value, q, QUANTILES, left=0.0, right=1.0))

    def factor(self, col, value):
        """How far `value` is from typical, as a dict (or None if the value is missing / unknown feature)."""
        if col not in self.baseline or value is None:
            return None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        b = self.baseline[col]
        if col == "purchase_hour" and "hour_share" in b:
            hour = int(round(value)) % 24
            share = b["hour_share"].get(str(hour), 0.0)
            ratio = share / (1 / 24)
            z = 0.0 if ratio >= 0.5 else min(4.0, 1.5 + (0.5 - ratio) * 5)
            return {"feature": col, "value": value, "median": b["median"], "z": z, "direction": "high",
                    "tail": 1 - share, "share": share}
        z = (value - b["median"]) / b["scale"]
        below = self.percentile(col, value)
        direction = "high" if z >= 0 else "low"
        tail = below if direction == "high" else 1 - below
        return {"feature": col, "value": value, "median": b["median"], "z": float(z), "direction": direction,
                "tail": float(tail)}

    # ---- sentences
    @staticmethod
    def sentence(f):
        col, v, m, d, tail = f["feature"], f["value"], f["median"], f["direction"], f["tail"]
        if col == "purchase_hour":
            return (f"It was placed at {int(round(v)) % 24:02d}:00, an hour when only "
                    f"{f.get('share', 0) * 100:.1f}% of orders are placed.")
        if col == "approval_delay_hours":
            if v < 0:
                return (f"Payment approval is recorded {fmt_hours(v)} before the purchase, which points to a "
                        "data-entry or clock error.")
            if d == "high":
                return (f"Payment approval took {fmt_hours(v)}; a typical order is approved in {fmt_hours(m)} "
                        f"(slower than {_pct(tail)} of orders).")
            return (f"Payment was approved in {fmt_hours(v)}; a typical order takes {fmt_hours(m)} "
                    f"(faster than {_pct(tail)} of orders).")
        if col == "delivery_duration_days":
            if v < 0:
                return (f"Delivery is recorded {fmt_days(v)} before the purchase, which points to a data-entry "
                        "or clock error.")
            if d == "high":
                return (f"Delivery took {fmt_days(v)}; a typical order takes {fmt_days(m)} "
                        f"(slower than {_pct(tail)} of orders).")
            return (f"Delivery took only {fmt_days(v)}; a typical order takes {fmt_days(m)} "
                    f"(faster than {_pct(tail)} of orders).")
        if col == "delivery_delay_days":
            typical = (f"most orders arrive {fmt_days(m)} before the estimate" if m < 0
                       else f"most orders arrive {fmt_days(m)} after the estimate")
            if v > 0:
                return (f"It arrived {fmt_days(v)} after the estimated delivery date; {typical} "
                        f"(later than {_pct(tail)} of orders).")
            if d == "high":
                return (f"It arrived only {fmt_days(v)} before the estimated date; {typical} "
                        f"(later than {_pct(tail)} of orders).")
            return (f"It arrived {fmt_days(v)} before the estimated date; {typical} "
                    f"(earlier than {_pct(tail)} of orders).")
        label = FEATURES.get(col, {}).get("label", col.replace("_", " "))
        word = "higher" if d == "high" else "lower"
        return f"Its {label} is {v:,.2f}; typical is {m:,.2f} ({word} than {_pct(tail)} of records)."

    @staticmethod
    def is_data_error(f):
        return f["feature"] in ("approval_delay_hours", "delivery_duration_days") and f["value"] < 0

    @staticmethod
    def type_of(f):
        if f["feature"] == "approval_delay_hours" and f["value"] < 0:
            return "Approval before purchase"
        if f["feature"] == "delivery_duration_days" and f["value"] < 0:
            return "Delivered before purchase"
        if (f["feature"], f["direction"]) in TYPES:
            return TYPES[(f["feature"], f["direction"])]
        label = FEATURES.get(f["feature"], {}).get("label", f["feature"].replace("_", " "))
        return f"{'High' if f['direction'] == 'high' else 'Low'} {label}"

    # ---- one order
    def explain(self, row):
        """row: mapping feature -> value. Returns anomaly_type, primary_factor, explanation, factors."""
        factors = [f for f in (self.factor(c, row.get(c)) for c in self.baseline) if f]
        # rarest first (z alone over-ranks skewed features such as approval time); data errors always lead
        factors.sort(key=lambda f: (not self.is_data_error(f), -round(min(f["tail"], 0.999), 3), -abs(f["z"])))
        strong = [f for f in factors
                  if self.is_data_error(f) or (abs(f["z"]) >= MIN_Z and f["tail"] >= MIN_TAIL)][:3]
        if strong:
            lead = strong[0]
            late = next((f for f in strong if f["feature"] == "delivery_delay_days" and f["value"] > 0), None)
            if late is not None and not self.is_data_error(lead):     # what the customer felt: it came late
                lead = late
                strong = [late] + [f for f in strong if f is not late]
            text = " ".join(self.sentence(f) for f in strong)
            return {"anomaly_type": self.type_of(lead), "primary_factor": lead["feature"],
                    "explanation": text, "factors": factors}
        if factors:
            top = factors[:2]
            names = " and ".join(FEATURES.get(f["feature"], {}).get("label", f["feature"]) for f in top)
            return {"anomaly_type": "Unusual combination", "primary_factor": top[0]["feature"],
                    "explanation": (f"No single value is extreme, but the combination of {names} is rare. "
                                    + self.sentence(top[0])),
                    "factors": factors}
        return {"anomaly_type": "Unexplained", "primary_factor": "", "explanation":
                "The feature values for this order are missing, so no reason can be given.", "factors": []}

    # ---- whole report
    def explain_frame(self, report):
        """Adds anomaly_type, severity, primary_factor and explanation columns to an anomaly report."""
        out = report.copy()
        if out.empty:
            for c in ("anomaly_type", "severity", "primary_factor", "explanation"):
                out[c] = pd.Series(dtype="object")
            return out
        results = [self.explain(r) for r in out.to_dict("records")]
        out["anomaly_type"] = [r["anomaly_type"] for r in results]
        out["primary_factor"] = [r["primary_factor"] for r in results]
        out["explanation"] = [r["explanation"] for r in results]
        if "anomaly_score" in out.columns:
            rank = pd.to_numeric(out["anomaly_score"], errors="coerce").rank(pct=True, method="first")
            out["severity"] = np.select([rank <= 1 / 3, rank <= 2 / 3], ["High", "Medium"], "Low")
        else:
            out["severity"] = "Medium"
        return out


# ------------------------------------------------------------------ integrity rules
INTEGRITY_RULES = [
    # (feature, check, issue name, sentence)
    ("approval_delay_hours", lambda v: v < 0, "Approval before purchase",
     lambda v: f"Payment approval is recorded {fmt_hours(v)} before the purchase."),
    ("delivery_duration_days", lambda v: v < 0, "Delivered before purchase",
     lambda v: f"Delivery is recorded {fmt_days(v)} before the purchase."),
]


def find_integrity_issues(original, features, id_col="order_id"):
    """Impossible records (time running backwards). Isolation Forest can miss these when the error is
    small, because a value a few hours off does not look extreme; a rule catches every one."""
    rows = []
    for col, check, name, say in INTEGRITY_RULES:
        if col not in features.columns:
            continue
        values = pd.to_numeric(features[col], errors="coerce")
        for idx in values[values.notna() & values.map(lambda v: check(v) if pd.notna(v) else False)].index:
            rows.append({"row_index": str(idx),
                         id_col: original.at[idx, id_col] if id_col in original.columns else str(idx),
                         "issue": name, "feature": col, "value": float(values[idx]),
                         "explanation": say(float(values[idx])) + " This is impossible, so the record has a "
                                                                  "data-entry or clock error."})
    return pd.DataFrame(rows, columns=["row_index", id_col, "issue", "feature", "value", "explanation"])


# ------------------------------------------------------------------ summary + files
def summarize(explained, baseline, top=10):
    """Small JSON-friendly summary used by the dashboard and the assistant."""
    if explained.empty:
        return {"generated_at": datetime.now(timezone.utc).isoformat(), "flagged": 0, "types": {},
                "severity": {}, "factors": {}, "typical": {}, "examples": []}
    id_col = "order_id" if "order_id" in explained.columns else "row_index"
    worst = explained.sort_values("anomaly_score").head(top) if "anomaly_score" in explained.columns \
        else explained.head(top)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "flagged": int(len(explained)),
        "types": {k: int(v) for k, v in explained["anomaly_type"].value_counts().items()},
        "severity": {k: int(v) for k, v in explained["severity"].value_counts().items()},
        "factors": {k: int(v) for k, v in explained["primary_factor"].value_counts().items() if k},
        "typical": {c: b["median"] for c, b in baseline.items()},
        "examples": [{"id": str(r.get(id_col, "")), "type": r["anomaly_type"], "severity": r["severity"],
                      "score": float(r.get("anomaly_score", 0) or 0), "explanation": r["explanation"]}
                     for r in worst.to_dict("records")],
    }


def explain_and_save(report, features, csv_path, summary_path, original=None):
    """Pipeline helper: explain `report`, overwrite the CSV, write the summary + baseline JSON.
    With `original` (the orders table) it also runs the integrity rules and writes
    <csv folder>/olist_data_integrity_issues.csv."""
    explainer = AnomalyReasoner().fit(features)
    explained = explainer.explain_frame(report)
    explained.to_csv(csv_path, index=False)
    summary = summarize(explained, explainer.baseline)
    if original is not None:
        issues = find_integrity_issues(original, features)
        issues_path = Path(csv_path).parent / "olist_data_integrity_issues.csv"
        issues.to_csv(issues_path, index=False)
        flagged = set(map(str, report.get("row_index", pd.Series(dtype=str))))
        summary["integrity"] = {
            "issues": int(len(issues)),
            "by_issue": {k: int(v) for k, v in issues["issue"].value_counts().items()},
            "missed_by_model": int((~issues["row_index"].astype(str).isin(flagged)).sum()),
            "file": issues_path.name,
            "examples": issues.head(5).to_dict("records"),
        }
    summary["baseline"] = explainer.to_dict()
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(json.dumps(summary, indent=2))
    return explained, summary


def main(root=None):
    from src.anomaly_detection.feature_builder import EcommerceFeatureBuilder

    root = Path(root or Path(__file__).resolve().parents[2])
    orders_path = root / "datasets" / "processed" / "olist" / "olist_orders_dataset.parquet"
    csv_path = root / "logs" / "pipeline" / "olist_anomaly_investigation.csv"
    summary_path = root / "logs" / "pipeline" / "olist_anomaly_explanations.json"
    for p in (orders_path, csv_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run the pipeline first: python -m src.pipeline.run")
    report = pd.read_csv(csv_path)
    report = report.drop(columns=[c for c in ("anomaly_type", "severity", "primary_factor", "explanation")
                                  if c in report.columns])
    orders = pd.read_parquet(orders_path)
    features = EcommerceFeatureBuilder().build_features(orders)
    explained, summary = explain_and_save(report, features, csv_path, summary_path, original=orders)
    print(f"Explained {summary['flagged']:,} flagged orders -> {csv_path}")
    for name, count in summary["types"].items():
        print(f"  {name:<28}{count:>7,}")
    integ = summary.get("integrity", {})
    if integ:
        print(f"\nData-integrity rules: {integ['issues']:,} impossible records "
              f"({integ['missed_by_model']:,} not flagged by Isolation Forest) -> {integ['file']}")
    if summary["examples"]:
        ex = summary["examples"][0]
        print(f"\nMost unusual order {ex['id']} ({ex['type']}, {ex['severity']}):\n  {ex['explanation']}")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Add plain-language reasons to the anomaly results.")
    parser.add_argument("--root", default=None, help="project root (default: this project)")
    main(parser.parse_args().root)
