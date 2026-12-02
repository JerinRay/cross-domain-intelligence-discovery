"""Intelligence page: why each order was flagged (explainable anomaly detection).

Reads what the pipeline writes:
    logs/pipeline/olist_anomaly_investigation.csv   flagged orders + anomaly_type, severity, explanation
    logs/pipeline/olist_anomaly_explanations.json   summary + the "typical order" baseline
    logs/pipeline/olist_data_integrity_issues.csv   impossible records found by the integrity rules

If the CSV is from an older run (no explanation column), the explanations are computed
here from the orders table, so the panel works before the pipeline is run again.
"""
import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

GOLD = "#e9b765"
SEVERITY_COLORS = {"High": "#ff7b7b", "Medium": "#f5c26b", "Low": "#7fd6a8"}
FEATURE_LABELS = {
    "purchase_hour": "Purchase time",
    "approval_delay_hours": "Payment approval time",
    "delivery_duration_days": "Delivery time",
    "delivery_delay_days": "Arrival vs. estimate",
}

CSS = """
<style>
.ax-chips{display:flex;flex-wrap:wrap;gap:8px;margin:2px 0 10px}
.ax-chip{padding:5px 12px;border-radius:999px;font-size:13px;color:#f3efe6;border:1px solid rgba(255,255,255,.12);
  background:rgba(255,255,255,.04)}
.ax-chip b{margin-left:6px}
.ax-dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
.ax-why{border:1px solid rgba(233,183,101,.35);background:rgba(233,183,101,.06);border-radius:14px;
  padding:12px 16px;margin:6px 0 10px;color:#f1ede4;line-height:1.55;font-size:14.5px}
.ax-why .ax-tag{display:inline-block;font-size:11.5px;padding:2px 9px;border-radius:999px;margin-right:6px;
  color:#1d1406;font-weight:700}
.ax-list{max-height:360px;overflow-y:auto;display:flex;flex-direction:column;gap:8px;padding-right:4px}
.ax-list::-webkit-scrollbar{width:6px}.ax-list::-webkit-scrollbar-thumb{background:rgba(233,183,101,.35);border-radius:3px}
.ax-item{border:1px solid rgba(255,255,255,.08);background:rgba(255,255,255,.03);border-radius:12px;padding:9px 12px}
.ax-item .ax-top{display:flex;align-items:center;gap:8px;font-size:12.5px;color:#a7a399;margin-bottom:3px}
.ax-item .ax-type{color:#f5cd86;font-weight:700}
.ax-item code{font-size:11.5px;color:#cfcabd;background:rgba(0,0,0,.25);padding:1px 5px;border-radius:5px}
.ax-item .ax-txt{font-size:13.5px;color:#f1ede4;line-height:1.5}
.ax-err{border:1px solid rgba(255,123,123,.35);background:rgba(255,123,123,.07);border-radius:14px;
  padding:10px 14px;color:#f1ede4;font-size:14px;margin:4px 0 8px}
</style>
"""


def _mtime(path):
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


@st.cache_data(show_spinner="Explaining flagged orders…")
def _load(root_str, csv_m, json_m, orders_m):
    """Returns (flagged orders with explanations, baseline dict, integrity summary, integrity frame)."""
    root = Path(root_str)
    pipe = root / "logs" / "pipeline"
    frame = pd.read_csv(pipe / "olist_anomaly_investigation.csv")
    summary = {}
    if (pipe / "olist_anomaly_explanations.json").exists():
        try:
            summary = json.loads((pipe / "olist_anomaly_explanations.json").read_text())
        except Exception:
            summary = {}
    baseline = summary.get("baseline", {})
    integrity = summary.get("integrity", {})
    issues = pd.read_csv(pipe / "olist_data_integrity_issues.csv") \
        if (pipe / "olist_data_integrity_issues.csv").exists() else pd.DataFrame()

    if "explanation" not in frame.columns or not baseline:
        # older run: compute here from the orders table
        from src.anomaly_detection.anomaly_reasons import AnomalyReasoner, find_integrity_issues
        from src.anomaly_detection.feature_builder import EcommerceFeatureBuilder

        orders_path = root / "datasets" / "processed" / "olist" / "olist_orders_dataset.parquet"
        orders = pd.read_parquet(orders_path)
        features = EcommerceFeatureBuilder().build_features(orders)
        explainer = AnomalyReasoner().fit(features)
        baseline = explainer.baseline
        frame = explainer.explain_frame(frame.drop(columns=[c for c in ("anomaly_type", "severity", "primary_factor",
                                                                         "explanation") if c in frame.columns]))
        issues = find_integrity_issues(orders, features)
        flagged = set(frame.get("row_index", pd.Series(dtype=str)).astype(str))
        integrity = {"issues": int(len(issues)),
                     "missed_by_model": int((~issues["row_index"].astype(str).isin(flagged)).sum())}
    return frame, baseline, integrity, issues


def _type_chart(frame):
    counts = frame["anomaly_type"].value_counts().sort_values()
    fig = go.Figure(go.Bar(
        x=counts.values, y=counts.index, orientation="h", marker=dict(color=GOLD, line=dict(width=0)),
        text=[f"{v:,}" for v in counts.values], textposition="outside", textfont=dict(color="#f3efe6", size=12),
        hovertemplate="%{y}: %{x:,} orders<extra></extra>"))
    fig.update_layout(
        height=max(170, 38 * len(counts) + 40), margin=dict(l=4, r=40, t=4, b=4), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,.06)", zeroline=False,
                   range=[0, float(counts.max()) * 1.22], tickfont=dict(size=11, color="#a7a399")),
        yaxis=dict(tickfont=dict(size=13, color="#f3efe6")),
        hoverlabel=dict(bgcolor="rgba(16,18,28,.95)", bordercolor=GOLD, font=dict(color="#f3efe6")))
    return fig


def _factor_chart(row, baseline):
    """How rare each of this order's values is (0 % = completely typical, 100 % = rarest)."""
    from src.anomaly_detection.anomaly_reasons import AnomalyReasoner

    ex = AnomalyReasoner.from_dict(baseline)
    names, rarity, hover = [], [], []
    for col in baseline:
        f = ex.factor(col, row.get(col))
        if not f:
            continue
        label = FEATURE_LABELS.get(col, col.replace("_", " "))
        names.append(label)
        rarity.append(max(0.0, (f["tail"] - 0.5) * 200))          # 50th percentile -> 0, extreme -> 100
        hover.append(f"{label}<br>this order: {f['value']:,.2f}<br>typical: {f['median']:,.2f}")
    if not names:
        return None
    colors = ["#ff7b7b" if r >= 96 else "#f5c26b" if r >= 80 else "#6f7487" for r in rarity]
    fig = go.Figure(go.Bar(
        x=rarity, y=names, orientation="h", marker=dict(color=colors), customdata=hover,
        text=[f"{r:.0f}" for r in rarity], textposition="outside", textfont=dict(color="#f3efe6"),
        hovertemplate="%{customdata}<br>how unusual: %{x:.0f}/100<extra></extra>"))
    fig.update_layout(
        height=60 + 40 * len(names), margin=dict(l=4, r=30, t=4, b=4), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, 108], showgrid=True, gridcolor="rgba(255,255,255,.06)", zeroline=False,
                   tickfont=dict(size=11, color="#a7a399"),
                   title=dict(text="how unusual (0 = typical, 100 = rarest)", font=dict(size=11, color="#a7a399"))),
        yaxis=dict(tickfont=dict(size=13, color="#f3efe6"), autorange="reversed"),
        hoverlabel=dict(bgcolor="rgba(16,18,28,.95)", bordercolor=GOLD, font=dict(color="#f3efe6")))
    return fig


def render_anomaly_explanations(root, glass_panel, panel_header):
    root = Path(root)
    pipe = root / "logs" / "pipeline"
    csv = pipe / "olist_anomaly_investigation.csv"
    if not csv.exists():
        return
    st.markdown(CSS, unsafe_allow_html=True)
    orders_path = root / "datasets" / "processed" / "olist" / "olist_orders_dataset.parquet"
    try:
        frame, baseline, integrity, issues = _load(str(root), _mtime(csv), _mtime(pipe / "olist_anomaly_explanations.json"),
                                                   _mtime(orders_path))
    except Exception as exc:
        with glass_panel("ax_main"):
            panel_header("✧", "Why were these orders flagged?")
            st.info("Explanations are not available yet. Run `python -m src.anomaly_detection.anomaly_reasons` "
                    f"or the pipeline. ({type(exc).__name__}: {exc})")
        return
    if frame.empty:
        return
    id_col = "order_id" if "order_id" in frame.columns else "row_index"
    frame = frame.sort_values("anomaly_score") if "anomaly_score" in frame.columns else frame

    # ---------------- overview
    with glass_panel("ax_main"):
        panel_header("✧", "Why were these orders flagged?",
                     subtitle="Each flagged order is compared with the typical order; the reason is written in "
                              "plain words. Anomaly means unusual, not confirmed fraud.")
        sev = frame["severity"].value_counts()
        chips = "".join(
            f'<span class="ax-chip"><span class="ax-dot" style="background:{SEVERITY_COLORS[s]}"></span>{s} severity'
            f'<b>{int(sev.get(s, 0)):,}</b></span>' for s in ("High", "Medium", "Low"))
        if integrity.get("issues"):
            chips += (f'<span class="ax-chip"><span class="ax-dot" style="background:#ff7b7b"></span>'
                      f'Impossible records<b>{integrity["issues"]:,}</b></span>')
        st.markdown(f'<div class="ax-chips">{chips}</div>', unsafe_allow_html=True)

        left, right = st.columns([1, 1.35], gap="large")
        with left:
            st.markdown("**Flagged orders by reason**")
            st.plotly_chart(_type_chart(frame), width="stretch", config={"displayModeBar": False}, key="ax_types")
        with right:
            types = ["All reasons"] + frame["anomaly_type"].value_counts().index.tolist()
            pick = st.selectbox("Show", types, key="ax_type_pick")
            shown = frame if pick == "All reasons" else frame[frame["anomaly_type"] == pick]
            items = "".join(
                f'<div class="ax-item"><div class="ax-top"><span class="ax-dot" style="background:'
                f'{SEVERITY_COLORS.get(r["severity"], GOLD)}"></span><span class="ax-type">{escape(str(r["anomaly_type"]))}'
                f'</span>· {escape(str(r["severity"]))} · <code title="{escape(str(r[id_col]))}">'
                f'{escape(str(r[id_col])[:14])}…</code></div><div class="ax-txt">{escape(str(r["explanation"]))}</div></div>'
                for r in shown.head(100).to_dict("records"))
            st.markdown(f'<div class="ax-list">{items}</div>', unsafe_allow_html=True)
            st.caption(f"{len(shown):,} orders, most unusual first"
                       + (" (showing the top 100; pick one below to inspect it)." if len(shown) > 100 else "."))

    # ---------------- one order in detail
    with glass_panel("ax_detail"):
        panel_header("◎", "Inspect one order", subtitle="Pick an order to see how far each of its values is from "
                                                        "the typical order.")
        ids = shown[id_col].astype(str).head(300).tolist() or frame[id_col].astype(str).head(300).tolist()
        chosen = st.selectbox("Order", ids, key="ax_order_pick")
        row = frame[frame[id_col].astype(str) == chosen].iloc[0].to_dict()
        color = SEVERITY_COLORS.get(row.get("severity"), GOLD)
        st.markdown(
            f'<div class="ax-why"><span class="ax-tag" style="background:{color}">{escape(str(row.get("severity")))}'
            f'</span><span class="ax-tag" style="background:{GOLD}">{escape(str(row.get("anomaly_type")))}</span>'
            f'<br>{escape(str(row.get("explanation")))}</div>', unsafe_allow_html=True)
        fig = _factor_chart(row, baseline)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="ax_factors")
        extra = {k: row.get(k) for k in ("order_status", "order_purchase_timestamp") if k in row}
        if "anomaly_score" in row:
            extra["anomaly score"] = f"{float(row['anomaly_score']):.3f} (lower = more unusual)"
        if extra:
            st.caption(" · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in extra.items()))

    # ---------------- data-integrity rules
    if integrity.get("issues"):
        with glass_panel("ax_integrity"):
            panel_header("⚠", "Impossible records (data-integrity rules)")
            st.markdown(
                f'<div class="ax-err"><b>{integrity["issues"]:,}</b> orders have time running backwards (approved or '
                f'delivered before they were bought). <b>{integrity.get("missed_by_model", 0):,}</b> of them were not '
                'flagged by Isolation Forest, because a few hours or days off does not look extreme to the model; '
                'the rules catch every one.</div>', unsafe_allow_html=True)
            if not issues.empty:
                cols = [c for c in (id_col, "issue", "explanation") if c in issues.columns]
                st.dataframe(issues[cols].head(500), width="stretch", height=240, hide_index=True,
                             column_config={id_col: st.column_config.TextColumn("Order", width="medium"),
                                            "issue": st.column_config.TextColumn("Problem", width="medium"),
                                            "explanation": st.column_config.TextColumn("Details", width="large")})
                st.download_button("Download impossible records", issues.to_csv(index=False).encode(),
                                   file_name="olist_data_integrity_issues.csv", mime="text/csv", key="ax_dl")
