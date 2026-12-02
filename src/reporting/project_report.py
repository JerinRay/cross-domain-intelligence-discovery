"""
One-click PDF report of the whole project, built from the files the pipeline writes.

    python -m src.reporting.project_report                    # -> logs/reports/project_report.pdf
    python -m src.reporting.project_report --out my.pdf

Sections (each one is skipped with a note when its input file is missing):
    cover with headline numbers, executive summary, pipeline, datasets, anomaly detection
    (reasons, most unusual orders, impossible records), knowledge graph and graph intelligence
    (influence, seller risk), cross-domain discovery and the self-evolving graph (uploads,
    link-discovery evaluation), method notes and limitations.
"""
import io
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, NextPageTemplate, PageBreak, PageTemplate,  # noqa: E402
                                Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.doctemplate import BaseDocTemplate  # noqa: E402
from reportlab.platypus.frames import Frame  # noqa: E402

TITLE = "An Autonomous Cross-Domain Intelligence Discovery and Self-Evolving Knowledge Graph Framework"
SHORT = "Cross-Domain Intelligence"
INK = colors.HexColor("#1b1c24")
MUTED = colors.HexColor("#6b6f7d")
GOLD = colors.HexColor("#b8873a")
GOLD_LIGHT = colors.HexColor("#f6ecd8")
DARK = colors.HexColor("#12131b")
LINE = colors.HexColor("#e3ddd0")
RED = colors.HexColor("#c0392b")
MPL_GOLD, MPL_DARK, MPL_GREY = "#c9973f", "#1b1c24", "#9aa0ad"
PAGE_W, PAGE_H = A4
MARGIN = 18 * mm

STAGE_NAMES = {"INGESTION": "Ingestion", "DATA_UNDERSTANDING": "Data understanding", "DATA_DISCOVERY": "Data discovery",
               "ANOMALY_DETECTION": "Anomaly detection", "NLP_PROCESSING": "NLP processing",
               "KNOWLEDGE_GRAPH": "Knowledge graph"}


# ------------------------------------------------------------------ helpers
def _json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def _n(x, digits=0):
    try:
        return f"{float(x):,.{digits}f}"
    except (TypeError, ValueError):
        return str(x) if x is not None else "-"


def _pct(x, digits=1):
    try:
        return f"{float(x) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "-"


_REPL = {"→": "->", "←": "<-", "★": " stars", "≈": "~", "—": "-", "–": "-", "•": "-", "✓": "OK", "…": "..."}


def clean(text):
    """Escape for reportlab Paragraph markup and replace glyphs the built-in fonts lack."""
    text = str(text)
    for k, v in _REPL.items():
        text = text.replace(k, v)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"[^\x09\x0a\x0d\x20-\x7e\xa0-\xff]", "", text)


def _short(x, n=10):
    x = str(x)
    return x if len(x) <= n + 1 else x[:n] + "..."


# ------------------------------------------------------------------ styles
def _styles():
    base = getSampleStyleSheet()
    s = {
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=17, leading=21,
                             textColor=INK, spaceBefore=4, spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=16,
                             textColor=GOLD, spaceBefore=10, spaceAfter=5),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica", fontSize=10, leading=14.5,
                               textColor=INK, spaceAfter=6, alignment=TA_LEFT),
        "small": ParagraphStyle("small", parent=base["BodyText"], fontName="Helvetica", fontSize=8.5, leading=11.5,
                                textColor=MUTED, spaceAfter=4),
        "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.5, leading=11, textColor=INK),
        "cellb": ParagraphStyle("cellb", fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=colors.white),
        "bullet": ParagraphStyle("bullet", parent=base["BodyText"], fontName="Helvetica", fontSize=10, leading=14.5,
                                 textColor=INK, leftIndent=12, bulletIndent=2, spaceAfter=3),
        "kpi_v": ParagraphStyle("kpi_v", fontName="Helvetica-Bold", fontSize=17, leading=20, textColor=colors.white),
        "kpi_l": ParagraphStyle("kpi_l", fontName="Helvetica", fontSize=8.5, leading=11,
                                textColor=colors.HexColor("#d9cdb4")),
        "note": ParagraphStyle("note", parent=base["BodyText"], fontName="Helvetica-Oblique", fontSize=9,
                               leading=12.5, textColor=MUTED, spaceAfter=6),
    }
    return s


def _table(rows, widths, header=True, align_right=()):
    st = _styles()
    data = []
    for i, row in enumerate(rows):
        style = st["cellb"] if header and i == 0 else st["cell"]
        data.append([Paragraph(clean(c), style) for c in row])
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    cmds = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
    ]
    if header:
        cmds += [("BACKGROUND", (0, 0), (-1, 0), DARK)]
    for r in range(1 if header else 0, len(rows)):
        if r % 2 == 0:
            cmds.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#faf7f0")))
    for c in align_right:
        cmds.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(cmds))
    return t


def _bullets(items):
    st = _styles()
    return [Paragraph(clean(x), st["bullet"], bulletText="-") for x in items]


def _fig(fig, width_mm=170):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    img = Image(buf)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width_mm * mm
    img.drawHeight = width_mm * mm * ratio
    return img


def _ax_style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cfc8b8")
    ax.spines["bottom"].set_color("#cfc8b8")
    ax.tick_params(colors="#4a4d57", labelsize=8)
    ax.grid(axis="x", color="#eee8dc", linewidth=0.8)
    ax.set_axisbelow(True)


def _barh(labels, values, title, fmt="{:,.0f}", color=MPL_GOLD, width=6.4):
    fig, ax = plt.subplots(figsize=(width, 0.36 * len(labels) + 0.8))
    y = range(len(labels))
    ax.barh(list(y), values, color=color, height=0.62)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    top = max(values) if len(values) else 1
    for i, v in enumerate(values):
        ax.text(v + top * 0.01, i, fmt.format(v), va="center", fontsize=8, color="#333")
    ax.set_xlim(0, top * 1.15)
    ax.set_title(title, fontsize=10, loc="left", color=MPL_DARK, fontweight="bold")
    _ax_style(ax)
    return fig


# ------------------------------------------------------------------ data
class ReportData:
    def __init__(self, root):
        root = Path(root)
        logs = root / "logs"
        self.root = root
        self.pipeline = _json(logs / "pipeline" / "pipeline_execution_report.json")
        self.stages = self.pipeline.get("stages", {}) or {}
        self.anomaly = (self.stages.get("ANOMALY_DETECTION", {}) or {}).get("result", {}) or {}
        kg = (self.stages.get("KNOWLEDGE_GRAPH", {}) or {}).get("result", {}) or {}
        self.validation = kg.get("validation", {}) or {}
        self.graph_summary = kg.get("graph_summary", {}) or {}
        self.reasons = _json(logs / "pipeline" / "olist_anomaly_explanations.json")
        self.gi = _json(logs / "graph_intelligence" / "graph_intelligence.json")
        self.state = _json(root / "knowledge_base" / "state.json")
        self.link_model = _json(root / "knowledge_base" / "link_model.json")
        self.evaluation = _json(logs / "evaluation" / "link_discovery_eval.json")
        self.community = _json(logs / "community_report.json")
        scans = sorted((logs / "cross_domain").glob("cross_domain_report_*.json")) \
            if (logs / "cross_domain").exists() else []
        self.scan = _json(scans[-1]) if scans else {}
        self.scan_meta = self.scan.get("metadata", self.scan) if self.scan else {}
        csv = logs / "pipeline" / "olist_anomaly_investigation.csv"
        try:
            self.anomalies = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
        except Exception:
            self.anomalies = pd.DataFrame()
        self.datasets = self._datasets(root / "datasets" / "processed")

    @staticmethod
    def _datasets(folder):
        rows = []
        if not folder.exists():
            return rows
        try:
            import pyarrow.parquet as pq
        except ImportError:
            pq = None
        for path in sorted(folder.rglob("*.parquet")):
            try:
                if pq is not None:
                    meta = pq.ParquetFile(path).metadata
                    n_rows, n_cols = meta.num_rows, meta.num_columns
                else:
                    frame = pd.read_parquet(path)
                    n_rows, n_cols = frame.shape
            except Exception:
                continue
            rows.append({"name": path.stem, "folder": path.parent.name, "rows": n_rows, "columns": n_cols})
        return rows

    @property
    def entity_counts(self):
        return self.validation.get("entity_type_counts") or self.gi.get("nodes_by_type") or {}

    @property
    def relationship_counts(self):
        return self.validation.get("relationship_type_counts") or {}

    @property
    def entities(self):
        return self.graph_summary.get("total_entities") or sum(self.entity_counts.values()) or self.gi.get("nodes")

    @property
    def relationships(self):
        return (self.graph_summary.get("total_relationships") or sum(self.relationship_counts.values())
                or self.gi.get("edges"))


# ------------------------------------------------------------------ page decoration
def _cover_page(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(DARK)
    canvas.rect(0, PAGE_H * 0.42, PAGE_W, PAGE_H * 0.58, stroke=0, fill=1)
    canvas.setFillColor(GOLD)
    canvas.rect(0, PAGE_H * 0.42 - 3, PAGE_W, 3, stroke=0, fill=1)
    canvas.restoreState()


def _content_page(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(GOLD)
    canvas.setLineWidth(0.8)
    canvas.line(MARGIN, PAGE_H - 12 * mm, PAGE_W - MARGIN, PAGE_H - 12 * mm)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.setFillColor(GOLD)
    canvas.drawString(MARGIN, PAGE_H - 10 * mm, SHORT.upper())
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 10 * mm, "Project report")
    canvas.drawRightString(PAGE_W - MARGIN, 10 * mm, f"Page {doc.page}")
    canvas.drawString(MARGIN, 10 * mm, datetime.now().strftime("Generated %d %b %Y"))
    canvas.restoreState()


# ------------------------------------------------------------------ sections
def _cover(d, st, author):
    story = [Spacer(1, 30 * mm)]
    story.append(Paragraph('<font color="#e9b765">PROJECT REPORT</font>',
                           ParagraphStyle("t0", fontName="Helvetica-Bold", fontSize=10, leading=13,
                                          textColor=colors.white)))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(clean(TITLE), ParagraphStyle("t1", fontName="Helvetica-Bold", fontSize=24, leading=30,
                                                        textColor=colors.white)))
    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("Autonomous data discovery, explainable anomaly detection, a self-evolving knowledge "
                           "graph and graph intelligence on the Olist Brazilian e-commerce data.",
                           ParagraphStyle("t2", fontName="Helvetica", fontSize=11.5, leading=16,
                                          textColor=colors.HexColor("#d9d4c7"))))
    story.append(Spacer(1, 10 * mm))
    total_rows = sum(r["rows"] for r in d.datasets)
    summary = d.pipeline.get("summary", {}) or {}
    tiles = [
        (f"{len(d.datasets)}", "datasets"),
        (_n(total_rows) if total_rows else "-", "records"),
        (_n(d.entities), "graph entities"),
        (_n(d.relationships), "relationships"),
        (_n(d.anomaly.get("anomaly_count")), "anomalies flagged"),
        (f"{summary.get('successful_stages', '-')}/{summary.get('total_stages', '-')}", "pipeline stages OK"),
    ]
    cells = [[Paragraph(clean(v), st["kpi_v"]), ] for v, _ in tiles]
    row1 = [[Paragraph(clean(v), st["kpi_v"]), Paragraph(clean(l), st["kpi_l"])] for v, l in tiles[:3]]
    row2 = [[Paragraph(clean(v), st["kpi_v"]), Paragraph(clean(l), st["kpi_l"])] for v, l in tiles[3:]]
    del cells
    w = (PAGE_W - 2 * MARGIN) / 3
    t = Table([row1, row2], colWidths=[w] * 3, rowHeights=[20 * mm, 20 * mm])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#3a3b46")),
                           ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#3a3b46")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 9)]))
    story.append(t)
    story.append(Spacer(1, 38 * mm))
    meta = [f"Generated {datetime.now().strftime('%d %B %Y, %H:%M')}"]
    if author:
        meta.insert(0, f"Prepared by {author}")
    last = summary.get("end_time") or d.pipeline.get("completed_at")
    if last:
        meta.append(f"Pipeline run: {str(last)[:19].replace('T', ' ')}")
    for line in meta:
        story.append(Paragraph(clean(line), st["body"]))
    story.append(Paragraph("All numbers in this report are read from the outputs of the project's pipeline.",
                           st["small"]))
    return story


def _executive_summary(d, st):
    story = [Paragraph("1. Executive summary", st["h1"])]
    points = []
    summary = d.pipeline.get("summary", {}) or {}
    if summary:
        points.append(f"The pipeline finished with status {summary.get('overall_status', 'unknown')}: "
                      f"{summary.get('successful_stages')} of {summary.get('total_stages')} stages succeeded.")
    if d.datasets:
        points.append(f"{len(d.datasets)} datasets with {_n(sum(r['rows'] for r in d.datasets))} records are loaded.")
    if d.entities:
        points.append(f"The knowledge graph links {_n(d.entities)} entities through {_n(d.relationships)} "
                      f"relationships across {len(d.entity_counts)} entity types.")
    a_n = d.anomaly.get("anomaly_count")
    total = d.anomaly.get("total_records") or (a_n or 0) + (d.anomaly.get("normal_count") or 0)
    if a_n:
        line = (f"Isolation Forest flagged {_n(a_n)} of {_n(total)} orders ({_pct(a_n / total if total else 0, 2)}) "
                "as unusual.")
        types = d.reasons.get("types") or {}
        if types:
            top, cnt = max(types.items(), key=lambda kv: kv[1])
            line += f" The most common reason is {top.lower()} ({_n(cnt)} orders, {_pct(cnt / max(a_n, 1), 0)})."
        points.append(line)
    integ = d.reasons.get("integrity") or {}
    if integ:
        points.append(f"Data-integrity rules found {_n(integ.get('issues', 0))} impossible records "
                      f"(time running backwards).")
    if d.gi:
        c = d.gi.get("concentration", {})
        rc = d.gi.get("risk_counts", {})
        points.append(f"The top 1% of sellers earn {_pct(c.get('top_1pct_sellers_revenue_share'), 0)} of revenue. "
                      f"{_n(rc.get('High', 0))} sellers are rated high risk and {_n(rc.get('Medium', 0))} medium risk.")
    ev = d.evaluation
    if ev.get("semantic_scorer"):
        o, s = ev["old_rule"], ev["semantic_scorer"]
        points.append(f"Link discovery: the semantic link scorer reached precision {_pct(s['precision'])}, recall "
                      f"{_pct(s['recall'])} and F1 {s['f1']:.3f}, against F1 {o['f1']:.3f} for the original rule.")
    if d.state:
        points.append(f"The self-evolving graph is at version v{d.state.get('version', 0)} with "
                      f"{len(d.state.get('datasets', {}))} uploaded datasets.")
    story += _bullets(points) if points else [Paragraph("No pipeline outputs were found.", st["note"])]
    story.append(Spacer(1, 4))
    story.append(Paragraph("What the framework does", st["h2"]))
    story.append(Paragraph(
        "The framework ingests and profiles datasets, discovers join keys and cross-domain relationships, detects "
        "unusual orders and explains each one in plain language, processes review text, and builds a knowledge "
        "graph of customers, orders, products, sellers, payments and reviews. New datasets can be uploaded at any "
        "time: the framework proposes links to existing data, learns from the user's Accept and Reject decisions, "
        "and moves the graph to a new version. Graph intelligence ranks the most influential records, rates "
        "seller risk and finds how any two records are connected.", st["body"]))
    return story


def _pipeline_section(d, st):
    story = [Paragraph("2. Pipeline and data", st["h1"])]
    if d.stages:
        rows = [["Stage", "Status", "Key result"]]
        for key, stage in d.stages.items():
            res = stage.get("result") or {}
            info = []
            for k in ("datasets_loaded", "rows", "anomaly_count", "reviews", "candidates", "cross_domain_hypotheses"):
                if k in res and not isinstance(res[k], (dict, list)):
                    info.append(f"{k.replace('_', ' ')}: {_n(res[k]) if isinstance(res[k], (int, float)) else res[k]}")
            if key == "KNOWLEDGE_GRAPH" and d.entities:
                info.append(f"entities: {_n(d.entities)}, relationships: {_n(d.relationships)}")
            if stage.get("error"):
                info.append(f"error: {stage['error']}")
            rows.append([STAGE_NAMES.get(key, key), stage.get("status", "-"), "; ".join(info) or "-"])
        story.append(_table(rows, [42 * mm, 22 * mm, 110 * mm]))
    else:
        story.append(Paragraph("The pipeline report is not available. Run: python -m src.pipeline.run", st["note"]))
    if d.datasets:
        story.append(CondPageBreak(30 * mm + 6.5 * mm * len(d.datasets)))
        story.append(Paragraph("Datasets", st["h2"]))
        rows = [["Dataset", "Folder", "Rows", "Columns"]]
        for r in d.datasets:
            rows.append([r["name"], r["folder"], _n(r["rows"]), str(r["columns"])])
        story.append(_table(rows, [80 * mm, 34 * mm, 34 * mm, 26 * mm], align_right=(2, 3)))
    return story


def _anomaly_section(d, st):
    story = [CondPageBreak(95 * mm), Paragraph("3. Anomaly detection", st["h1"])]
    a = d.anomaly
    if not a and d.anomalies.empty:
        return story + [Paragraph("Anomaly results are not available.", st["note"])]
    a_n = a.get("anomaly_count", len(d.anomalies))
    total = a.get("total_records") or a_n + (a.get("normal_count") or 0)
    feats = a.get("features") or []
    story.append(Paragraph(
        f"An Isolation Forest model (unsupervised) analysed {_n(total)} orders using "
        f"{', '.join(map(str, feats)) or 'order timing features'}, and flagged {_n(a_n)} orders "
        f"({_pct(a_n / total if total else 0, 2)}) as unusual. An anomaly means an unusual order, not confirmed "
        "fraud or a confirmed error. Each flagged order is compared with the typical order and given a reason, a "
        "severity and a plain-language explanation.", st["body"]))
    types = d.reasons.get("types") or (d.anomalies["anomaly_type"].value_counts().to_dict()
                                       if "anomaly_type" in d.anomalies else {})
    if types:
        items = sorted(types.items(), key=lambda kv: -kv[1])
        story.append(_fig(_barh([k for k, _ in items], [v for _, v in items], "Flagged orders by reason"), 150))
    typical = d.reasons.get("typical") or {}
    if typical:
        bits = []
        if "approval_delay_hours" in typical:
            bits.append(f"payment approved in {typical['approval_delay_hours'] * 60:.0f} minutes")
        if "delivery_duration_days" in typical:
            bits.append(f"delivered in {typical['delivery_duration_days']:.1f} days")
        if "delivery_delay_days" in typical:
            v = typical["delivery_delay_days"]
            bits.append(f"arriving {abs(v):.1f} days {'before' if v < 0 else 'after'} the estimated date")
        story.append(Paragraph("The typical order (median over all orders) is " + ", ".join(bits) + ".", st["body"]))
    if "order_purchase_timestamp" in d.anomalies:
        when = pd.to_datetime(d.anomalies["order_purchase_timestamp"], errors="coerce").dropna()
        if len(when) > 10:
            monthly = when.dt.to_period("M").value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(6.4, 2.3))
            x = monthly.index.to_timestamp()
            ax.plot(x, monthly.values, color=MPL_GOLD, linewidth=2)
            ax.fill_between(x, monthly.values, color=MPL_GOLD, alpha=0.18)
            ax.set_title("Flagged orders per month", fontsize=10, loc="left", color=MPL_DARK, fontweight="bold")
            _ax_style(ax)
            ax.grid(axis="y", color="#eee8dc")
            story.append(_fig(fig, 160))
    examples = d.reasons.get("examples") or []
    if not examples and "explanation" in d.anomalies:
        worst = d.anomalies.sort_values("anomaly_score").head(5)
        examples = [{"id": r.get("order_id", r.get("row_index")), "type": r["anomaly_type"], "severity": r["severity"],
                     "explanation": r["explanation"]} for r in worst.to_dict("records")]
    if examples:
        block = [Paragraph("The most unusual orders", st["h2"])]
        rows = [["Order", "Reason", "Severity", "Why it was flagged"]]
        for e in examples[:6]:
            rows.append([_short(e["id"], 12), e["type"], e["severity"], e["explanation"]])
        block.append(_table(rows, [26 * mm, 30 * mm, 18 * mm, 100 * mm]))
        story.append(CondPageBreak(60 * mm))
        story += block
    integ = d.reasons.get("integrity") or {}
    if integ:
        story.append(Paragraph("Data-integrity checks", st["h2"]))
        by = ", ".join(f"{k}: {v}" for k, v in (integ.get("by_issue") or {}).items())
        story.append(Paragraph(
            f"Rules found {_n(integ.get('issues', 0))} impossible records (approved or delivered before the purchase)"
            + (f" - {by}" if by else "") + f". {_n(integ.get('missed_by_model', 0))} of them were not flagged by "
            "Isolation Forest, because a small error does not look extreme to the model; the rules catch every one.",
            st["body"]))
    return story


def _graph_section(d, st):
    story = [CondPageBreak(95 * mm), Paragraph("4. Knowledge graph and graph intelligence", st["h1"])]
    if d.entity_counts:
        story.append(Paragraph(
            f"The knowledge graph has {_n(d.entities)} entities and {_n(d.relationships)} relationships. Customers "
            "PLACED orders, orders CONTAIN order items, items REFERENCE products and are SOLD_BY sellers, and orders "
            "HAVE payments and reviews."
            + (f" Community detection found {_n(d.community['total_communities'])} communities in a sample of the "
               "graph." if isinstance(d.community.get("total_communities"), int) else ""), st["body"]))
        ent = sorted(d.entity_counts.items(), key=lambda kv: -kv[1])
        rel = sorted(d.relationship_counts.items(), key=lambda kv: -kv[1])
        left = _table([["Entity type", "Count"]] + [[k, _n(v)] for k, v in ent], [45 * mm, 30 * mm], align_right=(1,))
        right = _table([["Relationship", "Count"]] + [[k, _n(v)] for k, v in rel], [45 * mm, 30 * mm],
                       align_right=(1,)) if rel else Spacer(1, 1)
        story.append(Table([[left, right]], colWidths=[87 * mm, 87 * mm],
                           style=[("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    gi = d.gi
    if not gi:
        return story + [Paragraph("Graph intelligence has not been built. Run: "
                                  "python -m src.knowledge_graph.graph_intelligence", st["note"])]
    c, b = gi.get("concentration", {}), gi.get("baseline", {})
    story.append(Paragraph("Who matters most", st["h2"]))
    story.append(Paragraph(
        "Influence is PageRank on the knowledge graph, scaled so the most connected record scores 100. "
        f"The top 1% of sellers earn {_pct(c.get('top_1pct_sellers_revenue_share'), 0)} of revenue, the top 10% of "
        f"products make {_pct(c.get('top_10pct_products_sales_share'), 0)} of sales, and "
        f"{_n(b.get('repeat_customers'))} of {_n(b.get('customers'))} customers bought more than once.", st["body"]))
    top = gi.get("top_sellers", [])[:10]
    if top:
        story.append(_fig(_barh([_short(r["id"], 10) for r in top], [r["influence_score"] for r in top],
                                "Most influential sellers (influence score)", fmt="{:.0f}"), 140))
        rows = [["Seller", "Influence", "Orders", "Revenue (R$)", "Customers", "Avg review", "Risk"]]
        for r in top:
            rows.append([_short(r["id"], 12), _n(r["influence_score"]), _n(r["orders"]), _n(r["revenue"]),
                         _n(r["customers"]), _n(r.get("review"), 2), r.get("risk_level", "-")])
        story.append(_table(rows, [30 * mm, 20 * mm, 20 * mm, 30 * mm, 24 * mm, 22 * mm, 28 * mm],
                            align_right=(1, 2, 3, 4, 5)))
    prods = gi.get("top_products", [])[:8]
    if prods:
        story.append(Spacer(1, 6))
        rows = [["Product", "Category", "Items sold", "Revenue (R$)", "Sellers", "Avg review"]]
        for r in prods:
            rows.append([_short(r["id"], 12), r.get("category", "-"), _n(r["sold"]), _n(r["revenue"]),
                         _n(r["sellers"]), _n(r.get("review"), 2)])
        story.append(KeepTogether([Paragraph("Most influential products", st["h2"]),
                                   _table(rows, [30 * mm, 46 * mm, 24 * mm, 30 * mm, 20 * mm, 24 * mm],
                                          align_right=(2, 3, 4, 5))]))
    rc = gi.get("risk_counts", {})
    story.append(Paragraph("Seller risk", st["h2"]))
    story.append(Paragraph(
        f"Each seller's late-delivery rate, average review and share of anomalous orders are compared with all "
        f"sellers (typical late rate {_pct(b.get('late_rate'), 0)}, typical review {_n(b.get('review'), 1)} of 5). "
        "Sellers with few orders are pulled toward the average so that a handful of orders cannot dominate. "
        f"Result: {_n(rc.get('High', 0))} high, {_n(rc.get('Medium', 0))} medium and {_n(rc.get('Low', 0))} low "
        f"risk; {_n(rc.get('Not enough orders', 0))} sellers have too few orders to judge.", st["body"]))
    risky = gi.get("risky_sellers", [])[:8]
    if risky:
        rows = [["Seller", "Risk", "Orders", "Reason"]]
        for r in risky:
            rows.append([_short(r["id"], 12), r["risk_level"], _n(r["orders"]), r["reason"]])
        story.append(_table(rows, [28 * mm, 18 * mm, 18 * mm, 110 * mm], align_right=(2,)))
    return story


def _discovery_section(d, st):
    story = [CondPageBreak(95 * mm), Paragraph("5. Discovery and the self-evolving graph", st["h1"])]
    m = d.scan_meta
    if m:
        story.append(Paragraph("Cross-domain discovery", st["h2"]))
        story.append(Paragraph(
            f"The cross-domain scan compared {_n(m.get('dataset_pair_count'))} dataset pairs, found "
            f"{_n(m.get('connected_dataset_pair_count'))} connected pairs and "
            f"{_n(m.get('total_relationship_candidates'))} relationship hypotheses. Hypotheses are candidate joins "
            "based on value overlap and column meaning, not verified joins.", st["body"]))
        pairs = []
        for pr in m.get("dataset_pair_analysis", []) or []:
            for r in (pr.get("relationships") or [])[:2]:
                pairs.append([f"{pr.get('dataset_a')}.{r.get('column_a')}", f"{pr.get('dataset_b')}.{r.get('column_b')}",
                              str(r.get("confidence", "-"))])
        if pairs:
            story.append(_table([["Column", "Linked to", "Confidence"]] + pairs[:12], [72 * mm, 72 * mm, 30 * mm]))
    ev = d.evaluation
    if ev.get("semantic_scorer"):
        o, s = ev["old_rule"], ev["semantic_scorer"]
        story.append(Paragraph("Link discovery evaluation", st["h2"]))
        story.append(Paragraph(
            f"Suggested links were checked against {_n(ev.get('true_links_in_scope'))} documented true joins across "
            f"{len(ev.get('datasets', []))} datasets. The semantic link scorer judges each candidate by the kind of "
            "data in the columns, full-column value overlap, the meaning of the column names and coincidence checks.",
            st["body"]))
        rows = [["Method", "Suggested", "Precision", "Recall", "F1"],
                ["Original rule", _n(o["suggested"]), _pct(o["precision"]), _pct(o["recall"]), f"{o['f1']:.3f}"],
                ["Semantic link scorer", _n(s["suggested"]), _pct(s["precision"]), _pct(s["recall"]), f"{s['f1']:.3f}"]]
        story.append(_table(rows, [56 * mm, 28 * mm, 30 * mm, 30 * mm, 30 * mm], align_right=(1, 2, 3, 4)))
        fig, ax = plt.subplots(figsize=(6.0, 2.4))
        labels = ["Precision", "Recall", "F1"]
        xs = range(len(labels))
        ax.bar([x - 0.18 for x in xs], [o["precision"], o["recall"], o["f1"]], width=0.36, color=MPL_GREY,
               label="Original rule")
        ax.bar([x + 0.18 for x in xs], [s["precision"], s["recall"], s["f1"]], width=0.36, color=MPL_GOLD,
               label="Semantic link scorer")
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.08)
        ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
        ax.set_title("Link discovery quality", fontsize=10, loc="left", color=MPL_DARK, fontweight="bold")
        _ax_style(ax)
        ax.grid(axis="y", color="#eee8dc")
        ax.grid(axis="x", visible=False)
        story.append(_fig(fig, 140))
    if d.state:
        cands = d.state.get("candidates", [])
        count = lambda x: sum(c.get("status") == x for c in cands)
        story.append(Paragraph("Self-evolving graph", st["h2"]))
        story.append(Paragraph(
            f"The graph is at version v{d.state.get('version', 0)}. Link candidates: {count('accepted')} accepted, "
            f"{count('rejected')} rejected, {count('pending')} waiting for review and {count('hidden')} hidden as "
            "likely coincidences."
            + (f" The link model has learned from {d.link_model.get('labels')} decisions." if d.link_model else
               " The link model starts learning after at least 4 Accept or Reject decisions."), st["body"]))
        ups = d.state.get("datasets", {})
        if ups:
            rows = [["Uploaded dataset", "Version", "Rows", "Columns", "Suggested links", "Hidden"]]
            for name, info in ups.items():
                mine = [c for c in cands if c.get("dataset_a") == name]
                rows.append([name, f"v{info.get('version')}", _n(info.get("rows")), str(info.get("columns")),
                             str(sum(c.get("status") != "hidden" for c in mine)),
                             str(sum(c.get("status") == "hidden" for c in mine))])
            story.append(_table(rows, [58 * mm, 18 * mm, 22 * mm, 20 * mm, 30 * mm, 26 * mm],
                                align_right=(2, 3, 4, 5)))
    if len(story) == 2:
        story.append(Paragraph("No discovery outputs were found.", st["note"]))
    return story


def _notes(d, st):
    story = [CondPageBreak(75 * mm), Paragraph("6. Method notes and limitations", st["h1"])]
    story += _bullets([
        "Anomalies are unusual orders found without labels (Isolation Forest, 2% contamination). They are leads to "
        "investigate, not confirmed fraud or errors.",
        "Anomaly reasons compare each order with the median order; factors are ranked by how rare they are, so "
        "skewed features such as approval time do not dominate.",
        "Influence (PageRank) measures connectedness in the graph. It is related to sales volume but is not revenue.",
        "Seller risk uses shrinkage toward the average; sellers with fewer than 10 delivered orders are not rated.",
        "Cross-domain hypotheses and suggested links are candidates until a user accepts them.",
        "The link-discovery evaluation uses documented Olist joins and the sample datasets as ground truth.",
    ])
    story.append(Spacer(1, 6))
    story.append(Paragraph("Reproduce: python -m src.pipeline.run, then python -m src.reporting.project_report.",
                           st["small"]))
    return story


# ------------------------------------------------------------------ build
def build_report(root, out_path=None, author=None):
    """Build the PDF. Returns the PDF bytes (and writes them to out_path when given)."""
    d = ReportData(root)
    st = _styles()
    buf = io.BytesIO()
    doc = BaseDocTemplate(buf, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=18 * mm,
                          bottomMargin=16 * mm, title=TITLE, author=author or "", subject="Project report")
    frame = Frame(MARGIN, 16 * mm, PAGE_W - 2 * MARGIN, PAGE_H - 34 * mm, id="body")
    cover_frame = Frame(MARGIN, 16 * mm, PAGE_W - 2 * MARGIN, PAGE_H - 26 * mm, id="cover")
    doc.addPageTemplates([PageTemplate("cover", frames=[cover_frame], onPage=_cover_page),
                          PageTemplate("content", frames=[frame], onPage=_content_page)])
    story = _cover(d, st, author)
    story += [NextPageTemplate("content"), PageBreak()]
    story += _executive_summary(d, st)
    story += _pipeline_section(d, st)
    story += _anomaly_section(d, st)
    story += _graph_section(d, st)
    story += _discovery_section(d, st)
    story += _notes(d, st)
    doc.build(story)
    pdf = buf.getvalue()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(pdf)
    return pdf


def main(root=None, out=None, author=None):
    root = Path(root or Path(__file__).resolve().parents[2])
    out = Path(out) if out else root / "logs" / "reports" / "project_report.pdf"
    pdf = build_report(root, out, author)
    print(f"Project report: {out} ({len(pdf) / 1024:.0f} KB)")
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the project PDF report.")
    parser.add_argument("--root", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--author", default=None, help="name printed on the cover")
    a = parser.parse_args()
    main(a.root, a.out, a.author)
