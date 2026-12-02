"""
Project knowledge base for the assistant.

Turns everything the framework produces into small, citable documents:
pipeline report and each stage, anomaly results, knowledge-graph statistics,
the cross-domain scan, every dataset's schema, uploaded datasets and their links,
the link model, the evaluation, and live status passed in by the dashboard.

Also provides two exact lookups that text search cannot do well:
  * ValueIndex   - "how many customers are in RJ?"  -> counts of a value in categorical columns
  * EntityLookup - "customer 06b8999e..."           -> the entity and its relationships, from the
                                                      knowledge-graph FTS5 search index
"""
import json
import re
import sqlite3
from pathlib import Path

import pandas as pd

try:
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover
    pq = None


def _doc(doc_id, title, source, text, kind="report"):
    return {"id": doc_id, "title": title, "source": source, "text": " ".join(str(text).split()), "kind": kind}


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def _n(x):
    try:
        return f"{int(x):,}"
    except (TypeError, ValueError):
        return str(x)


STAGE_NAMES = {
    "INGESTION": "Ingestion", "DATA_UNDERSTANDING": "Data understanding", "DATA_DISCOVERY": "Data discovery",
    "ANOMALY_DETECTION": "Anomaly detection", "NLP_PROCESSING": "NLP processing", "KNOWLEDGE_GRAPH": "Knowledge graph",
}


# ---------------------------------------------------------------- documents
def build_documents(root, live_facts=None):
    root = Path(root)
    logs = root / "logs"
    docs = []

    # ---- pipeline report + one document per stage
    report = _read_json(logs / "pipeline" / "pipeline_execution_report.json")
    stages = report.get("stages", {}) if isinstance(report, dict) else {}
    summary = report.get("summary", {}) if isinstance(report, dict) else {}
    if report:
        ok = [STAGE_NAMES.get(k, k) for k, v in stages.items() if v.get("status") == "SUCCESS"]
        bad = [f"{STAGE_NAMES.get(k, k)} ({v.get('status')})" for k, v in stages.items() if v.get("status") != "SUCCESS"]
        docs.append(_doc(
            "pipeline", "Pipeline run", "pipeline_execution_report.json",
            f"The pipeline status is {summary.get('overall_status', 'unknown')}, "
            f"{summary.get('successful_stages', len(ok))} of {summary.get('total_stages', len(stages))} stages succeeded. "
            f"Last run ended {summary.get('end_time') or report.get('completed_at', 'unknown')}. "
            f"Stages that succeeded: {', '.join(ok) or 'none'}. "
            + (f"Stages with problems: {', '.join(bad)}." if bad else "No stage failed.")
            + " The pipeline runs ingestion, data understanding, discovery, anomaly detection, NLP and knowledge graph stages in order."))
        for key, stage in stages.items():
            result = stage.get("result") or {}
            flat = _flatten(result)[:14]
            docs.append(_doc(
                f"stage:{key}", f"Stage: {STAGE_NAMES.get(key, key)}", "pipeline_execution_report.json",
                f"The {STAGE_NAMES.get(key, key)} stage finished with status {stage.get('status', 'unknown')}. "
                + " ".join(f"{k}: {v}." for k, v in flat)
                + (f" Error: {stage.get('error')}." if stage.get("error") else "")))

    # ---- anomaly detection
    anomaly = (stages.get("ANOMALY_DETECTION", {}) or {}).get("result", {}) or {}
    if anomaly:
        a_n = anomaly.get("anomaly_count", 0) or 0
        total = anomaly.get("total_records") or a_n + (anomaly.get("normal_count", 0) or 0)
        rate = a_n / total * 100 if total else 0
        feats = anomaly.get("features") or anomaly.get("feature_columns") or []
        text = (f"Anomaly detection flagged {_n(a_n)} orders as anomalies out of {_n(total)} orders analysed, "
                f"an anomaly rate of {rate:.2f}%. {_n(anomaly.get('normal_count', total - a_n))} orders look normal. "
                f"The method is {anomaly.get('method', 'Isolation Forest')}, an unsupervised model"
                + (f" using the features {', '.join(map(str, feats))}" if feats else "")
                + ". An anomaly means an unusual order, not confirmed fraud or a confirmed error.")
        docs.append(_doc("anomaly", "Anomaly detection results", "pipeline_execution_report.json", text))
    inv = logs / "pipeline" / "olist_anomaly_investigation.csv"
    if inv.exists():
        try:
            frame = pd.read_csv(inv)
            parts = [f"The anomaly investigation file lists {_n(len(frame))} flagged orders."]
            if "order_purchase_timestamp" in frame:
                months = pd.to_datetime(frame["order_purchase_timestamp"], errors="coerce").dt.to_period("M").value_counts()
                if len(months):
                    parts.append(f"The month with the most anomalies is {months.idxmax()} with {_n(months.max())} flagged orders.")
            score_col = next((c for c in ("anomaly_score", "decision_score", "score") if c in frame), None)
            if score_col:
                top = frame.nsmallest(5, score_col)
                id_col = next((c for c in ("order_id", "row_index") if c in frame), None)
                shown = []
                for _, r in top.iterrows():
                    if "explanation" in r and pd.notna(r["explanation"]):
                        shown.append(f"{r[id_col] if id_col else '?'} ({r.get('anomaly_type')}): {r['explanation']}")
                        continue
                    extra = ", ".join(f"{c} {r[c]:.1f}" for c in ("approval_delay_hours", "delivery_duration_days",
                                                                   "delivery_delay_days") if c in r and pd.notna(r[c]))
                    shown.append(f"{r[id_col] if id_col else '?'} (score {r[score_col]:.3f}{', ' + extra if extra else ''})")
                parts.append("The most unusual orders are: " + " | ".join(shown[:3]) + ".")
            for c in ("delivery_delay_days", "approval_delay_hours", "delivery_duration_days"):
                if c in frame:
                    parts.append(f"Among flagged orders the average {c.replace('_', ' ')} is {frame[c].mean():.1f}.")
            docs.append(_doc("anomaly_details", "Most unusual orders", "olist_anomaly_investigation.csv", " ".join(parts)))
        except Exception:
            pass
    ax_summary = _read_json(logs / "pipeline" / "olist_anomaly_explanations.json")
    if ax_summary.get("types"):
        integ = ax_summary.get("integrity", {}) or {}
        typical = ax_summary.get("typical", {}) or {}
        docs.append(_doc(
            "anomaly_reasons", "Why orders were flagged (anomaly reasons)", "olist_anomaly_explanations.json",
            "Reasons why orders were flagged as anomalies: "
            + ", ".join(f"{k} {_n(v)} order{'s' if v != 1 else ''}" for k, v in ax_summary["types"].items()) + ". "
            + "Severity: " + ", ".join(f"{k} {_n(v)}" for k, v in (ax_summary.get("severity") or {}).items()) + ". "
            + "Each flagged order is compared with the typical order"
            + (f" (typical approval time {typical['approval_delay_hours']:.1f} hours, typical delivery time "
               f"{typical['delivery_duration_days']:.1f} days, typical arrival "
               f"{abs(typical['delivery_delay_days']):.1f} days before the estimate)"
               if all(k in typical for k in ("approval_delay_hours", "delivery_duration_days", "delivery_delay_days"))
               else "")
            + ". "
            + (f"Data-integrity rules found {_n(integ.get('issues', 0))} impossible records where time runs "
               f"backwards ({', '.join(f'{k} {v}' for k, v in (integ.get('by_issue') or {}).items())}); "
               f"{_n(integ.get('missed_by_model', 0))} of them were not flagged by Isolation Forest. "
               if integ.get("issues") else "Data-integrity rules found no impossible records. ")
            + "Severity High means the most unusual third of the flagged orders."))


    # ---- knowledge graph
    kg = (stages.get("KNOWLEDGE_GRAPH", {}) or {}).get("result", {}) or {}
    gs = kg.get("graph_summary", {}) or {}
    val = kg.get("validation", {}) or {}
    ent = val.get("entity_type_counts") or {}
    rel = val.get("relationship_type_counts") or {}
    if gs or ent:
        comm = _read_json(logs / "community_report.json")
        e_total = gs.get("total_entities") or sum(ent.values())
        r_total = gs.get("total_relationships") or sum(rel.values())
        docs.append(_doc(
            "graph", "Knowledge graph", "pipeline_execution_report.json",
            f"The knowledge graph has {_n(e_total)} entities (nodes) and {_n(r_total)} relationships (edges) "
            f"across {len(ent)} domains. "
            + "Entities by type: " + ", ".join(f"{k} {_n(v)}" for k, v in sorted(ent.items(), key=lambda kv: -kv[1])) + ". "
            + "Relationships by type: " + ", ".join(f"{k} {_n(v)}" for k, v in sorted(rel.items(), key=lambda kv: -kv[1])) + ". "
            + (f"Community detection found {_n(comm['total_communities'])} communities in a sample of the graph. "
               if isinstance(comm.get("total_communities"), int) else "")
            + "Customers PLACED orders, orders CONTAIN products, products are SOLD_BY sellers, orders HAS_PAYMENT and HAS_REVIEW."))

    # ---- graph intelligence (influence, seller risk)
    gi = _read_json(logs / "graph_intelligence" / "graph_intelligence.json")
    if gi.get("top_sellers"):
        b, c = gi.get("baseline", {}), gi.get("concentration", {})
        sellers = "; ".join(f"{r['id']} (influence {r.get('influence_score')}, {_n(r.get('orders'))} orders, revenue "
                            f"R$ {_n(round(r.get('revenue') or 0))}, risk {r.get('risk_level')})"
                            for r in gi["top_sellers"][:5])
        products = "; ".join(f"{r['id']} ({r.get('category')}, {_n(r.get('sold'))} sold)" for r in gi["top_products"][:5])
        customers = "; ".join(f"{r['id']} (spend R$ {_n(round(r.get('spend') or 0))}, {_n(r.get('orders'))} "
                              f"order{'s' if r.get('orders') != 1 else ''})"
                              for r in gi["top_customers"][:3])
        src = "logs/graph_intelligence/graph_intelligence.json"
        docs.append(_doc(
            "top_sellers", "Top sellers: most influential sellers", src,
            f"The most influential (top, important, biggest) sellers by PageRank on the knowledge graph are: {sellers}. "
            f"The top 1% of sellers earn {c.get('top_1pct_sellers_revenue_share', 0):.0%} of all revenue."))
        docs.append(_doc(
            "top_products", "Top products: most influential products", src,
            f"The most influential (top, best-selling, important) products are: {products}. The top 10% of products "
            f"make {c.get('top_10pct_products_sales_share', 0):.0%} of sales."))
        docs.append(_doc(
            "top_customers", "Top customers: best customers by spend", src,
            f"The top (best, biggest, most valuable) customers by spend are: {customers}. "
            f"{_n(b.get('repeat_customers', 0))} of {_n(b.get('customers', 0))} customers bought more than once."))
        rc = gi.get("risk_counts", {})
        risky = "; ".join(f"{r['id']} ({r['risk_level']}): {r['reason']}" for r in gi.get("risky_sellers", [])[:5])
        docs.append(_doc(
            "seller_risk", "Seller risk: risky, bad or unreliable sellers", "logs/graph_intelligence/graph_intelligence.json",
            f"Seller risk levels: {_n(rc.get('High', 0))} High, {_n(rc.get('Medium', 0))} Medium, {_n(rc.get('Low', 0))} "
            f"Low, and {_n(rc.get('Not enough orders', 0))} sellers with too few orders to judge. Risk combines late "
            f"deliveries (typical late rate {b.get('late_rate', 0):.0%}), low reviews (typical {b.get('review', 0):.1f} "
            f"stars) and the share of flagged anomalous orders, with small sellers pulled toward the average. "
            f"The riskiest sellers are: {risky or 'none'}."))

    # ---- cross-domain scan
    scans = sorted((logs / "cross_domain").glob("cross_domain_report_*.json"), key=lambda p: p.stat().st_mtime) \
        if (logs / "cross_domain").exists() else []
    if scans:
        sc = _read_json(scans[-1])
        meta = sc.get("metadata", sc)
        pairs = []
        for pr in meta.get("dataset_pair_analysis", []) or []:
            for r in (pr.get("relationships") or [])[:3]:
                pairs.append(f"{pr.get('dataset_a')}.{r.get('column_a')} ↔ {pr.get('dataset_b')}.{r.get('column_b')}"
                             f" ({r.get('confidence', '?')})")
        docs.append(_doc(
            "cross_domain", "Cross-domain discovery scan", scans[-1].name,
            f"The cross-domain scan compared {meta.get('dataset_pair_count', '?')} dataset pairs"
            + (f" across {meta['dataset_count']} datasets" if meta.get("dataset_count") else "") + ", found"
            f" {meta.get('connected_dataset_pair_count', '?')} connected "
            f"pairs and {meta.get('total_relationship_candidates', '?')} relationship hypotheses. "
            f"It was generated {meta.get('generated_at', 'unknown')}. Hypotheses are not verified joins. "
            + (f"Examples: {'; '.join(pairs[:10])}." if pairs else "")))

    # ---- datasets (schema only, cheap)
    processed = root / "datasets" / "processed"
    if processed.exists():
        names = []
        for path in sorted(processed.rglob("*.parquet")):
            cols, rows = _schema(path)
            names.append(f"{path.stem} ({_n(rows)} rows)")
            docs.append(_doc(
                f"dataset:{path.stem}", f"Dataset: {path.stem}", str(path.relative_to(root)),
                f"The dataset {path.stem} has {_n(rows)} rows and {len(cols)} columns. "
                f"Columns: {', '.join(f'{c} ({t})' for c, t in cols)}.", kind="dataset"))
        if names:
            docs.append(_doc("datasets", "All datasets", "datasets/processed",
                             f"{len(names)} datasets are loaded: {', '.join(names)}.", kind="dataset"))

    # ---- self-evolving graph: uploads, links, model
    state = _read_json(root / "knowledge_base" / "state.json")
    if state:
        cands = state.get("candidates", [])
        count = lambda s: sum(c.get("status") == s for c in cands)
        hist = state.get("history", [])[-6:]
        docs.append(_doc(
            "evolution", "Self-evolving graph", "knowledge_base/state.json",
            f"The self-evolving knowledge graph is at version v{state.get('version', 0)} with "
            f"{len(state.get('datasets', {}))} uploaded datasets: {', '.join(state.get('datasets', {})) or 'none'}. "
            f"Link candidates: {count('pending')} waiting for review, {count('accepted')} accepted, "
            f"{count('rejected')} rejected, {count('hidden')} hidden as likely coincidences. "
            "Each upload is compared with every existing dataset; plausible joins are suggested and the user accepts "
            "or rejects them, which retrains the link model. Recent events: "
            + "; ".join(f"{h.get('event')} {h.get('dataset', '')}".strip() for h in hist) + "."))
        overview = []
        for name in state.get("datasets", {}):
            mine = [c for c in cands if c.get("dataset_a") == name]
            shown = [c for c in mine if c.get("status") != "hidden"]
            overview.append(
                f"{name}: {len(shown)} suggested links"
                + (f" (best {shown[0]['column_a']} → {shown[0]['dataset_b']}.{shown[0]['column_b']})" if shown else "")
                + f", {len(mine) - len(shown)} hidden as coincidences")
        if overview:
            docs.append(_doc("uploads", "All uploaded datasets and their links", "knowledge_base/state.json",
                             f"{len(overview)} datasets have been uploaded. " + ". ".join(overview) + ".",
                             kind="report"))
        for name, info in state.get("datasets", {}).items():
            mine = [c for c in cands if c.get("dataset_a") == name]
            shown = [c for c in mine if c.get("status") != "hidden"]
            hidden = [c for c in mine if c.get("status") == "hidden"]
            docs.append(_doc(
                f"upload:{name}", f"Uploaded dataset: {name}", "knowledge_base/state.json",
                f"The uploaded dataset {name} (domain {info.get('domain')}) has {_n(info.get('rows'))} rows and "
                f"{info.get('columns')} columns, data quality {info.get('quality')}, added as graph version "
                f"v{info.get('version')}. "
                + (f"Suggested links: " + "; ".join(
                    f"{c['column_a']} → {c['dataset_b']}.{c['column_b']} ({c.get('status')}, score {c.get('score', 0):.2f})"
                    for c in shown[:8]) + ". " if shown else "No plausible links to existing data were found. ")
                + (f"{len(hidden)} matches were hidden as coincidences, for example "
                   + "; ".join(f"{c['column_a']} → {c['dataset_b']}.{c['column_b']}: {(c.get('reasons') or ['low score'])[0]}"
                               for c in hidden[:4]) + "." if hidden else "No matches were hidden as coincidences."),
                kind="upload"))
    model = _read_json(root / "knowledge_base" / "link_model.json")
    docs.append(_doc(
        "link_model", "Link model", "knowledge_base/link_model.json",
        (f"The link model is active. It is a logistic regression trained on {model.get('labels')} user decisions "
         f"({model.get('accepted')} accepted, {model.get('rejected')} rejected) with training accuracy "
         f"{model.get('train_accuracy')}. Strongest learned weights: "
         + ", ".join(f"{k} {v:+.2f}" for k, v in sorted(zip(model.get("features", []), model.get("coef", [])),
                                                         key=lambda kv: -abs(kv[1]))[:5]) + "."
         if model else
         "The link model is not active yet. It learns after at least 4 Accept or Reject decisions with at least one "
         "of each. Until then links are scored by the semantic rules.")
        + " The semantic link scorer judges each candidate join by the kind of data (IDs, codes, categories, row "
          "numbers, measurements, dates), full-column value overlap, name meaning, and coincidence checks."))

    # ---- evaluation
    ev = _read_json(logs / "evaluation" / "link_discovery_eval.json")
    if ev.get("old_rule"):
        o, s = ev["old_rule"], ev["semantic_scorer"]
        docs.append(_doc(
            "evaluation", "Link discovery evaluation", "logs/evaluation/link_discovery_eval.json",
            f"On {len(ev.get('datasets', []))} datasets with {ev.get('true_links_in_scope')} known true links, the old "
            f"rule suggested {o['suggested']} links with precision {o['precision']:.1%}, recall {o['recall']:.1%} and "
            f"F1 {o['f1']:.3f}. The semantic link scorer suggested {s['suggested']} links with precision "
            f"{s['precision']:.1%}, recall {s['recall']:.1%} and F1 {s['f1']:.3f}. It removed "
            f"{len(ev.get('false_links_removed', []))} false links."))

    # ---- live status from the dashboard (health etc.)
    if live_facts:
        docs.append(_doc(
            "live", "Live dashboard status", "dashboard (live)",
            f"System health: {live_facts.get('health_text', 'unknown')}. "
            + ", ".join(f"{n} {w}" for n, w in live_facts.get("health", [])) + ". "
            f"The project has {live_facts.get('datasets', '?')} datasets with {_n(live_facts.get('records', 0))} "
            f"records in total. Last pipeline run {live_facts.get('last_run', '?')}, took {live_facts.get('duration', '?')}."))

    docs.append(_doc(
        "about", "About the framework", "README",
        "An Autonomous Cross-Domain Intelligence Discovery and Self-Evolving Knowledge Graph Framework. It ingests "
        "datasets, profiles them, discovers join keys and cross-domain relationships, detects anomalies with "
        "Isolation Forest, processes review text with NLP, and builds a knowledge graph of customers, orders, "
        "products, sellers, payments and reviews from the Olist e-commerce data. New datasets can be uploaded at "
        "any time; the framework proposes links, learns from the user's decisions and moves the graph to a new version."))
    return docs


def _flatten(value, prefix=""):
    out = []
    if isinstance(value, dict):
        for k, v in value.items():
            out.extend(_flatten(v, f"{prefix} {k}".strip()))
    elif isinstance(value, list):
        if value and all(isinstance(x, dict) for x in value):
            out.append((f"{prefix} items".strip(), len(value)))
        elif len(value) <= 8:
            out.append((prefix or "values", ", ".join(map(str, value))))
        else:
            out.append((f"{prefix} count".strip(), len(value)))
    elif value is not None and str(value) != "":
        text = f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else str(value)
        out.append((prefix or "value", text[:120]))
    return out


def _schema(path):
    try:
        if pq is not None:
            f = pq.ParquetFile(path)
            return [(fld.name, str(fld.type)) for fld in f.schema_arrow], f.metadata.num_rows
        frame = pd.read_parquet(path)
        return [(c, str(t)) for c, t in frame.dtypes.items()], len(frame)
    except Exception:
        return [], 0


# ---------------------------------------------------------------- exact lookups
class ValueIndex:
    """Counts of values in the categorical columns of every processed dataset.

    Lets the assistant answer "how many customers are in RJ" or "how many orders were canceled".
    Only columns with <= ``max_distinct`` values are indexed, so IDs and measures are skipped.
    """

    def __init__(self, root, max_distinct=6000, max_datasets=40):
        self.entries = {}          # lower-case value -> [(dataset, column, count, rows)]
        processed = Path(root) / "datasets" / "processed"
        if not processed.exists():
            return
        for path in sorted(processed.rglob("*.parquet"))[:max_datasets]:
            cols, rows = _schema(path)
            text_cols = [c for c, t in cols
                         if t in ("str", "object", "category") or "string" in t or t.startswith("dictionary")]
            for col in text_cols:
                try:
                    series = pd.read_parquet(path, columns=[col])[col]
                except Exception:
                    continue
                sample = series.dropna().astype(str).head(50)
                if len(sample) and sample.str.fullmatch(r"[0-9a-f]{32}").all():
                    continue           # hash IDs are looked up in the graph, not counted as values
                vc = series.dropna().astype(str).value_counts()
                if len(vc) == 0 or len(vc) > max_distinct or pd.Series(vc.index, dtype=str).str.len().mean() > 40:
                    continue
                for value, cnt in vc.items():
                    key = value.strip().lower()
                    if len(key) >= 2:
                        self.entries.setdefault(key, []).append((path.stem, col, int(cnt), rows))

    STOP = {"no", "yes", "the", "and", "for", "are", "how", "many", "in", "of", "on", "to", "is", "a", "an",
            "it", "at", "by", "or", "be", "as", "me", "my", "we", "do", "id", "ok", "us"}

    ENGLISH_SHORT = {"am", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if", "in", "is", "it", "me", "my",
                     "no", "of", "oh", "ok", "on", "or", "so", "to", "up", "us", "we", "ma", "pa", "pi", "se", "es"}

    def find(self, question, limit=6):
        """Values mentioned in the question, longest phrases first."""
        words = re.findall(r"[a-z0-9_]+", question.lower())
        hits, used = [], set()
        for size in (4, 3, 2, 1):
            for i in range(len(words) - size + 1):
                span = range(i, i + size)
                if used & set(span):
                    continue
                phrase = " ".join(words[i:i + size])
                for candidate in (phrase, phrase.replace(" ", "_")):
                    if candidate in self.STOP or candidate not in self.entries:
                        continue
                    if (size == 1 and len(candidate) <= 2 and candidate in self.ENGLISH_SHORT
                            and not re.search(rf"\b{candidate.upper()}\b", question)):
                        continue           # "to", "go", "am" are words; as codes they must be typed TO, GO, AM
                    hits.append((candidate, self.entries[candidate]))
                    used |= set(span)
                    break
        return hits[:limit]


class EntityLookup:
    """Exact entity search in the knowledge-graph FTS5 index (logs/knowledge_graph_search.sqlite)."""

    ID_RE = re.compile(r"\b[0-9a-f]{8,32}\b")

    def __init__(self, root):
        self.db = Path(root) / "logs" / "knowledge_graph_search.sqlite"

    @property
    def available(self):
        return self.db.exists()

    def find(self, question, limit=3):
        if not self.available:
            return []
        ids = self.ID_RE.findall(question.lower())
        if not ids:
            return []
        out = []
        try:
            con = sqlite3.connect(f"file:{self.db.resolve()}?mode=ro", uri=True, timeout=3)
            con.row_factory = sqlite3.Row
            for token in ids[:2]:
                q = f'"{token}"*'
                ents = con.execute("SELECT entity_id, entity_type, searchable FROM entities_fts "
                                   "WHERE entities_fts MATCH ? LIMIT ?", (q, limit)).fetchall()
                rels = con.execute("SELECT source_id, target_id, relationship_type FROM relationships_fts "
                                   "WHERE relationships_fts MATCH ? LIMIT 12", (q,)).fetchall()
                for e in ents:
                    out.append({"entity_id": e["entity_id"], "entity_type": e["entity_type"],
                                "details": e["searchable"][:400],
                                "relationships": [(r["source_id"], r["relationship_type"], r["target_id"])
                                                  for r in rels
                                                  if e["entity_id"] in (r["source_id"], r["target_id"])][:8]})
            con.close()
        except sqlite3.Error:
            return []
        return out[:limit]


class AnomalyLookup:
    """Order ID -> why it was flagged (anomaly explanations and impossible-record rules)."""

    def __init__(self, root):
        self.flagged, self.issues = {}, {}
        pipe = Path(root) / "logs" / "pipeline"
        try:
            frame = pd.read_csv(pipe / "olist_anomaly_investigation.csv")
            if "order_id" in frame.columns and "explanation" in frame.columns:
                for r in frame[["order_id", "anomaly_type", "severity", "explanation"]].itertuples(index=False):
                    self.flagged[str(r.order_id).lower()] = (r.anomaly_type, r.severity, r.explanation)
        except Exception:
            pass
        try:
            frame = pd.read_csv(pipe / "olist_data_integrity_issues.csv")
            for r in frame[["order_id", "issue", "explanation"]].itertuples(index=False):
                self.issues[str(r.order_id).lower()] = (r.issue, r.explanation)
        except Exception:
            pass

    def find(self, question):
        out = []
        for token in EntityLookup.ID_RE.findall(question.lower()):
            if token in self.flagged:
                kind, severity, why = self.flagged[token]
                out.append(f"Order `{token}` was **flagged as an anomaly** ({kind}, {severity} severity). {why}")
            if token in self.issues:
                issue, why = self.issues[token]
                out.append(f"Order `{token}` is an **impossible record** ({issue}). {why}")
        return out
