"""
Retrieval assistant for the Cross-Domain Intelligence project.

ask(question) ->
    1. exact lookups: entity IDs in the knowledge-graph search index, and values
       (states, cities, statuses, categories ...) in the datasets
    2. TF-IDF retrieval over the project's knowledge documents (with synonyms)
    3. an answer built only from what was retrieved, plus the list of sources
       - offline: the most relevant facts, quoted from the sources
       - with a Gemini API key: Gemini writes the answer from the numbered sources and cites them
"""
import json
import re
import urllib.request

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.assistant.knowledge_base import AnomalyLookup, EntityLookup, ValueIndex, build_documents

SYNONYMS = {
    "anomaly": "anomaly anomalies outlier unusual flagged isolation forest",
    "anomalies": "anomaly anomalies outlier unusual flagged",
    "outlier": "anomaly anomalies outlier unusual",
    "unusual": "anomaly anomalies unusual flagged",
    "why": "why reason reasons flagged", "reason": "reason reasons why flagged",
    "reasons": "reason reasons why flagged", "late": "late delivery reason", "slow": "slow reason",
    "impossible": "impossible integrity records error", "error": "error impossible integrity",
    "errors": "error impossible integrity", "integrity": "integrity impossible records",
    "fraud": "anomaly anomalies fraud unusual",
    "link": "link links relationship join candidate",
    "links": "link links relationship join candidate",
    "join": "join link relationship key",
    "relationship": "relationship relationships link edges",
    "relationships": "relationship relationships link edges",
    "health": "health status services operational",
    "healthy": "health status services operational",
    "status": "status health pipeline",
    "graph": "graph knowledge entities relationships nodes",
    "node": "entities nodes graph", "nodes": "entities nodes graph", "edges": "relationships edges",
    "entities": "entities nodes graph",
    "version": "version evolving upload",
    "upload": "upload uploaded dataset version", "uploaded": "upload uploaded dataset",
    "discovery": "discovery scan cross-domain hypotheses pairs",
    "discover": "discovery scan cross-domain hypotheses",
    "dataset": "dataset datasets rows columns", "datasets": "dataset datasets rows columns",
    "table": "dataset datasets columns", "column": "columns dataset",
    "pipeline": "pipeline stages run",
    "accuracy": "precision recall f1 evaluation", "precision": "precision recall f1 evaluation",
    "evaluation": "evaluation precision recall f1", "model": "model learned link logistic",
    "learn": "learned model decisions", "community": "communities community",
    "review": "review reviews", "payment": "payment payments", "seller": "seller sellers",
    "customer": "customer customers", "product": "product products", "order": "order orders",
    "influential": "influential influence top important", "important": "influential influence top important",
    "top": "top influential most", "best": "top influential most", "biggest": "top influential biggest revenue",
    "risky": "risk risky bad unreliable", "risk": "risk risky", "bad": "risk risky bad",
    "connected": "connected path connection", "sellers": "seller sellers", "products": "product products",
}
MIN_SCORE = 0.06
INTRO = ("Hi! I'm Aurora, your data intelligence assistant. I answer from this project's own data: the pipeline run, anomalies, "
         "why each order was flagged, the knowledge graph, cross-domain discoveries, every dataset and its columns, uploaded "
         "datasets and their suggested or hidden links, the link model and its evaluation. Paste an order or customer "
         "ID to look it up, or ask about a value such as SP, boleto or canceled. Each answer lists its sources.")


class ProjectAssistant:
    def __init__(self, root, live_facts=None, build_value_index=True, values=None, entities=None, graph=None):
        """values / entities: pass prebuilt indexes to reuse them (the dashboard caches them)."""
        self.root = root
        self.docs = build_documents(root, live_facts)
        self.values = values if values is not None else (ValueIndex(root) if build_value_index else None)
        self.entities = entities if entities is not None else EntityLookup(root)
        self.anomalies = AnomalyLookup(root)
        self.graph = graph            # optional GraphIntelligence: paths between records, seller risk
        corpus = [f"{d['title']} {d['title']} {d['text']}" for d in self.docs]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                                          token_pattern=r"(?u)\b[\w-]{2,}\b")
        self.matrix = self.vectorizer.fit_transform(corpus) if corpus else None
        self.aliases = [_aliases(d) for d in self.docs]
        uploads = {d["id"].split(":", 1)[1] for d in self.docs if d["kind"] == "upload"}
        for i, d in enumerate(self.docs):             # an uploaded file also has a dataset doc: let the upload doc lead
            if d["kind"] == "dataset" and d["id"].split(":", 1)[-1] in uploads:
                self.aliases[i] = set()
        firsts = {}                                   # "loan" -> loan_eligibility_prediction, if no other name starts so
        for i, d in enumerate(self.docs):
            if d["kind"] in ("dataset", "upload") and ":" in d["id"]:
                first = re.sub(r"^olist_", "", d["id"].split(":", 1)[1].lower()).split("_")[0]
                if len(first) >= 4:
                    firsts.setdefault(first, set()).add(d["id"].split(":", 1)[1])
        for i, d in enumerate(self.docs):
            if d["kind"] in ("dataset", "upload") and ":" in d["id"]:
                first = re.sub(r"^olist_", "", d["id"].split(":", 1)[1].lower()).split("_")[0]
                if len(firsts.get(first, ())) == 1 and not (d["kind"] == "dataset"
                                                             and d["id"].split(":", 1)[1] in uploads):
                    self.aliases[i].add(first)
        self.title_words = [{_stem(w) for w in re.findall(r"[a-z0-9]+", d["title"].lower()) if w not in STOP}
                            for d in self.docs]

    # ------------------------------------------------------------ retrieval
    def _expand(self, question):
        words = re.findall(r"[a-z0-9_]+", question.lower())
        return question + " " + " ".join(SYNONYMS.get(w, "") for w in words)

    def retrieve(self, question, k=4):
        if self.matrix is None:
            return []
        q = self.vectorizer.transform([self._expand(question)])
        scores = linear_kernel(q, self.matrix).ravel()
        text = " " + re.sub(r"[^a-z0-9_]+", " ", question.lower()) + " "
        qwords = {_stem(w) for w in text.split()}
        table_words = bool(re.search(r"\b(dataset|datasets|table|tables|column|columns|file|schema|rows|fields)\b", text))
        for i in range(len(self.docs)):
            if any(f" {a} " in text and ("_" in a or " " in a or table_words) for a in self.aliases[i]):
                # the question names this dataset / upload ("orders" alone only counts next to dataset/table words)
                scores[i] += 0.35 if self.docs[i]["kind"] == "upload" else 0.30
            tw = self.title_words[i]
            if tw:                                                     # the question repeats the document's title
                scores[i] += 0.15 * len(tw & qwords) / len(tw)
        order = scores.argsort()[::-1][:k]
        return [(self.docs[i], float(scores[i])) for i in order if scores[i] >= MIN_SCORE]

    # ------------------------------------------------------------ answering
    def ask(self, question, history=None, gemini_key="", gemini_model="gemini-2.0-flash"):
        question = (question or "").strip()
        if re.fullmatch(r"(hi|hello|hey|help|who are you|what can you do|what are you)[\s?!.]*", question.lower()):
            return {"answer": INTRO, "mode": "local", "sources": [], "confidence": 1.0}
        facts, sources = [], []

        for line in self._graph_facts(question):
            facts.append(line)
            sources.append({"title": "Graph intelligence", "source": "logs/graph_intelligence"})

        for line in self.anomalies.find(question):
            facts.append(line)
            sources.append({"title": "Anomaly explanations", "source": "olist_anomaly_investigation.csv"})

        for ent in self.entities.find(question):
            details = ent["details"].replace(ent["entity_id"], "", 1).strip()
            if details.startswith(ent["entity_type"]):
                details = details[len(ent["entity_type"]):].strip()
            details = re.sub(r"\b([a-z]+(?:_[a-z]+)+) ", r"\1: ", details)      # order_status delivered -> order_status: delivered
            lines = [f"**{ent['entity_type']}** `{ent['entity_id']}`: {details}"]
            if ent["relationships"]:
                lines.append("Connections: " + "; ".join(f"{s} —{t}→ {o}" for s, t, o in ent["relationships"]))
            facts.append("\n".join(lines))
            sources.append({"title": f"Graph entity {ent['entity_type']}", "source": "knowledge_graph_search.sqlite"})

        if self.values is not None:
            for value, places in self.values.find(question):
                rows = sorted(places, key=lambda p: -p[2])[:4]
                facts.append(f"**'{value}'** appears in " + "; ".join(
                    f"{ds}.{col}: {cnt:,} of {total:,} rows ({cnt / max(total, 1):.1%})" for ds, col, cnt, total in rows) + ".")
                sources.extend({"title": f"Dataset: {ds}", "source": f"{ds}.{col}"} for ds, col, _, _ in rows[:2])

        hits = self.retrieve(question)
        if any(s["title"] in ("Anomaly explanations", "Graph intelligence") or s["title"].startswith("Graph entity")
               for s in sources):
            hits = []                 # an exact order / customer answer: no extra paragraphs
        elif facts:                     # an exact lookup answered it: keep only documents that clearly add something
            hits = [(d, sc) for d, sc in hits if sc >= 0.25 and d["kind"] != "dataset"][:2]
        for doc, _score in hits:
            sources.append({"title": doc["title"], "source": doc["source"]})

        if gemini_key:
            try:
                return self._gemini(question, history, facts, hits, gemini_key, gemini_model, sources)
            except Exception as exc:                                   # fall back to the offline answer
                answer = self._local(question, facts, hits)
                answer["answer"] += f"\n\n_(Gemini unavailable: {type(exc).__name__}; answered from project data.)_"
                answer["sources"] = _dedupe(sources)
                return answer
        answer = self._local(question, facts, hits)
        answer["sources"] = _dedupe(sources)
        return answer

    def _graph_facts(self, question):
        """Two IDs -> how they are connected; a seller ID -> its influence and risk."""
        if self.graph is None:
            return []
        ids = re.findall(r"\b[0-9a-f]{8,32}\b", question.lower())
        nodes = []
        for token in ids[:3]:
            found = self.graph.resolve(token)
            if found:
                nodes.append(found[0])
        out = []
        if len(nodes) >= 2:
            path = self.graph.shortest_path(nodes[0], nodes[1])
            out.append(self.graph.describe_path(path))
        summary = self.graph.summary or {}
        for node in nodes:
            if node.startswith("seller:"):
                sid = node.split(":", 1)[1]
                risk = next((r for r in summary.get("risky_sellers", []) if r["id"] == sid), None)
                top = next((i + 1 for i, r in enumerate(summary.get("top_sellers", [])) if r["id"] == sid), None)
                bits = [f"Seller `{sid}`"]
                if top:
                    bits.append(f"is #{top} by influence in the knowledge graph")
                if risk:
                    bits.append(f"has **{risk['risk_level']} risk**: {risk['reason']}")
                elif summary.get("risky_sellers") is not None:
                    bits.append("is not on the risky-seller list")
                out.append(" ".join(bits[:1]) + " " + "; ".join(bits[1:]) + ".")
        return out

    def _local(self, question, facts, hits):
        if not facts and not hits:
            return {"answer": ("I couldn't find that in the project data. I can answer about the pipeline, anomalies, "
                               "the knowledge graph, discoveries, datasets and their columns, uploaded datasets and their "
                               "links, the link model and the evaluation. You can also paste an order or customer ID, or "
                               "ask about a value such as a state (SP), a payment type or an order status."),
                    "mode": "local", "confidence": 0.0}
        parts = list(facts)
        if facts and hits:                       # the exact count already answers it
            hits = [(d, sc) for d, sc in hits if d["kind"] != "dataset"]
        if hits:
            best_doc, best = hits[0]
            parts.append(_best_sentences(best_doc["text"], question, 4))
            for doc, score in hits[1:3]:
                same_name = doc["id"].split(":")[-1] == best_doc["id"].split(":")[-1]
                if same_name or (score >= 0.6 * best and doc is hits[1][0] and doc["kind"] == best_doc["kind"] == "report"):
                    parts.append(_best_sentences(doc["text"], question, 2))
        unique = []
        for p in parts:                          # never show the same paragraph twice
            if p and p not in unique:
                unique.append(p)
        return {"answer": "\n\n".join(unique), "mode": "local",
                "confidence": round(hits[0][1], 3) if hits else 1.0}

    def _gemini(self, question, history, facts, hits, key, model, sources):
        numbered = [f"[{i + 1}] {f}" for i, f in enumerate(facts)]
        numbered += [f"[{len(facts) + i + 1}] {d['title']}: {d['text']}" for i, (d, _) in enumerate(hits)]
        prompt = ("You are the assistant inside a data-intelligence dashboard. Answer the question using ONLY the "
                  "numbered sources. Cite sources like [1]. If the sources do not contain the answer, say so. "
                  "Be concise.\n\nSOURCES:\n" + "\n".join(numbered) + f"\n\nQUESTION: {question}")
        contents = [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
                    for m in (history or [])[-6:]]
        contents.append({"role": "user", "parts": [{"text": prompt}]})
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}",
            data=json.dumps({"contents": contents, "generationConfig": {"temperature": 0.2, "maxOutputTokens": 700}}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        text = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        return {"answer": text or "No response.", "mode": "gemini", "sources": _dedupe(sources),
                "confidence": round(hits[0][1], 3) if hits else 1.0}


STOP = {"the", "a", "an", "of", "and", "to", "in", "is", "are", "for", "on", "by", "with", "dataset", "olist",
        "stage", "graph"}


def _stem(word):
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _aliases(doc):
    """Names a user might type for a dataset or upload: olist_orders_dataset -> orders, orders dataset ..."""
    if doc["kind"] not in ("dataset", "upload") or ":" not in doc["id"]:
        return set()
    name = doc["id"].split(":", 1)[1].lower()
    short = re.sub(r"^olist_|_dataset$", "", name)
    out = {name, short, short.replace("_", " ")}
    return {a for a in out if len(a) >= 4}


def _best_sentences(text, question, n):
    """The n sentences of a document that share most words with the question (kept in original order)."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if s.strip()]
    if len(sentences) <= n:
        return text
    words = re.findall(r"[a-z0-9_]+", question.lower())
    own = {_stem(w) for w in words} - STOP                       # the user's own words count double
    extra = {_stem(w) for w in re.findall(r"[a-z0-9]+", " ".join(SYNONYMS.get(x, "") for x in words))} - STOP - own

    def overlap(i):
        sw = {_stem(w) for w in re.findall(r"[a-z0-9_]+", sentences[i].lower())}
        return 2 * len(own & sw) + len(extra & sw)

    scored = sorted(range(len(sentences)), key=lambda i: (-overlap(i), i))
    keep = sorted(set([0] + scored[:n - 1]))           # always keep the lead sentence
    return " ".join(sentences[i] for i in keep)


def _dedupe(sources):
    seen, out = set(), []
    for s in sources:
        key = s["title"]
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out[:6]
