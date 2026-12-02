# An Autonomous Cross-Domain Intelligence Discovery and Self-Evolving Knowledge Graph Framework

## 1. Project Overview

This project aims to develop an autonomous AI framework capable of discovering meaningful patterns, extracting knowledge, identifying anomalies, and reasoning across multiple independent data domains.

The framework integrates structured and unstructured data analysis, machine learning, natural language processing, and knowledge graph technologies to build an evidence-grounded intelligence system.

It will also investigate controlled knowledge evolution by detecting changes, identifying conflicting information, and updating knowledge representations based on validated evidence.

## 2. Problem Statement

Traditional data analytics systems generally operate within isolated datasets and predefined analytical workflows.

They often lack the ability to:
- Discover previously unknown relationships across independent domains.
- Combine structured and unstructured information.
- Maintain evidence and provenance for discovered knowledge.
- Detect evolving patterns and conflicting information.
- Update knowledge representations based on newly available evidence.

This project aims to address these limitations through an integrated intelligence discovery framework.

## 3. Project Objectives

1. Develop an automated multi-source data ingestion system.
2. Perform intelligent data profiling and understanding.
3. Discover hidden patterns using machine learning.
4. Identify unusual patterns using anomaly detection.
5. Extract entities and semantic information from text.
6. Discover evidence-supported cross-domain relationships.
7. Construct an evidence-grounded knowledge graph.
8. Track knowledge changes through graph versioning.
9. Detect data drift and conflicting information.
10. Implement controlled knowledge and model updates.
11. Provide explainable results with evidence provenance.

## 4. Proposed Architecture

The framework will contain the following major modules:

- Data Ingestion Engine
- Intelligent Data Understanding
- Pattern Discovery Engine
- Anomaly Detection Engine
- NLP Intelligence Engine
- Cross-Domain Reasoning Engine
- Knowledge Graph Engine
- Knowledge Evolution Engine
- Explainability and Visualization Layer

## 5. Dataset Sources

**Implemented and evaluated: Brazilian E-Commerce (Olist).** Its seven linked tables are
treated as separate domains: Customers, Orders, Order Items, Products, Sellers, Payments
and Reviews (plus Geolocation for inventory). Cross-domain discovery, the knowledge graph,
anomaly detection and NLP all run on these tables.

Any further dataset (CSV, JSON, Parquet or Excel) can be added at run time through the
dashboard's **Add Dataset** page; the self-evolving graph then proposes links to it.

Planned for future evaluation (not yet implemented):

| Dataset | Domain |
|---|---|
| Online Retail II | Retail |
| Credit Card Fraud Detection | Financial transactions |
| 20 Newsgroups | Text and document classification |

Cross-domain relationships are treated as hypotheses unless supported by evidence;
unrelated records are not artificially joined.

## 6. Technology Stack

### Programming
- Python 3.12

### Data Processing
- NumPy
- Pandas
- Polars
- PyArrow
- SciPy

### Machine Learning
- Scikit-learn
- PyTorch (planned)

### Graph Processing
- NetworkX

### Visualization
- Streamlit (dashboard)
- Plotly

### Planned Extensions
- Text embeddings and vector search
- FastAPI
- PostgreSQL

## 7. Expected Outcomes

The expected outcome is a modular research prototype that can:

- Ingest and understand multiple data sources.
- Discover patterns and anomalies.
- Extract semantic knowledge from text.
- Identify evidence-supported relationships across domains.
- Build and maintain a provenance-aware knowledge graph.
- Detect changes and conflicts in accumulated knowledge.
- Explain its findings through traceable evidence.

## 8. Development Status

Implemented: ingestion, data understanding, join-key and cross-domain discovery,
Isolation Forest anomaly detection, review-text NLP, knowledge graph (build, validate,
export, SQLite search index, community detection), explainability, the self-evolving
graph (upload → link candidates → accept/reject → new graph version) and the Streamlit
dashboard.

### Link discovery (how uploaded datasets are connected)

When a dataset is added, candidate joins come from two sources: the sampled
DiscoveryEngine and a **full-column scan** of key-like columns (IDs, codes,
categories). Every candidate is then judged by the **semantic link scorer**
(`src/discovery/link_scorer.py`):

- **What kind of data each column holds:** hash ID, integer ID, row number, short code,
  category, small set, measure, date or free text.
- **Value match on the full column**, not a sample, so large ID keys are not underestimated.
- **Name meaning:** abbreviations (`cust` → customer) and the core attribute
  (`customer_city` ≈ `geolocation_city`).
- **Coincidence checks:** row numbers (1, 2, 3…), small codes (0–3), measurements and
  free text are not treated as join keys.

Plausible joins are suggested for review. Likely coincidences are hidden with a
reason, and can still be reviewed. Each Accept or Reject retrains a logistic-regression
**link model** on your decisions, which then re-scores everything still open.

Evaluate it against the documented Olist joins:

```
python -m src.discovery.evaluate_link_discovery --extra path/to/sample_datasets
```

This writes precision, recall and F1 for the old rule and the new scorer to
`logs/evaluation/link_discovery_eval.md`.

### Explainable anomaly detection

Isolation Forest says *that* an order is unusual; `src/anomaly_detection/anomaly_reasons.py`
says *why*. Each flagged order is compared with the typical order (medians and
percentiles of every feature over all orders) and gets:

- a **reason type**: Late delivery, Slow delivery, Slow payment approval, Odd purchase time, …
- a **severity** (High / Medium / Low by anomaly score among flagged orders)
- a **plain-language explanation**, e.g. *"It arrived 44.6 days after the estimated
  delivery date; most orders arrive 10.3 days before the estimate (later than 99.3% of orders)."*

Factors are ranked by how rare they are, not by raw z-score, so skewed features such as
approval time don't dominate. **Data-integrity rules** also catch impossible records
(approved or delivered before the purchase), which Isolation Forest can miss when the
error is small. The pipeline writes `logs/pipeline/olist_anomaly_explanations.json` and
`logs/pipeline/olist_data_integrity_issues.csv`; the Intelligence page shows the reasons,
a per-order breakdown and the impossible records. To explain an existing anomaly file
without a full pipeline run:

```
python -m src.anomaly_detection.anomaly_reasons
```

### Graph intelligence

`src/knowledge_graph/graph_intelligence.py` rebuilds the knowledge graph as a sparse
matrix (the same nodes and edges as the graph loader; about 6 seconds for 578k nodes)
and answers three questions on the Knowledge Graph page:

- **Who matters most:** PageRank influence plus orders, revenue, customers and reviews for
  sellers and products; customers grouped by `customer_unique_id` and ranked by spend;
  how concentrated revenue and sales are.
- **Which sellers are risky:** late-delivery rate, average review and share of anomalous
  orders, shrunk toward the average for small sellers, with a written reason
  (e.g. *"Late on 37% of 107 delivered orders (all sellers: 6%); average review 3.5★"*).
  On a simulation with 4% planted bad sellers, *High* risk was 95% precise and
  High + Medium found 88% of them.
- **How two records are connected:** shortest path between any customer, order, product
  or seller, drawn as a chain and told as a sentence.

The pipeline builds it into `logs/graph_intelligence/`; to build it alone:

```
python -m src.knowledge_graph.graph_intelligence
```

### Project report (PDF)

**Reports → Generate PDF report** builds an 8-page report from the latest pipeline outputs:
executive summary, pipeline and datasets, anomalies with reasons, knowledge graph and graph
intelligence, discovery and the link-discovery evaluation, and method notes. From the
command line:

```
python -m src.reporting.project_report --author "Your Name"     # -> logs/reports/project_report.pdf
```

### Deployment

The dashboard runs in Docker (`docker compose up`) or on Streamlit Community Cloud using
a demo snapshot of the results (`python scripts/make_demo_snapshot.py`). See
[DEPLOY.md](DEPLOY.md).

### Project assistant (the ✦ Ask Aurora chat box)

The chat box answers from the project's own outputs (`src/assistant/`), a small
retrieval-augmented (RAG) assistant:

- **Knowledge index:** the pipeline report and each stage, anomaly results and the most
  unusual orders, the knowledge graph and communities, the cross-domain scan, every
  dataset's schema, uploads with their suggested and hidden links, the link model, the
  link-discovery evaluation and live System Health, searched with TF-IDF.
- **Exact lookups:** order / customer IDs are found in the knowledge-graph search index
  with their connections; values such as `SP`, `boleto` or `canceled` are counted in the
  datasets' categorical columns.
- **Answers with sources:** offline, the answer quotes the most relevant facts; with a
  Gemini API key, Gemini writes the answer only from the retrieved sources and cites
  them. Every answer lists its sources, and questions outside the project are declined.

The index rebuilds automatically after a pipeline run, an upload or an Accept/Reject.

### How to run

1. Install dependencies: `pip install -r requirements.txt`
   then the spaCy NER model: `python -m spacy download xx_ent_wiki_sm`
2. Download the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
   and unzip the CSV files into `datasets/raw/olist/`.
3. Run the pipeline from the project root: `python -m src.pipeline.run`
4. Start the dashboard from the project root: `streamlit run frontend/app.py`

Run the tests with `python -m pytest`.


## 9. Project Structure

```text
project/
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── external/
├── src/
│   ├── ingestion/
│   ├── data_understanding/
│   ├── discovery/
│   ├── anomaly_detection/
│   ├── nlp/
│   ├── reasoning/
│   ├── knowledge_graph/
│   ├── evolution/
│   └── explainability/
├── models/
├── knowledge_base/
├── experiments/
├── tests/
├── configs/
├── notebooks/
├── logs/
├── requirements.txt
└── README.md
```