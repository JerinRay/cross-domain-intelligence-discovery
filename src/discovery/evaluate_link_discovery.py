"""
Evaluate join-link discovery: the old rule (every DiscoveryEngine relationship is
suggested) versus the semantic link scorer (only plausible joins are suggested).

Ground truth = the documented Olist schema joins, plus the designed links of the
sample datasets. Every other candidate is counted as a false link.

Candidate generation:
  * old rule  - sampled DiscoveryEngine only (as before the upgrade)
  * new       - DiscoveryEngine + full-column scan of key-like columns, then the
                semantic scorer decides what is suggested
A true join that a method never proposes counts as a false negative for it.

Run from the project root:
    python -m src.discovery.evaluate_link_discovery
    python -m src.discovery.evaluate_link_discovery --extra path/to/sample_datasets path/to/loan.csv

Writes logs/evaluation/link_discovery_eval.json and .md
"""
import argparse
import itertools
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.discovery.engine import DiscoveryEngine
from src.discovery.link_scorer import SUGGEST_THRESHOLD, full_scan_candidates, pair_features, prior_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OLIST = {
    "customers": "olist_customers_dataset", "orders": "olist_orders_dataset",
    "items": "olist_order_items_dataset", "payments": "olist_order_payments_dataset",
    "reviews": "olist_order_reviews_dataset", "products": "olist_products_dataset",
    "sellers": "olist_sellers_dataset", "geolocation": "olist_geolocation_dataset",
    "translation": "product_category_name_translation",
}
_O = OLIST
GROUND_TRUTH = [
    # documented Olist schema joins
    (_O["orders"], "customer_id", _O["customers"], "customer_id"),
    (_O["items"], "order_id", _O["orders"], "order_id"),
    (_O["payments"], "order_id", _O["orders"], "order_id"),
    (_O["reviews"], "order_id", _O["orders"], "order_id"),
    (_O["items"], "order_id", _O["payments"], "order_id"),
    (_O["items"], "order_id", _O["reviews"], "order_id"),
    (_O["payments"], "order_id", _O["reviews"], "order_id"),
    (_O["items"], "product_id", _O["products"], "product_id"),
    (_O["items"], "seller_id", _O["sellers"], "seller_id"),
    (_O["products"], "product_category_name", _O["translation"], "product_category_name"),
    (_O["customers"], "customer_zip_code_prefix", _O["geolocation"], "geolocation_zip_code_prefix"),
    (_O["sellers"], "seller_zip_code_prefix", _O["geolocation"], "geolocation_zip_code_prefix"),
    (_O["customers"], "customer_zip_code_prefix", _O["sellers"], "seller_zip_code_prefix"),
    (_O["customers"], "customer_city", _O["geolocation"], "geolocation_city"),
    (_O["sellers"], "seller_city", _O["geolocation"], "geolocation_city"),
    (_O["customers"], "customer_city", _O["sellers"], "seller_city"),
    (_O["customers"], "customer_state", _O["geolocation"], "geolocation_state"),
    (_O["sellers"], "seller_state", _O["geolocation"], "geolocation_state"),
    (_O["customers"], "customer_state", _O["sellers"], "seller_state"),
    # designed links of the sample datasets (sample_datasets.zip)
    ("brazil_states", "state", _O["customers"], "customer_state"),
    ("brazil_states", "state", _O["sellers"], "seller_state"),
    ("brazil_states", "state", _O["geolocation"], "geolocation_state"),
    ("category_marketing_campaigns", "product_category_name", _O["products"], "product_category_name"),
    ("category_marketing_campaigns", "product_category_name", _O["translation"], "product_category_name"),
    ("payment_method_fees", "payment_type", _O["payments"], "payment_type"),
    ("order_status_sla", "order_status", _O["orders"], "order_status"),
    # blind-test datasets (written only to test the scorer, not used to design it)
    ("product_returns", "order_id", _O["orders"], "order_id"),
    ("product_returns", "order_id", _O["items"], "order_id"),
    ("product_returns", "order_id", _O["payments"], "order_id"),
    ("product_returns", "order_id", _O["reviews"], "order_id"),
    ("product_returns", "product_id", _O["products"], "product_id"),
    ("product_returns", "product_id", _O["items"], "product_id"),
    ("store_locations", "store_zip", _O["geolocation"], "geolocation_zip_code_prefix"),
    ("store_locations", "store_zip", _O["customers"], "customer_zip_code_prefix"),
    ("store_locations", "store_zip", _O["sellers"], "seller_zip_code_prefix"),
]


def _key(ds_a, col_a, ds_b, col_b):
    return frozenset({(ds_a, col_a), (ds_b, col_b)})


TRUTH = {_key(*t) for t in GROUND_TRUTH}


def _load(path):
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".json":
        return pd.read_json(path)
    return pd.read_excel(path)


def _find_olist(processed_dir):
    found = {}
    for stem in OLIST.values():
        for cand in (processed_dir / "olist" / f"{stem}.parquet", processed_dir / f"{stem}.parquet"):
            if cand.exists():
                found[stem] = cand
                break
    return found


def _metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn, "suggested": tp + fp}


def evaluate(processed_dir=None, extra_paths=(), sample_rows=20000):
    processed_dir = Path(processed_dir or PROJECT_ROOT / "datasets" / "processed")
    datasets = _find_olist(processed_dir)
    for extra in extra_paths:
        extra = Path(extra)
        if not extra.exists():
            raise FileNotFoundError(f"--extra path not found: {extra}")
        files = sorted(extra.glob("*.*")) if extra.is_dir() else [extra]
        for f in files:
            if f.suffix.lower() in (".csv", ".parquet", ".json", ".xlsx", ".xls"):
                datasets[f.stem] = f
    if len(datasets) < 2:
        raise FileNotFoundError(f"Olist datasets not found in {processed_dir} (or {processed_dir / 'olist'})")

    full = {name: _load(path) for name, path in datasets.items()}
    sample = {name: (df.sample(sample_rows, random_state=42) if len(df) > sample_rows else df).reset_index(drop=True)
              for name, df in full.items()}
    engine = DiscoveryEngine(sample_size=5000)
    rows, started = [], time.time()
    for a, b in itertools.combinations(sorted(datasets), 2):
        try:
            rels = engine.analyze(sample[a], sample[b], a, b)["relationship_discovery"]["relationships"]
        except Exception as exc:                        # one bad pair must not stop the evaluation
            print(f"skipped {a} vs {b}: {exc}")
            continue
        pairs = [(r["column_a"], r["column_b"], r["overlap_coefficient"], "engine") for r in rels]
        seen = {_key(a, ca, b, cb) for ca, cb, _, _ in pairs}
        for x, y, flip in ((a, b, False), (b, a, True)):         # scan both directions
            for cx, cy, share in full_scan_candidates(sample[x], sample[y], lambda col, y=y: full[y][col]):
                ca, cb = (cy, cx) if flip else (cx, cy)
                if _key(a, ca, b, cb) not in seen:
                    seen.add(_key(a, ca, b, cb))
                    pairs.append((ca, cb, share, "full_scan"))
        for ca, cb, overlap, source in pairs:
            feats, meta = pair_features(ca, full[a][ca], cb, full[b][cb], overlap)
            prior, reasons = prior_score(feats, meta)
            rows.append({
                "dataset_a": a, "column_a": ca, "dataset_b": b, "column_b": cb, "source": source,
                "is_true_link": _key(a, ca, b, cb) in TRUTH,
                "scorer_score": prior, "scorer_suggests": prior >= SUGGEST_THRESHOLD,
                "kinds": f"{meta['kind_a']} ↔ {meta['kind_b']}", "reason": reasons[0],
            })

    names = set(datasets)
    reachable = {t for t in TRUTH if all(ds in names for ds, _ in t)}
    engine_rows = [r for r in rows if r["source"] == "engine"]
    found_true = {_key(r["dataset_a"], r["column_a"], r["dataset_b"], r["column_b"]) for r in rows if r["is_true_link"]}
    missed_by_engine = len(reachable - {_key(r["dataset_a"], r["column_a"], r["dataset_b"], r["column_b"])
                                        for r in engine_rows if r["is_true_link"]})
    missed_by_both = len(reachable - found_true)

    def score(suggested_rows):
        tp = sum(r["is_true_link"] for r in suggested_rows)
        fp = len(suggested_rows) - tp
        fn = len(reachable) - tp
        return _metrics(tp, fp, fn)

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": sorted(names), "candidates": len(rows), "engine_candidates": len(engine_rows),
        "true_links_in_scope": len(reachable), "true_links_never_proposed_by_engine": missed_by_engine,
        "true_links_never_proposed_by_either": missed_by_both,
        "old_rule": score(engine_rows),
        "semantic_scorer": score([r for r in rows if r["scorer_suggests"]]),
        "seconds": round(time.time() - started, 1),
        "false_links_removed": [r for r in rows if not r["is_true_link"] and not r["scorer_suggests"]],
        "false_links_kept": [r for r in rows if not r["is_true_link"] and r["scorer_suggests"]],
        "true_links_lost": [r for r in rows if r["is_true_link"] and not r["scorer_suggests"]],
    }
    return result


def to_markdown(res):
    o, s = res["old_rule"], res["semantic_scorer"]
    lines = [
        "# Link discovery evaluation", "",
        f"Datasets: {len(res['datasets'])} · true links in scope: {res['true_links_in_scope']} · "
        f"candidates: {res['engine_candidates']} from the sampled engine, "
        f"{res['candidates'] - res['engine_candidates']} more from the full-column scan", "",
        f"True links the sampled engine never proposed: {res['true_links_never_proposed_by_engine']} · "
        f"never proposed by engine + scan: {res['true_links_never_proposed_by_either']}", "",
        "| Method | Suggested | True links found | False links | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|---|",
        f"| Old: sampled engine, suggest every candidate | {o['suggested']} | {o['tp']} | {o['fp']} | "
        f"{o['precision']:.1%} | {o['recall']:.1%} | {o['f1']:.3f} |",
        f"| New: engine + full scan + semantic scorer | {s['suggested']} | {s['tp']} | {s['fp']} | "
        f"{s['precision']:.1%} | {s['recall']:.1%} | {s['f1']:.3f} |", "",
        f"False links removed by the scorer: {len(res['false_links_removed'])} · "
        f"false links kept: {len(res['false_links_kept'])} · true links lost: {len(res['true_links_lost'])}", "",
    ]
    if res["true_links_lost"]:
        lines += ["## True links the scorer hid", ""] + [
            f"- {r['dataset_a']}.{r['column_a']} ↔ {r['dataset_b']}.{r['column_b']} "
            f"(score {r['scorer_score']}, {r['reason']})" for r in res["true_links_lost"]] + [""]
    if res["false_links_kept"]:
        lines += ["## False links the scorer still suggested", ""] + [
            f"- {r['dataset_a']}.{r['column_a']} ↔ {r['dataset_b']}.{r['column_b']} (score {r['scorer_score']})"
            for r in res["false_links_kept"]] + [""]
    lines += ["## Examples of removed coincidences", ""] + [
        f"- {r['dataset_a']}.{r['column_a']} ↔ {r['dataset_b']}.{r['column_b']}: {r['reason']}"
        for r in res["false_links_removed"][:12]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--processed-dir", default=None, help="folder with the processed Olist Parquet files")
    parser.add_argument("--extra", nargs="*", default=[], help="extra datasets/folders to mix in (e.g. sample_datasets)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "logs" / "evaluation"))
    args = parser.parse_args()
    res = evaluate(args.processed_dir, args.extra)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "link_discovery_eval.json").write_text(json.dumps(res, indent=2, default=str))
    md = to_markdown(res)
    (out / "link_discovery_eval.md").write_text(md)
    print(md)
    print(f"Saved: {out / 'link_discovery_eval.md'}")


if __name__ == "__main__":
    main()
