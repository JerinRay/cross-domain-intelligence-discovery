"""
Incremental dataset onboarding + knowledge-graph evolution.

Uses your existing modules:
  ingestion      -> load_file, extract_metadata, validate_dataset, save_processed_file
  discovery      -> DiscoveryEngine (join keys + relationship hypotheses)
  knowledge_graph-> KnowledgeGraphBuilder + GraphEvolver (with evolution history)

Flow for ONE new dataset (nothing already in the graph is recomputed):
  1. ingest + validate + save Parquet
  2. profile columns
  3. compare ONLY the new dataset against each existing dataset (sampled, so RAM stays low)
  4. score every candidate with the semantic link scorer (src/discovery/link_scorer.py):
     plausible joins -> status=pending (shown for review),
     likely coincidences (row numbers, small codes, measures ...) -> status=hidden
  5. add Dataset + Column nodes to a schema-level knowledge graph, bump version
  6. user accepts/rejects candidates -> accepted ones become graph edges, and a logistic
     regression model is retrained on those decisions to re-score everything still open

State lives in knowledge_base/ (state.json + schema_graph.json), so nothing is lost on restart.
"""
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import pandas as pd

from src.discovery.engine import DiscoveryEngine
from src.discovery.link_scorer import (
    SUGGEST_THRESHOLD,
    LinkModel,
    confidence_label,
    full_scan_candidates,
    pair_features,
    prior_score,
)
from src.ingestion.data_loader import SUPPORTED_FORMATS, load_file, save_processed_file
from src.ingestion.metadata_extractor import (
    extract_metadata,
    generate_ingestion_report,
    validate_dataset,
)
from src.knowledge_graph.graph_builder import KnowledgeGraphBuilder
from src.knowledge_graph.graph_evolver import GraphEvolver


def _slug(text):
    return re.sub(r"[^a-z0-9_]+", "_", str(text).strip().lower()).strip("_") or "dataset"


def _norm(col):
    return "".join(ch.lower() for ch in str(col) if ch.isalnum())


def _now():
    return datetime.now(timezone.utc).isoformat()


class IncrementalUpdater:
    def __init__(self, root=".", sample_rows=20000):
        self.root = Path(root)
        self.processed_dir = self.root / "datasets" / "processed"
        self.state_dir = self.root / "knowledge_base"
        self.report_dir = self.root / "logs" / "ingestion"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rows = sample_rows          # keeps pairwise discovery light on a laptop
        self.state_path = self.state_dir / "state.json"
        self.graph_path = self.state_dir / "schema_graph.json"
        self.state = self._load_state()
        self.model = LinkModel(self.state_dir / "link_model.json")

    # ---------------- persistence ----------------
    def _load_state(self):
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"version": 0, "datasets": {}, "candidates": [], "history": []}

    def _save_state(self):
        self.state_path.write_text(json.dumps(self.state, indent=2, default=str))

    def _load_builder(self):
        builder = KnowledgeGraphBuilder()
        if self.graph_path.exists():
            data = json.loads(self.graph_path.read_text())
            builder.graph = nx.node_link_graph(data, edges="edges")
        return builder

    def _save_graph(self, builder):
        data = nx.node_link_data(builder.graph, edges="edges")
        self.graph_path.write_text(json.dumps(data, default=str))

    # ---------------- helpers ----------------
    def existing_datasets(self):
        """name -> parquet path for every processed dataset (deeper folders win over duplicates)."""
        found = {}
        for p in sorted(self.processed_dir.rglob("*.parquet"), key=lambda x: len(x.parts)):
            found[p.stem] = p
        return found

    def _sample(self, path):
        df = pd.read_parquet(path)
        if len(df) > self.sample_rows:
            df = df.sample(self.sample_rows, random_state=42)
        return df.reset_index(drop=True)

    @staticmethod
    def _full_column(path, column, cache):
        """Read ONE column of a processed dataset in full (cheap with Parquet)."""
        key = (str(path), column)
        if key not in cache:
            cache[key] = pd.read_parquet(path, columns=[column])[column]
        return cache[key]

    def _decided_pairs(self, status):
        return frozenset((_norm(c["column_a"]), _norm(c["column_b"]))
                         for c in self.state["candidates"] if c["status"] == status)

    def _score(self, col_a, series_a, col_b, series_b, sampled_overlap=0.0):
        """Semantic features -> interpretable prior -> (optionally) learned blend."""
        feats, meta = pair_features(col_a, series_a, col_b, series_b, sampled_overlap,
                                    self._decided_pairs("accepted"), self._decided_pairs("rejected"))
        prior, reasons = prior_score(feats, meta)
        feats["prior"] = prior
        final, learned = self.model.score(feats, prior)
        return {"features": feats, "kinds": meta, "prior": prior, "ml_score": learned,
                "score": final, "reasons": reasons,
                "status": "pending" if final >= SUGGEST_THRESHOLD else "hidden",
                "confidence": confidence_label(final)}

    def _learned_pairs(self):
        return {
            (_norm(c["column_a"]), _norm(c["column_b"]))
            for c in self.state["candidates"] if c["status"] == "accepted"
        }

    def _rejected_keys(self):
        return {
            (c["dataset_a"], c["column_a"], c["dataset_b"], c["column_b"])
            for c in self.state["candidates"] if c["status"] == "rejected"
        }

    @staticmethod
    def _ds_node(name):
        return f"dataset:{name}"

    @staticmethod
    def _col_node(ds, col):
        return f"column:{ds}.{col}"

    def _ensure_nodes(self, evolver, dataset, column, domain="unknown"):
        evolver.add_entity(self._ds_node(dataset), "Dataset", name=dataset, domain=domain)
        evolver.add_entity(self._col_node(dataset, column), "Column", dataset=dataset, name=column)
        evolver.add_relationship(self._ds_node(dataset), self._col_node(dataset, column), "HAS_COLUMN")

    # ---------------- main entry ----------------
    def add_dataset(self, file_path, name=None, domain="unknown", progress=None):
        """Onboard one dataset. `progress(stage, pct)` is optional (used by the UI)."""
        p = progress or (lambda stage, pct: None)
        timings, t0 = {}, time.time()
        file_path = Path(file_path)
        name = _slug(name or file_path.stem)

        if file_path.suffix.lower() not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format {file_path.suffix}. Use CSV, JSON, Parquet or Excel.")
        if name in self.state["datasets"] or name in self.existing_datasets():
            raise ValueError(f"A dataset named '{name}' already exists. Rename it and try again.")

        # 1. ingest
        t = time.time(); p("Ingest", 5)
        data = load_file(file_path)
        meta = extract_metadata(data, name)
        validation = validate_dataset(meta)
        if not validation["is_valid"]:
            raise ValueError("; ".join(validation["errors"]))
        out_path = save_processed_file(data, self.processed_dir / _slug(domain) / f"{name}.parquet")
        generate_ingestion_report(meta, validation, self.report_dir)
        timings["ingest"] = round(time.time() - t, 2)

        # 2. understand (profile)
        t = time.time(); p("Understand", 25)
        profile = [{
            "column": c,
            "dtype": meta["data_types"][c],
            "nulls": meta["missing_values"][c],
            "null_pct": round(100 * meta["missing_values"][c] / max(1, meta["row_count"]), 2),
            "distinct": int(data[c].nunique(dropna=True)),
        } for c in meta["columns"]]
        timings["understand"] = round(time.time() - t, 2)

        # 3. discover: new dataset vs each existing one only
        t = time.time()
        engine = DiscoveryEngine(sample_size=5000)
        new_sample = data.sample(min(len(data), self.sample_rows), random_state=42).reset_index(drop=True) \
            if len(data) > self.sample_rows else data.reset_index(drop=True)
        others = {k: v for k, v in self.existing_datasets().items() if k != name}
        rejected = self._rejected_keys()
        found, failed_pairs, cache = [], [], {}
        for i, (other_name, other_path) in enumerate(others.items()):
            p(f"Discover ({other_name})", 30 + 50 * (i + 1) / max(1, len(others)))
            try:
                other = self._sample(other_path)
                report = engine.analyze(new_sample, other, name, other_name)
                for r in report["relationship_discovery"]["relationships"]:
                    key = (name, r["column_a"], other_name, r["column_b"])
                    if key in rejected:
                        continue
                    scored = self._score(r["column_a"], data[r["column_a"]], r["column_b"],
                                         self._full_column(other_path, r["column_b"], cache),
                                         r["overlap_coefficient"])
                    found.append({
                        "id": uuid.uuid4().hex[:8],
                        "dataset_a": name, "column_a": r["column_a"],
                        "dataset_b": other_name, "column_b": r["column_b"],
                        "relationship_type": r["relationship_type"],
                        "overlap": scored["features"]["value_score"], "name_similarity": r["name_similarity"],
                        "engine_confidence": r["confidence"], "created": _now(),
                        "learned_boost": bool(scored["features"]["prev_accepted"]),
                        **scored,
                        "evidence": (f"value overlap {scored['features']['value_score']:.0%} (full column), "
                                     f"name similarity {scored['features']['name_score']:.0%}, "
                                     f"{scored['kinds']['kind_a']} ↔ {scored['kinds']['kind_b']}"),
                    })
                # second pass: full-column scan for key-like pairs the sampled engine missed
                seen = {(f_["column_a"], f_["column_b"]) for f_ in found if f_["dataset_b"] == other_name}
                for col_a, col_b, _share in full_scan_candidates(
                        data, other, lambda col: self._full_column(other_path, col, cache), seen):
                    if (name, col_a, other_name, col_b) in rejected:
                        continue
                    scored = self._score(col_a, data[col_a], col_b, self._full_column(other_path, col_b, cache))
                    found.append({
                        "id": uuid.uuid4().hex[:8],
                        "dataset_a": name, "column_a": col_a, "dataset_b": other_name, "column_b": col_b,
                        "relationship_type": "FULL_COLUMN_SCAN",
                        "overlap": scored["features"]["value_score"],
                        "name_similarity": scored["features"]["name_score"],
                        "engine_confidence": "—", "created": _now(),
                        "learned_boost": bool(scored["features"]["prev_accepted"]),
                        **scored,
                        "evidence": (f"found by full-column scan: {scored['features']['value_score']:.0%} of values match, "
                                     f"name similarity {scored['features']['name_score']:.0%}, "
                                     f"{scored['kinds']['kind_a']} ↔ {scored['kinds']['kind_b']}"),
                    })
            except Exception as exc:               # one bad pair must not stop the run
                failed_pairs.append({"dataset": other_name, "error": str(exc)})
        found.sort(key=lambda c: c["score"], reverse=True)
        timings["discover"] = round(time.time() - t, 2)

        # 4. graph: schema-level nodes for the new dataset
        t = time.time(); p("Graph", 88)
        builder = self._load_builder()
        evolver = GraphEvolver(builder)
        evolver.add_entity(self._ds_node(name), "Dataset", name=name, domain=domain,
                           rows=meta["row_count"], columns=meta["column_count"])
        for col in meta["columns"]:
            evolver.add_entity(self._col_node(name, col), "Column", dataset=name, name=col)
            evolver.add_relationship(self._ds_node(name), self._col_node(name, col), "HAS_COLUMN")
        self._save_graph(builder)
        timings["graph"] = round(time.time() - t, 2)

        # 5. version + state
        self.state["version"] += 1
        version = self.state["version"]
        self.state["datasets"][name] = {
            "path": str(out_path), "domain": domain, "rows": meta["row_count"],
            "columns": meta["column_count"], "version": version, "added": _now(),
            "profile": profile, "quality": validation["quality_status"],
        }
        self.state["candidates"].extend(found)
        diff = {
            "dataset": name, "version": version, "rows": meta["row_count"],
            "columns": meta["column_count"], "quality": validation["quality_status"],
            "warnings": len(validation["warnings"]),
            "datasets_compared": len(others),
            "candidates_found": sum(c["status"] == "pending" for c in found),
            "hidden_as_coincidence": sum(c["status"] == "hidden" for c in found),
            "candidates_total": len(found),
            "high_confidence": sum(c["confidence"] == "HIGH" for c in found),
            "nodes_added": 1 + meta["column_count"], "failed_pairs": failed_pairs,
            "timings": timings, "total_seconds": round(time.time() - t0, 2),
            "profile": profile,
        }
        self.state["history"].append({"version": version, "time": _now(), "event": "DATASET_ADDED",
                                      "dataset": name,
                                      "candidates": sum(c["status"] == "pending" for c in found),
                                      "hidden": sum(c["status"] == "hidden" for c in found),
                                      "evolution": evolver.get_evolution_summary()})
        self._save_state()
        p("Done", 100)
        return diff

    # ---------------- feedback loop ----------------
    def list_candidates(self, status="pending"):
        return sorted((c for c in self.state["candidates"] if c["status"] == status),
                      key=lambda c: c["score"], reverse=True)

    def decide(self, candidate_id, accept):
        cand = next((c for c in self.state["candidates"] if c["id"] == candidate_id), None)
        if cand is None:
            raise ValueError("Unknown candidate")
        cand["status"] = "accepted" if accept else "rejected"
        cand["decided"] = _now()
        builder = self._load_builder()
        evolver = GraphEvolver(builder)
        if accept:
            for ds, col in ((cand["dataset_a"], cand["column_a"]), (cand["dataset_b"], cand["column_b"])):
                domain = self.state["datasets"].get(ds, {}).get("domain", "existing")
                self._ensure_nodes(evolver, ds, col, domain)
            evolver.add_relationship(
                self._col_node(cand["dataset_a"], cand["column_a"]),
                self._col_node(cand["dataset_b"], cand["column_b"]),
                "JOINABLE_ON", overlap=cand["overlap"], confidence=cand["confidence"],
                relationship_type_detail=cand["relationship_type"],
                validation_status="ACCEPTED_BY_USER", evidence=cand["evidence"])
            self._save_graph(builder)
        self.state["history"].append({"version": self.state["version"], "time": _now(),
                                      "event": "LINK_ACCEPTED" if accept else "LINK_REJECTED",
                                      "candidate": candidate_id})
        self.retrain()
        self._save_state()

    # ---------------- learning ----------------
    def retrain(self):
        """Refit the link model on all decisions and re-score every open candidate."""
        self.model.fit(self.state["candidates"])
        accepted, rejected = self._decided_pairs("accepted"), self._decided_pairs("rejected")
        moved = 0
        for c in self.state["candidates"]:
            if c["status"] not in ("pending", "hidden") or not c.get("features"):
                continue
            f = dict(c["features"])
            pair = (_norm(c["column_a"]), _norm(c["column_b"]))
            f["prev_accepted"] = 1.0 if pair in accepted else 0.0
            f["prev_rejected"] = 1.0 if pair in rejected else 0.0
            prior, reasons = prior_score(f, c.get("kinds"))
            f["prior"] = prior
            final, learned = self.model.score(f, prior)
            new_status = "pending" if final >= SUGGEST_THRESHOLD else "hidden"
            if c.get("restored"):                       # the user asked to see it: keep it visible
                new_status = "pending"
            if new_status != c["status"]:
                moved += 1
                reasons = reasons + ["moved by what the model learned from your decisions"]
            c.update({"features": f, "prior": prior, "ml_score": learned, "score": final,
                      "reasons": reasons, "status": new_status, "confidence": confidence_label(final)})
        return moved

    def restore(self, candidate_id):
        """Show a hidden candidate for review anyway."""
        cand = next((c for c in self.state["candidates"] if c["id"] == candidate_id), None)
        if cand is None:
            raise ValueError("Unknown candidate")
        cand["status"], cand["restored"] = "pending", True
        self._save_state()

    def upgrade_candidates(self):
        """Score candidates created before the link scorer existed (they have no features)."""
        old = [c for c in self.state["candidates"] if c["status"] in ("pending", "hidden") and not c.get("features")]
        if not old:
            return 0
        existing, cache, done = self.existing_datasets(), {}, 0
        for c in old:
            try:
                path_a = self.state["datasets"].get(c["dataset_a"], {}).get("path") or existing.get(c["dataset_a"])
                path_b = self.state["datasets"].get(c["dataset_b"], {}).get("path") or existing.get(c["dataset_b"])
                scored = self._score(c["column_a"], self._full_column(path_a, c["column_a"], cache),
                                     c["column_b"], self._full_column(path_b, c["column_b"], cache),
                                     c.get("overlap", 0.0))
                c.setdefault("engine_confidence", c.get("confidence"))
                c.update({**scored, "overlap": scored["features"]["value_score"]})
                done += 1
            except Exception:                          # missing file etc.: leave it as it was
                continue
        self._save_state()
        return done

    def model_info(self):
        labelled = sum(c["status"] in ("accepted", "rejected") and bool(c.get("features"))
                       for c in self.state["candidates"])
        return {"active": self.model.active, "params": self.model.params, "labels": labelled,
                "needed": max(0, LinkModel.MIN_LABELS - labelled), "weight": self.model.weight(),
                "top_weights": self.model.top_weights()}

    # ---------------- rollback ----------------
    def rollback_dataset(self, name):
        """Undo one uploaded dataset: its files, graph nodes, and candidates."""
        info = self.state["datasets"].get(name)
        if not info:
            raise ValueError(f"'{name}' was not added through the upload flow")
        builder = self._load_builder()
        doomed = [n for n, d in builder.graph.nodes(data=True)
                  if n == self._ds_node(name) or (d.get("entity_type") == "Column" and d.get("dataset") == name)]
        builder.graph.remove_nodes_from(doomed)
        self._save_graph(builder)
        Path(info["path"]).unlink(missing_ok=True)
        self.state["candidates"] = [c for c in self.state["candidates"]
                                    if name not in (c["dataset_a"], c["dataset_b"])]
        del self.state["datasets"][name]
        self.state["history"].append({"version": self.state["version"], "time": _now(),
                                      "event": "DATASET_ROLLED_BACK", "dataset": name})
        self._save_state()

    # ---------------- read-only views ----------------
    def stats(self):
        g = self._load_builder().graph
        cands = self.state["candidates"]
        return {
            "version": self.state["version"],
            "uploaded_datasets": len(self.state["datasets"]),
            "pending": sum(c["status"] == "pending" for c in cands),
            "hidden": sum(c["status"] == "hidden" for c in cands),
            "accepted": sum(c["status"] == "accepted" for c in cands),
            "rejected": sum(c["status"] == "rejected" for c in cands),
            "graph_nodes": g.number_of_nodes(), "graph_edges": g.number_of_edges(),
        }

    def history(self):
        return list(reversed(self.state["history"]))
