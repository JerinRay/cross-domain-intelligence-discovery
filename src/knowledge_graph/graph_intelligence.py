"""
Graph intelligence for the Olist knowledge graph.

The graph is rebuilt here in compressed sparse form (the same nodes and edges as
OlistGraphLoader: customer -PLACED-> order -CONTAINS-> order_item -REFERENCES-> product,
order_item -SOLD_BY-> seller, order -HAS_PAYMENT-> payment, order -HAS_REVIEW-> review),
which is fast enough for 550k nodes, and answers three questions:

1. Who matters most?   PageRank influence + business numbers for sellers, products and customers.
2. How are two records connected?   Shortest path between any two entities, told as a sentence.
3. Which sellers are risky?   Late deliveries, low reviews and anomaly share, with shrinkage so a
   seller with 3 orders is not ranked above one with 300, and a plain-language reason.

    python -m src.knowledge_graph.graph_intelligence          # build and save to logs/graph_intelligence/
"""
import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

TYPES = ["Customer", "Order", "OrderItem", "Product", "Seller", "Payment", "Review"]
PREFIX = {"Customer": "customer", "Order": "order", "OrderItem": "order_item", "Product": "product",
          "Seller": "seller", "Payment": "payment", "Review": "review"}
EDGE_TYPES = ["PLACED", "CONTAINS", "REFERENCES", "SOLD_BY", "HAS_PAYMENT", "HAS_REVIEW"]
EDGE_WORDS = {  # (edge, forward?) -> verb used in the path sentence
    ("PLACED", True): "placed", ("PLACED", False): "was placed by",
    ("CONTAINS", True): "contains", ("CONTAINS", False): "is part of",
    ("REFERENCES", True): "is for", ("REFERENCES", False): "was bought in",
    ("SOLD_BY", True): "was sold by", ("SOLD_BY", False): "sold",
    ("HAS_PAYMENT", True): "was paid with", ("HAS_PAYMENT", False): "paid for",
    ("HAS_REVIEW", True): "was reviewed in", ("HAS_REVIEW", False): "reviews",
}
SHRINK = 20          # pseudo-orders used to pull small sellers toward the average
MIN_ORDERS = 10      # sellers with fewer delivered orders are not risk-ranked


def _olist(folder, name):
    path = Path(folder) / f"olist_{name}_dataset.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the pipeline first: python -m src.pipeline.run")
    return pd.read_parquet(path)


class GraphIntelligence:
    def __init__(self):
        self.nodes = None        # np.array of node ids, e.g. "seller:3442f8959a84dea7ee197c632cb2df15"
        self.node_type = None    # np.int8 index into TYPES
        self.adj = None          # CSR, undirected; data = EDGE_TYPES index + 1, sign = direction (+ forward)
        self.index = {}
        self.summary = {}
        self.unique_customers = {}   # customer_unique_id -> [customer node ids]

    # ================================================================ build
    @classmethod
    def from_olist(cls, folder, anomaly_csv=None):
        self = cls()
        orders = _olist(folder, "orders")
        customers = _olist(folder, "customers")
        items = _olist(folder, "order_items")
        products = _olist(folder, "products")
        sellers = _olist(folder, "sellers")
        payments = _olist(folder, "order_payments")
        reviews = _olist(folder, "order_reviews")

        node_parts, type_parts = [], []

        def add(ids, kind):
            ids = pd.Series(ids, dtype="object").astype(str)
            node_parts.append(PREFIX[kind] + ":" + ids)
            type_parts.append(np.full(len(ids), TYPES.index(kind), dtype=np.int8))

        item_ids = items["order_id"].astype(str) + ":" + items["order_item_id"].astype(str)
        pay_ids = payments["order_id"].astype(str) + ":" + payments["payment_sequential"].astype(str)
        rev_ids = reviews["review_id"].astype(str) + ":" + reviews["order_id"].astype(str)
        add(customers["customer_id"].unique(), "Customer")
        add(orders["order_id"].unique(), "Order")
        add(item_ids.unique(), "OrderItem")
        add(products["product_id"].unique(), "Product")
        add(sellers["seller_id"].unique(), "Seller")
        add(pay_ids.unique(), "Payment")
        add(rev_ids.unique(), "Review")
        all_nodes = pd.concat(node_parts, ignore_index=True)
        all_types = np.concatenate(type_parts)
        keep = ~all_nodes.duplicated().values
        self.nodes = all_nodes[keep].to_numpy()
        self.node_type = all_types[keep]
        idx = pd.Index(self.nodes)

        src, dst, etype = [], [], []

        def link(a, b, kind):
            ia, ib = idx.get_indexer(a), idx.get_indexer(b)
            ok = (ia >= 0) & (ib >= 0)
            src.append(ia[ok]); dst.append(ib[ok])
            etype.append(np.full(int(ok.sum()), EDGE_TYPES.index(kind), dtype=np.int8))

        o = "order:" + orders["order_id"].astype(str)
        link("customer:" + orders["customer_id"].astype(str), o, "PLACED")
        it = "order_item:" + item_ids
        link("order:" + items["order_id"].astype(str), it, "CONTAINS")
        link(it, "product:" + items["product_id"].astype(str), "REFERENCES")
        link(it, "seller:" + items["seller_id"].astype(str), "SOLD_BY")
        link("order:" + payments["order_id"].astype(str), "payment:" + pay_ids, "HAS_PAYMENT")
        link("order:" + reviews["order_id"].astype(str), "review:" + rev_ids, "HAS_REVIEW")
        self._set_adjacency(np.concatenate(src), np.concatenate(dst), np.concatenate(etype))

        cmap = customers[["customer_id", "customer_unique_id"]].astype(str)
        self.unique_customers = {u: ["customer:" + c for c in g]
                                 for u, g in cmap.groupby("customer_unique_id")["customer_id"]}

        pr = self.pagerank()
        flagged = set()
        if anomaly_csv is not None and Path(anomaly_csv).exists():
            try:
                flagged = set(pd.read_csv(anomaly_csv, usecols=["order_id"])["order_id"].astype(str))
            except Exception:
                flagged = set()
        self.summary = self._analyse(orders, customers, items, products, sellers, payments, reviews, pr, flagged)
        return self

    def _set_adjacency(self, src, dst, etype):
        n = len(self.nodes)
        pairs = pd.DataFrame({"s": src, "d": dst, "t": etype}).drop_duplicates(["s", "d"])
        s, d, t = pairs["s"].to_numpy(), pairs["d"].to_numpy(), pairs["t"].to_numpy().astype(np.int8)
        rows = np.concatenate([s, d])
        cols = np.concatenate([d, s])
        data = np.concatenate([t + 1, -(t + 1)]).astype(np.int8)   # +: forward (s -> d), -: backward
        self.adj = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
        self.adj.sort_indices()
        self.index = {}

    # ================================================================ PageRank
    def pagerank(self, alpha=0.85, iterations=60, tol=1e-10):
        """PageRank on the undirected graph (scores sum to 1)."""
        n = self.adj.shape[0]
        a = self.adj.copy()
        a.data = np.ones_like(a.data, dtype=np.float64)
        degree = np.asarray(a.sum(axis=1)).ravel()
        inv = np.divide(1.0, degree, out=np.zeros(n), where=degree > 0)
        transition = a.T.tocsr().multiply(inv).tocsr()           # column-stochastic, as a CSR product
        r = np.full(n, 1.0 / n)
        dangling = degree == 0
        for _ in range(iterations):
            new = alpha * (transition @ r) + (alpha * r[dangling].sum() + 1 - alpha) / n
            if np.abs(new - r).sum() < tol:
                r = new
                break
            r = new
        return r

    # ================================================================ analysis
    def _analyse(self, orders, customers, items, products, sellers, payments, reviews, pr, flagged):
        prs = pd.Series(pr, index=self.nodes)
        o = orders[["order_id", "customer_id", "order_status", "order_purchase_timestamp",
                    "order_delivered_customer_date", "order_estimated_delivery_date"]].copy()
        o["order_id"] = o["order_id"].astype(str)
        delivered = pd.to_datetime(o["order_delivered_customer_date"], errors="coerce")
        estimated = pd.to_datetime(o["order_estimated_delivery_date"], errors="coerce")
        o["has_delivery"] = delivered.notna() & estimated.notna()
        o["late"] = o["has_delivery"] & (delivered > estimated)
        o["days"] = (delivered - pd.to_datetime(o["order_purchase_timestamp"], errors="coerce")).dt.total_seconds() / 86400
        rv = reviews.assign(order_id=reviews["order_id"].astype(str)).groupby("order_id")["review_score"].mean()
        o["review"] = o["order_id"].map(rv)
        o["flagged"] = o["order_id"].isin(flagged)

        it = items.assign(order_id=items["order_id"].astype(str), seller_id=items["seller_id"].astype(str),
                          product_id=items["product_id"].astype(str))
        it["revenue"] = it["price"].astype(float) + it.get("freight_value", 0).astype(float)
        cust = customers.assign(customer_id=customers["customer_id"].astype(str))
        cust_u = cust.set_index("customer_id")["customer_unique_id"].astype(str)
        o["unique_customer"] = o["customer_id"].astype(str).map(cust_u)

        # ---------------- sellers
        so = it.groupby(["seller_id", "order_id"], as_index=False)["revenue"].sum().merge(
            o[["order_id", "late", "has_delivery", "review", "flagged", "days", "unique_customer"]], on="order_id", how="left")
        g = so.groupby("seller_id")
        sel = pd.DataFrame({
            "orders": g["order_id"].nunique(),
            "revenue": g["revenue"].sum(),
            "customers": g["unique_customer"].nunique(),
            "delivered": g["has_delivery"].sum(),
            "late": g["late"].sum(),
            "review": g["review"].mean(),
            "reviews": g["review"].count(),
            "flagged": g["flagged"].sum(),
            "days": g["days"].median(),
        })
        sel["items"] = it.groupby("seller_id").size()
        sel["products"] = it.groupby("seller_id")["product_id"].nunique()
        sel["influence"] = prs.reindex("seller:" + sel.index).to_numpy()
        state = sellers.assign(seller_id=sellers["seller_id"].astype(str)).set_index("seller_id").get("seller_state")
        sel["state"] = state.reindex(sel.index) if state is not None else ""
        risk = self._seller_risk(sel)
        sel = sel.join(risk)

        # ---------------- products
        pg = it.merge(o[["order_id", "review"]], on="order_id", how="left").groupby("product_id")
        prod = pd.DataFrame({"sold": pg.size(), "revenue": pg["revenue"].sum(), "sellers": pg["seller_id"].nunique(),
                             "review": pg["review"].mean()})
        cat = products.assign(product_id=products["product_id"].astype(str)).set_index("product_id").get(
            "product_category_name")
        prod["category"] = cat.reindex(prod.index).fillna("unknown") if cat is not None else "unknown"
        prod["influence"] = prs.reindex("product:" + prod.index).to_numpy()

        # ---------------- customers (one real person = customer_unique_id)
        pay = payments.assign(order_id=payments["order_id"].astype(str)).groupby("order_id")["payment_value"].sum()
        o["spend"] = o["order_id"].map(pay).fillna(0)
        o["cust_pr"] = prs.reindex("customer:" + o["customer_id"].astype(str)).to_numpy()
        seller_count = it.merge(o[["order_id", "unique_customer"]], on="order_id").groupby("unique_customer")["seller_id"].nunique()
        cg = o.groupby("unique_customer")
        cus = pd.DataFrame({"orders": cg["order_id"].nunique(), "spend": cg["spend"].sum(),
                            "influence": cg["cust_pr"].sum(), "review": cg["review"].mean()})
        cus["sellers"] = seller_count.reindex(cus.index).fillna(0).astype(int)

        def top(frame, sort, n=25, cols=()):
            frame = frame.sort_values(sort, ascending=False).head(n)
            out = []
            for key, r in frame.iterrows():
                row = {"id": key}
                for c in cols:
                    v = r[c]
                    row[c] = None if pd.isna(v) else (round(float(v), 4) if isinstance(v, (float, np.floating)) else
                                                      (int(v) if isinstance(v, (int, np.integer)) else str(v)))
                out.append(row)
            return out

        def scale(frame):
            m = frame["influence"].max()
            frame["influence_score"] = (frame["influence"] / m * 100).round(1) if m and m > 0 else 0.0
            return frame

        sel, prod, cus = scale(sel), scale(prod), scale(cus)
        risky = sel[sel["risk_level"].isin(["High", "Medium"])].sort_values("risk_score", ascending=False)
        counts = pd.Series(self.node_type).value_counts()
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "nodes": int(len(self.nodes)), "edges": int(self.adj.nnz // 2),
            "nodes_by_type": {TYPES[int(k)]: int(v) for k, v in counts.items()},
            "baseline": {"late_rate": float(o.loc[o["has_delivery"], "late"].mean()),
                         "review": float(o["review"].mean()),
                         "flagged_rate": float(o["flagged"].mean()) if flagged else None,
                         "repeat_customers": int((cus["orders"] > 1).sum()),
                         "customers": int(len(cus))},
            "top_sellers": top(sel, "influence", cols=("influence_score", "orders", "revenue", "customers", "products",
                                                         "review", "state", "risk_level")),
            "top_sellers_by_revenue": top(sel, "revenue", n=10, cols=("revenue", "orders", "influence_score")),
            "top_products": top(prod, "influence", cols=("influence_score", "sold", "revenue", "sellers", "category",
                                                           "review")),
            "top_customers": top(cus, "spend", cols=("spend", "orders", "sellers", "influence_score", "review")),
            "risky_sellers": [
                {"id": k, "risk_level": r["risk_level"], "risk_score": round(float(r["risk_score"]), 2),
                 "orders": int(r["orders"]), "late_rate": round(float(r["late"] / max(r["delivered"], 1)), 4),
                 "review": None if pd.isna(r["review"]) else round(float(r["review"]), 2),
                 "flagged": int(r["flagged"]), "reason": r["risk_reason"], "state": str(r.get("state", ""))}
                for k, r in risky.head(60).iterrows()],
            "risk_counts": {k: int(v) for k, v in sel["risk_level"].value_counts().items()},
            "concentration": {
                "top_1pct_sellers_revenue_share": float(sel["revenue"].nlargest(max(1, len(sel) // 100)).sum()
                                                        / max(sel["revenue"].sum(), 1)),
                "top_10pct_products_sales_share": float(prod["sold"].nlargest(max(1, len(prod) // 10)).sum()
                                                        / max(prod["sold"].sum(), 1)),
            },
        }

    @staticmethod
    def _seller_risk(sel):
        """Shrunk late rate, review and anomaly share -> risk score + reason."""
        delivered = sel["delivered"].clip(lower=0)
        p_late = sel["late"].sum() / max(delivered.sum(), 1)
        late_s = (sel["late"] + SHRINK * p_late) / (delivered + SHRINK)
        mean_rev = (sel["review"] * sel["reviews"]).sum() / max(sel["reviews"].sum(), 1)
        rev_s = (sel["review"].fillna(mean_rev) * sel["reviews"] + SHRINK * mean_rev) / (sel["reviews"] + SHRINK)
        p_flag = sel["flagged"].sum() / max(sel["orders"].sum(), 1)
        flag_s = (sel["flagged"] + SHRINK * p_flag) / (sel["orders"] + SHRINK)

        eligible = delivered >= MIN_ORDERS

        def z(x):
            ref = x[eligible]
            sd = ref.std() or 1.0
            return (x - ref.mean()) / sd

        score = 0.5 * z(late_s) + 0.3 * z(-rev_s) + (0.2 * z(flag_s) if p_flag > 0 else 0)
        # relative rule (z-scores) for big marketplaces + absolute rule, which also works with only a few sellers
        high = ((score >= 2.0) & (late_s >= 1.5 * p_late)) | (late_s >= max(2.5 * p_late, 0.20))
        medium = (score >= 1.0) | (late_s >= max(1.8 * p_late, 0.12)) | (rev_s <= mean_rev - 0.6)
        level = np.where(~eligible, "Not enough orders", np.where(high, "High", np.where(medium, "Medium", "Low")))
        reasons = []
        for i, key in enumerate(sel.index):
            r = sel.loc[key]
            parts = []
            lr = r["late"] / max(r["delivered"], 1)
            if r["delivered"] and lr >= 1.5 * p_late:
                parts.append(f"late on {lr:.0%} of {int(r['delivered'])} delivered orders (all sellers: {p_late:.0%})")
            if pd.notna(r["review"]) and r["reviews"] and r["review"] <= mean_rev - 0.4:
                parts.append(f"average review {r['review']:.1f}★ (all sellers: {mean_rev:.1f}★)")
            if p_flag > 0 and r["orders"] and r["flagged"] / r["orders"] >= 2 * p_flag and r["flagged"] >= 2:
                parts.append(f"{r['flagged'] / r['orders']:.0%} of its orders were flagged as anomalies "
                             f"(all sellers: {p_flag:.0%})")
            reasons.append(("; ".join(parts) or "close to the typical seller").capitalize())
        return pd.DataFrame({"risk_score": score.round(3), "risk_level": level, "risk_reason": reasons}, index=sel.index)

    # ================================================================ lookup + paths
    def _ensure_index(self):
        if not self.index:
            self.index = {n: i for i, n in enumerate(self.nodes)}

    def resolve(self, text):
        """'seller:abc…', a bare 32-hex id, or a customer_unique_id -> list of node ids (best first)."""
        self._ensure_index()
        text = (text or "").strip().strip("`'\"").lower()
        if not text:
            return []
        if text in self.index:
            return [text]
        found = [f"{p}:{text}" for p in ("customer", "order", "seller", "product") if f"{p}:{text}" in self.index]
        if text in self.unique_customers:
            found += [c for c in self.unique_customers[text] if c in self.index]
        if not found and len(text) >= 6:                       # unique prefix of an id
            for p in ("seller", "product", "order", "customer"):
                hits = [n for n in self._prefix_scan(f"{p}:{text}")]
                found += hits
        return [str(x) for x in dict.fromkeys(found)][:5]

    def _prefix_scan(self, prefix, limit=3):
        lo = np.searchsorted(self._sorted_nodes(), prefix)
        out = []
        sn = self._sorted_nodes()
        while lo < len(sn) and sn[lo].startswith(prefix) and len(out) < limit:
            out.append(sn[lo])
            lo += 1
        return out

    def _sorted_nodes(self):
        if not hasattr(self, "_sorted"):
            self._sorted = np.sort(self.nodes.astype(str))
        return self._sorted

    def node_kind(self, node):
        self._ensure_index()
        return TYPES[int(self.node_type[self.index[node]])]

    def shortest_path(self, a, b, max_nodes=2_000_000, avoid_hubs=False):
        """Breadth-first search; returns [(node, edge_type, forward), ...] from a to b (first edge is None)."""
        self._ensure_index()
        if a not in self.index or b not in self.index:
            return None
        s, t = self.index[a], self.index[b]
        if s == t:
            return [(a, None, None)]
        indptr, indices, data = self.adj.indptr, self.adj.indices, self.adj.data
        parent = {s: (-1, 0)}
        queue = deque([s])
        seen = 0
        while queue:
            u = queue.popleft()
            seen += 1
            if seen > max_nodes:
                break
            for k in range(indptr[u], indptr[u + 1]):
                v = indices[k]
                if v in parent:
                    continue
                parent[v] = (u, int(data[k]))
                if v == t:
                    path = []
                    x = t
                    while x != -1:
                        p, code = parent[x]
                        path.append((self.nodes[x], code))
                        x = p
                    path.reverse()
                    out = [(path[0][0], None, None)]
                    for node, code in path[1:]:
                        out.append((node, EDGE_TYPES[abs(code) - 1], code > 0))
                    return out
                queue.append(v)
        return None

    def describe_path(self, path):
        if not path:
            return "These two records are not connected in the knowledge graph."
        if len(path) == 1:
            return "That is the same record."
        steps = []
        for (prev, _, _), (node, edge, forward) in zip(path, path[1:]):
            verb = EDGE_WORDS.get((edge, forward), edge.lower())
            steps.append(f"{_short(prev)} {verb} {_short(node)}")
        hops = len(path) - 1
        return f"Connected in {hops} step{'s' if hops != 1 else ''}: " + "; ".join(steps) + "."

    def neighbours(self, node, limit=12):
        self._ensure_index()
        i = self.index.get(node)
        if i is None:
            return []
        lo, hi = self.adj.indptr[i], self.adj.indptr[i + 1]
        out = []
        for k in range(lo, min(hi, lo + limit)):
            code = int(self.adj.data[k])
            out.append((self.nodes[self.adj.indices[k]], EDGE_TYPES[abs(code) - 1], code > 0))
        return out, int(hi - lo)

    # ================================================================ save / load
    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(folder / "graph_adjacency.npz", self.adj, compressed=True)
        pd.DataFrame({"node": self.nodes.astype(str), "type": self.node_type}).to_parquet(folder / "graph_nodes.parquet",
                                                                                         index=False)
        pd.DataFrame([(u, c) for u, cs in self.unique_customers.items() for c in cs],
                     columns=["customer_unique_id", "customer_node"]).to_parquet(folder / "graph_customers.parquet",
                                                                                 index=False)
        (folder / "graph_intelligence.json").write_text(json.dumps(self.summary, indent=2, default=str))
        return folder

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        self = cls()
        nodes = pd.read_parquet(folder / "graph_nodes.parquet")
        self.nodes = nodes["node"].to_numpy(dtype=object)
        self.node_type = nodes["type"].to_numpy(dtype=np.int8)
        self.adj = sparse.load_npz(folder / "graph_adjacency.npz").tocsr()
        cm = pd.read_parquet(folder / "graph_customers.parquet")
        self.unique_customers = cm.groupby("customer_unique_id")["customer_node"].apply(list).to_dict()
        self.summary = json.loads((folder / "graph_intelligence.json").read_text())
        return self


def _short(node):
    kind, _, rest = str(node).partition(":")
    if kind == "order_item" and ":" in rest:
        oid, _, seq = rest.rpartition(":")
        return f"item {seq} of order {oid[:8]}…"
    names = {"customer": "customer", "order": "order", "order_item": "order item", "product": "product",
             "seller": "seller", "payment": "payment", "review": "review"}
    return f"{names.get(kind, kind)} {rest[:8]}…"


def build_and_save(processed_dir, out_dir, anomaly_csv=None):
    gi = GraphIntelligence.from_olist(processed_dir, anomaly_csv)
    gi.save(out_dir)
    return gi


def main(root=None):
    import time

    root = Path(root or Path(__file__).resolve().parents[2])
    start = time.time()
    gi = build_and_save(root / "datasets" / "processed" / "olist", root / "logs" / "graph_intelligence",
                        root / "logs" / "pipeline" / "olist_anomaly_investigation.csv")
    s = gi.summary
    print(f"Graph intelligence: {s['nodes']:,} nodes, {s['edges']:,} edges in {time.time() - start:.1f}s "
          f"-> logs/graph_intelligence/")
    print("\nMost influential sellers (PageRank):")
    for r in s["top_sellers"][:5]:
        print(f"  {r['id'][:12]}…  influence {r['influence_score']:>5}  orders {r['orders']:>5}  "
              f"revenue {r['revenue']:>12,.0f}  risk {r['risk_level']}")
    print("\nRisk levels:", s["risk_counts"])
    for r in s["risky_sellers"][:3]:
        print(f"  {r['id'][:12]}… {r['risk_level']}: {r['reason']}")
    c = s["concentration"]
    print(f"\nTop 1% of sellers earn {c['top_1pct_sellers_revenue_share']:.0%} of revenue; "
          f"top 10% of products make {c['top_10pct_products_sales_share']:.0%} of sales.")
    return s


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build graph intelligence (influence, paths, seller risk).")
    parser.add_argument("--root", default=None)
    main(parser.parse_args().root)
