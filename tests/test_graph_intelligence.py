"""Tests for graph intelligence: graph build, PageRank, seller risk, paths, save/load."""
import numpy as np
import pandas as pd
import pytest

from src.knowledge_graph.graph_intelligence import GraphIntelligence, build_and_save

H = lambda prefix, i: f"{prefix}{i:0{32 - len(prefix)}d}"      # 32-char ids


@pytest.fixture()
def olist(tmp_path):
    """3 sellers: big (s0), normal (s1), bad (s2, always late, 1-star reviews); 120 orders."""
    rng = np.random.default_rng(1)
    n = 120
    seller_of = np.r_[[0] * 60, [1] * 30, [2] * 30]
    order_ids = [H("a", i) for i in range(n)]
    cust_ids = [H("c", i) for i in range(n)]
    unique = [H("u", i % 100) for i in range(n)]                 # 20 repeat buyers
    purchase = pd.Timestamp("2018-01-01") + pd.to_timedelta(np.arange(n), "D")
    est = purchase + pd.Timedelta(days=20)
    late = seller_of == 2
    delivered = np.where(late, est + pd.Timedelta(days=10), purchase + pd.Timedelta(days=8))
    f = lambda x: pd.Series(x).dt.strftime("%Y-%m-%d %H:%M:%S")
    folder = tmp_path / "olist"
    folder.mkdir()
    pd.DataFrame({"order_id": order_ids, "customer_id": cust_ids, "order_status": "delivered",
                  "order_purchase_timestamp": f(purchase), "order_approved_at": f(purchase),
                  "order_delivered_customer_date": f(pd.Series(delivered)),
                  "order_estimated_delivery_date": f(est)}).to_parquet(folder / "olist_orders_dataset.parquet")
    pd.DataFrame({"customer_id": cust_ids, "customer_unique_id": unique,
                  "customer_state": "SP"}).to_parquet(folder / "olist_customers_dataset.parquet")
    products = [H("p", i) for i in range(10)]
    pd.DataFrame({"product_id": products, "product_category_name": "toys"}).to_parquet(
        folder / "olist_products_dataset.parquet")
    sellers = [H("s", i) for i in range(3)]
    pd.DataFrame({"seller_id": sellers, "seller_state": ["SP", "RJ", "MG"]}).to_parquet(
        folder / "olist_sellers_dataset.parquet")
    pd.DataFrame({"order_id": order_ids, "order_item_id": 1, "product_id": [products[i % 10] for i in range(n)],
                  "seller_id": [sellers[k] for k in seller_of], "price": 100.0,
                  "freight_value": 10.0}).to_parquet(folder / "olist_order_items_dataset.parquet")
    pd.DataFrame({"order_id": order_ids, "payment_sequential": 1, "payment_type": "credit_card",
                  "payment_value": 110.0}).to_parquet(folder / "olist_order_payments_dataset.parquet")
    pd.DataFrame({"review_id": [H("r", i) for i in range(n)], "order_id": order_ids,
                  "review_score": np.where(late, 1, 5)}).to_parquet(folder / "olist_order_reviews_dataset.parquet")
    flagged = tmp_path / "anomalies.csv"
    pd.DataFrame({"order_id": [order_ids[i] for i in range(90, 100)]}).to_csv(flagged, index=False)
    return folder, flagged


@pytest.fixture()
def gi(olist):
    return GraphIntelligence.from_olist(*olist)


def test_graph_shape(gi):
    s = gi.summary
    # 120 customers + 120 orders + 120 items + 10 products + 3 sellers + 120 payments + 120 reviews
    assert s["nodes"] == 613
    # PLACED + CONTAINS + REFERENCES + SOLD_BY + HAS_PAYMENT + HAS_REVIEW, 120 each
    assert s["edges"] == 720
    assert s["nodes_by_type"]["Seller"] == 3


def test_pagerank_sums_to_one_and_ranks_big_seller_first(gi):
    assert abs(gi.pagerank().sum() - 1) < 1e-6
    top = gi.summary["top_sellers"]
    assert top[0]["id"] == H("s", 0) and top[0]["influence_score"] == 100.0
    assert top[0]["orders"] == 60


def test_bad_seller_is_high_risk_with_reason(gi):
    risky = {r["id"]: r for r in gi.summary["risky_sellers"]}
    bad = risky[H("s", 2)]
    assert bad["risk_level"] == "High"
    assert "Late on 100% of 30 delivered orders" in bad["reason"]
    assert "average review 1.0★" in bad["reason"]
    assert H("s", 0) not in risky


def test_repeat_customers_and_concentration(gi):
    assert gi.summary["baseline"]["repeat_customers"] == 20
    assert 0 < gi.summary["concentration"]["top_10pct_products_sales_share"] <= 1


def test_resolve(gi):
    assert gi.resolve(H("s", 1)) == [f"seller:{H('s', 1)}"]
    assert gi.resolve(H("u", 5)) == [f"customer:{H('c', 5)}", f"customer:{H('c', 105)}"]
    assert gi.resolve("zzzz") == []


def test_shortest_path_customer_to_seller(gi):
    path = gi.shortest_path(f"customer:{H('c', 0)}", f"seller:{H('s', 0)}")
    assert [n.split(":")[0] for n, _, _ in path] == ["customer", "order", "order_item", "seller"]
    assert [e for _, e, _ in path[1:]] == ["PLACED", "CONTAINS", "SOLD_BY"]
    text = gi.describe_path(path)
    assert text.startswith("Connected in 3 steps") and "was sold by seller" in text


def test_no_path_and_same_node(gi):
    assert gi.describe_path(None).startswith("These two records are not connected")
    node = f"seller:{H('s', 0)}"
    assert gi.describe_path(gi.shortest_path(node, node)) == "That is the same record."


def test_save_and_load_roundtrip(olist, tmp_path):
    built = build_and_save(*[olist[0]], tmp_path / "gi", olist[1])
    loaded = GraphIntelligence.load(tmp_path / "gi")
    assert loaded.summary["top_sellers"][0]["id"] == built.summary["top_sellers"][0]["id"]
    a, b = f"customer:{H('c', 3)}", f"product:{H('p', 7)}"
    assert len(loaded.shortest_path(a, b)) == len(built.shortest_path(a, b))
