"""Tests for the semantic link scorer, the feedback-trained link model and the
incremental updater's use of them (pending vs hidden, learning, old-candidate upgrade)."""
import json
import uuid

import numpy as np
import pandas as pd
import pytest

from src.discovery.link_scorer import (
    SUGGEST_THRESHOLD,
    LinkModel,
    full_scan_candidates,
    name_similarity,
    pair_features,
    prior_score,
    profile_column,
)

RNG = np.random.default_rng(0)


def _hex(n):
    return [uuid.UUID(int=int(RNG.integers(0, 2**63))).hex for _ in range(n)]


def _score(name_a, a, name_b, b):
    feats, meta = pair_features(name_a, pd.Series(a), name_b, pd.Series(b))
    return prior_score(feats, meta)


# ---------------------------------------------------------------- profiling
@pytest.mark.parametrize("values,name,kind", [
    (_hex(200), "order_id", "hash_id"),
    (list(range(1, 301)), "Customer_ID", "row_number"),
    ([0, 1, 2, 3] * 50, "Dependents", "small_set"),
    (["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "ES", "PE", "CE", "PA"] * 10, "state", "short_code"),
    (list(RNG.normal(100, 20, 300).round(2)), "price", "measure"),
    (["the product arrived late and was damaged in the box"] * 5 + ["great quality"] * 2, "comment", "free_text"),
])
def test_profile_kinds(values, name, kind):
    assert profile_column(pd.Series(values), name)["kind"] == kind


def test_timestamp_strings_with_time_are_dates():
    days = pd.date_range("2017-01-01", periods=400, freq="D").strftime("%Y-%m-%d 00:00:00")
    assert profile_column(pd.Series(days), "review_creation_date")["kind"] == "datetime"


def test_midnight_dates_with_different_names_are_hidden():
    # real Olist: review_creation_date vs order_estimated_delivery_date share many midnight timestamps
    days = pd.date_range("2017-01-01", periods=600, freq="D").strftime("%Y-%m-%d 00:00:00")
    score, reasons = _score("review_creation_date", days[:500], "order_estimated_delivery_date", days[50:])
    assert score < SUGGEST_THRESHOLD
    assert any("dates" in r for r in reasons)


def test_name_similarity_core_attribute_and_measures():
    assert name_similarity("customer_city", "geolocation_city")[0] >= 0.85
    assert name_similarity("cust_id", "customer_id")[0] == 1.0          # abbreviation expanded
    assert name_similarity("Dependents", "payment_installments")[0] < 0.5
    # two different measurements that both end in "score" are not the same attribute
    assert name_similarity("review_score", "credit_score")[1] < 0.85


# ---------------------------------------------------------------- scoring true vs coincidental links
def test_true_hash_key_join_scores_high():
    ids = _hex(400)
    score, reasons = _score("customer_id", ids[:300], "customer_id", ids)
    assert score >= 0.8
    assert any("foreign key" in r for r in reasons)


def test_row_numbers_are_hidden():
    score, reasons = _score("Customer_ID", range(1, 615), "order_item_id", range(1, 22))
    assert score < SUGGEST_THRESHOLD
    assert any("row numbers" in r for r in reasons)


def test_small_codes_with_different_names_are_hidden():
    score, _ = _score("Dependents", [0, 1, 2, 3] * 100, "payment_installments", list(range(0, 25)) * 20)
    assert score < SUGGEST_THRESHOLD


def test_measures_are_not_join_keys():
    score, reasons = _score("Loan_Amount", RNG.integers(9, 700, 600), "price", RNG.integers(1, 700, 5000))
    assert score < SUGGEST_THRESHOLD
    assert any("measurements" in r for r in reasons)


def test_small_set_with_same_name_is_kept():
    statuses = ["delivered", "shipped", "canceled", "invoiced"]
    score, _ = _score("order_status", statuses, "order_status", statuses * 500)
    assert score >= SUGGEST_THRESHOLD


def test_same_name_but_different_values_is_hidden():
    us = ["CA", "NY", "TX", "PA", "MA", "AL", "SC", "WA", "OR", "NV", "AZ", "CO", "FL", "GA"]
    br = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "ES", "PE", "CE", "PA", "MA", "AL"]
    score, reasons = _score("state", us * 10, "customer_state", br * 50)
    assert score < SUGGEST_THRESHOLD
    assert any("most values differ" in r for r in reasons)


def test_full_scan_finds_key_the_sample_would_miss():
    zips = pd.Series(RNG.integers(1000, 99990, 15000))
    new = pd.DataFrame({"store_zip": zips.sample(120, random_state=1).values, "area": RNG.uniform(80, 900, 120)})
    other_full = pd.DataFrame({"geolocation_zip_code_prefix": zips.values})
    found = full_scan_candidates(new, other_full.sample(2000, random_state=2), lambda c: other_full[c])
    assert [(a, b) for a, b, _ in found] == [("store_zip", "geolocation_zip_code_prefix")]


# ---------------------------------------------------------------- learning from feedback
def _cand(status, **f):
    base = {k: 0.0 for k in ["value_score", "name_score", "pattern_match", "kind_compatible", "small_domain",
                             "row_number", "measure", "free_text", "low_overlap", "key_like",
                             "prev_accepted", "prev_rejected", "prior"]}
    base.update(f)
    return {"status": status, "features": base}


def test_link_model_needs_both_classes(tmp_path):
    model = LinkModel(tmp_path / "m.json")
    assert model.fit([_cand("accepted", value_score=1, prior=0.9)] * 5) is None
    assert not model.active


def test_link_model_learns_from_decisions(tmp_path):
    model = LinkModel(tmp_path / "m.json")
    cands = ([_cand("accepted", value_score=1, name_score=1, kind_compatible=1, prior=0.9)] * 4
             + [_cand("rejected", value_score=1, row_number=1, prior=0.4)] * 4)
    params = model.fit(cands)
    assert params and model.active and (tmp_path / "m.json").exists()
    good = {**cands[0]["features"]}
    bad = {**cands[-1]["features"]}
    assert model.predict(good) > 0.5 > model.predict(bad)
    final, learned = model.score(good, good["prior"])
    assert learned is not None and 0 <= final <= 1
    assert LinkModel(tmp_path / "m.json").active                       # persisted as JSON


# ---------------------------------------------------------------- incremental updater integration
@pytest.fixture
def project(tmp_path):
    """Tiny Olist-like project: customers + orders with hash IDs and states."""
    proc = tmp_path / "datasets" / "processed" / "olist"
    proc.mkdir(parents=True)
    cust_ids = _hex(300)
    states = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "ES", "PE", "CE", "PA", "MA"]
    pd.DataFrame({"customer_id": cust_ids, "customer_state": RNG.choice(states, 300),
                  "customer_zip_code_prefix": RNG.integers(1000, 99990, 300)}).to_parquet(
        proc / "olist_customers_dataset.parquet")
    pd.DataFrame({"order_id": _hex(400), "customer_id": RNG.choice(cust_ids, 400),
                  "order_item_count": RNG.integers(1, 6, 400)}).to_parquet(proc / "olist_orders_dataset.parquet")
    return tmp_path, cust_ids, states


def test_updater_suggests_real_links_and_hides_coincidences(project):
    from src.evolution.incremental_updater import IncrementalUpdater
    root, cust_ids, states = project
    upload = root / "complaints.csv"
    pd.DataFrame({"row_no": range(1, 201), "customer_id": RNG.choice(cust_ids, 200),
                  "customer_state": RNG.choice(states, 200), "severity": RNG.integers(1, 4, 200)}).to_csv(upload, index=False)
    up = IncrementalUpdater(str(root))
    diff = up.add_dataset(upload, domain="support")
    pending = {(c["column_a"], c["column_b"]) for c in up.list_candidates("pending")}
    hidden = {(c["column_a"], c["column_b"]) for c in up.list_candidates("hidden")}
    assert ("customer_id", "customer_id") in pending
    assert ("customer_state", "customer_state") in pending
    assert not any(a in ("row_no", "severity") for a, _ in pending)
    assert diff["candidates_found"] == len(up.list_candidates("pending"))
    assert diff["hidden_as_coincidence"] == len(up.list_candidates("hidden"))
    for c in up.state["candidates"]:
        assert c["reasons"] and "features" in c and 0 <= c["score"] <= 1


def test_decisions_retrain_model_and_restore_works(project):
    from src.evolution.incremental_updater import IncrementalUpdater
    root, cust_ids, states = project
    upload = root / "complaints.csv"
    pd.DataFrame({"row_no": range(1, 201), "customer_id": RNG.choice(cust_ids, 200),
                  "customer_state": RNG.choice(states, 200), "severity": RNG.integers(1, 4, 200)}).to_csv(upload, index=False)
    up = IncrementalUpdater(str(root))
    up.add_dataset(upload, domain="support")
    hidden = up.list_candidates("hidden")
    assert hidden, "expected at least one hidden coincidence"
    up.restore(hidden[0]["id"])
    assert any(c["id"] == hidden[0]["id"] for c in up.list_candidates("pending"))
    up.decide(hidden[0]["id"], False)
    for c in list(up.list_candidates("pending")):
        up.decide(c["id"], True)
    info = up.model_info()
    assert info["labels"] >= 2
    if info["labels"] >= LinkModel.MIN_LABELS:
        assert info["active"]


def test_upgrade_old_candidates(project):
    from src.evolution.incremental_updater import IncrementalUpdater
    root, cust_ids, states = project
    upload = root / "loans.csv"
    pd.DataFrame({"Customer_ID": range(1, 301), "Dependents": RNG.integers(0, 4, 300)}).to_csv(upload, index=False)
    up = IncrementalUpdater(str(root))
    up.add_dataset(upload, domain="finance")
    state = json.loads((root / "knowledge_base" / "state.json").read_text())
    for c in state["candidates"]:                     # simulate candidates saved before the upgrade
        for k in ("features", "kinds", "prior", "ml_score", "reasons"):
            c.pop(k, None)
        c["status"] = "pending"
    (root / "knowledge_base" / "state.json").write_text(json.dumps(state))
    up = IncrementalUpdater(str(root))
    n_old = len(up.list_candidates("pending"))
    assert up.upgrade_candidates() == n_old
    assert all(c.get("features") for c in up.state["candidates"])
