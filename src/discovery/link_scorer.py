"""
Semantic link scoring for cross-domain join candidates.

The DiscoveryEngine proposes column pairs from value overlap and name similarity.
On real data that alone produces many coincidences: row numbers (1, 2, 3 ...) match
any other numbered table, small codes (0-3) match instalment counts, amounts match
other amounts. This module decides how *plausible* each pair is as a real join:

1. ``profile_column``  - what kind of data a column holds (hash ID, integer ID,
   row number, short code, category, free text, date, measure, small set ...).
2. ``pair_features``   - interpretable features for a pair: full-column value
   containment, token-level name similarity (with abbreviations), value-shape match,
   key structure, and coincidence risks.
3. ``prior_score``     - an interpretable score in [0, 1] with human-readable reasons.
4. ``LinkModel``       - logistic regression trained on the user's Accept/Reject
   decisions, blended with the prior as labels accumulate (the feedback loop).

Everything is plain pandas / scikit-learn and the model is stored as JSON.
"""
import json
import math
import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

SUGGEST_THRESHOLD = 0.55          # >= this: shown for review; below: hidden as likely coincidence
HIGH_THRESHOLD = 0.80
SMALL_DOMAIN = 12                 # <= this many distinct values = coincidence-prone

ABBREVIATIONS = {
    "cust": "customer", "custid": "customer", "client": "customer", "qty": "quantity", "amt": "amount",
    "num": "number", "nbr": "number", "no": "number", "cat": "category", "categ": "category",
    "prod": "product", "item": "item", "addr": "address", "uf": "state", "st": "state",
    "zipcode": "zip", "postal": "zip", "postcode": "zip", "cep": "zip", "dt": "date", "ts": "timestamp",
    "desc": "description", "pmt": "payment", "pay": "payment", "txn": "transaction", "trans": "transaction",
    "sku": "product", "seller": "seller", "vendor": "seller", "supplier": "seller", "cnt": "count",
}
GENERIC_TOKENS = {"id", "code", "key", "number", "name", "type", "value", "date", "the", "of", "dataset"}
# Words for measurements: two columns ending in "score" or "amount" are usually NOT the same thing.
MEASURE_WORDS = {"score", "amount", "price", "value", "count", "total", "rate", "quantity", "weight", "length",
                 "height", "width", "size", "number", "qty", "cost", "fee", "income", "age", "duration", "days"}

FEATURES = ["value_score", "name_score", "pattern_match", "kind_compatible", "small_domain",
            "row_number", "measure", "free_text", "low_overlap", "key_like",
            "prev_accepted", "prev_rejected", "prior"]


# ---------------------------------------------------------------- column profiling
def _tokens(name):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    raw = [t for t in re.split(r"[^A-Za-z0-9]+", s.lower()) if t]
    return [ABBREVIATIONS.get(t, t) for t in raw]


def _shape(values):
    """Charset class + median length of string values, e.g. ('alpha', 2) for state codes."""
    vals = [str(v) for v in values[:300]]
    if not vals:
        return ("empty", 0)
    joined = "".join(vals)
    if re.fullmatch(r"[0-9a-f]+", joined):
        cls = "hex" if any(c.isalpha() for c in joined) else "digit"
    elif re.fullmatch(r"[A-Za-z]+", joined):
        cls = "alpha"
    elif re.fullmatch(r"[A-Za-z0-9]+", joined):
        cls = "alnum"
    else:
        cls = "mixed"
    return (cls, int(np.median([len(v) for v in vals])))


def profile_column(series, name=""):
    """Describe what kind of data a column holds."""
    s = series.dropna()
    n = len(s)
    distinct = int(s.nunique()) if n else 0
    unique_ratio = distinct / n if n else 0.0
    tokens = set(_tokens(name))
    idish = bool(tokens & {"id", "code", "key", "zip", "number"})
    out = {"distinct": distinct, "rows": n, "unique_ratio": round(unique_ratio, 4), "shape": ("empty", 0)}

    if n == 0:
        out["kind"] = "empty"
        return out
    if pd.api.types.is_bool_dtype(s):
        out["kind"] = "small_set"
        return out
    if pd.api.types.is_datetime64_any_dtype(s):
        out["kind"] = "datetime"
        return out
    if pd.api.types.is_numeric_dtype(s):
        is_int = pd.api.types.is_integer_dtype(s) or bool(np.all(np.mod(s.astype(float), 1) == 0))
        if distinct <= SMALL_DOMAIN:
            out["kind"] = "small_set"
        elif is_int and distinct == n and int(s.max()) - int(s.min()) + 1 == n and n >= 20:
            out["kind"] = "row_number"
        elif is_int and (idish or unique_ratio > 0.9):
            out["kind"] = "int_id"
        else:
            out["kind"] = "measure"
        out["shape"] = ("digit" if is_int else "decimal", 0)
        return out

    text = s.astype(str)
    sample = text.sample(min(len(text), 300), random_state=0).tolist()
    shape = _shape(sample)
    out["shape"] = shape
    avg_len = float(np.mean([len(v) for v in sample]))
    has_space = np.mean([" " in v for v in sample])
    if shape[0] == "hex" and avg_len >= 16:
        out["kind"] = "hash_id"
    elif 8 <= avg_len <= 30 and _looks_like_date(sample):     # "2018-01-18" or "2018-01-18 00:00:00"
        out["kind"] = "datetime"
    elif avg_len > 30 or np.mean([len(v.split()) for v in sample]) >= 4:     # sentences, comments
        out["kind"] = "free_text"
    elif distinct <= SMALL_DOMAIN:
        out["kind"] = "small_set"
    elif avg_len <= 4 and has_space < 0.05:
        out["kind"] = "short_code"
    elif unique_ratio > 0.9 and (idish or has_space < 0.05):
        out["kind"] = "string_id"
    else:
        out["kind"] = "category"
    return out


def _looks_like_date(values):
    sample = [v for v in values[:50] if v]
    if not sample or not sample[0][:1].isdigit() or not any(ch in sample[0] for ch in "-/:"):
        return False
    parsed = pd.to_datetime(pd.Series(sample), errors="coerce", format="mixed")
    return parsed.notna().mean() >= 0.9


JOIN_KINDS = {"hash_id", "int_id", "string_id", "short_code", "category", "small_set"}
COMPATIBLE = {
    frozenset({"hash_id"}), frozenset({"int_id"}), frozenset({"string_id"}), frozenset({"short_code"}),
    frozenset({"category"}), frozenset({"small_set"}), frozenset({"row_number"}), frozenset({"int_id", "row_number"}),
    frozenset({"short_code", "category"}), frozenset({"category", "small_set"}), frozenset({"string_id", "category"}),
    frozenset({"short_code", "small_set"}), frozenset({"hash_id", "string_id"}),
}


# ---------------------------------------------------------------- full-column candidate scan
SCAN_KINDS = {"hash_id", "int_id", "string_id", "short_code", "category"}


def full_scan_candidates(df_a, sample_b, load_full_b, seen=frozenset(), min_containment=0.5):
    """Extra candidate pairs the sampled DiscoveryEngine can miss.

    For every key-like column of ``df_a`` (IDs, codes, categories) and every column of
    the other dataset holding a compatible kind of data, check what share of A's
    distinct values exist in the FULL column of B (``load_full_b(column)``). Pairs
    with containment >= ``min_containment`` are returned as (col_a, col_b, containment).
    Row numbers, small sets, measures, dates and free text are skipped on purpose.
    """
    prof_a = {c: profile_column(df_a[c], c) for c in df_a.columns}
    prof_b = {c: profile_column(sample_b[c], c) for c in sample_b.columns}
    found = []
    for col_a, pa in prof_a.items():
        if pa["kind"] not in SCAN_KINDS:
            continue
        for col_b, pb in prof_b.items():
            if (col_a, col_b) in seen or pb["kind"] not in SCAN_KINDS:
                continue
            if frozenset({pa["kind"], pb["kind"]}) not in COMPATIBLE:
                continue
            a_in_b, _ = containment(df_a[col_a], load_full_b(col_b))
            if a_in_b >= min_containment:
                found.append((col_a, col_b, a_in_b))
    return found


# ---------------------------------------------------------------- pair features
def name_similarity(a, b):
    """Max of character similarity and token containment (ignoring generic tokens)."""
    na, nb = re.sub(r"[^a-z0-9]", "", str(a).lower()), re.sub(r"[^a-z0-9]", "", str(b).lower())
    char = SequenceMatcher(None, na, nb).ratio() if na and nb else 0.0
    ta, tb = set(_tokens(a)), set(_tokens(b))
    ca, cb = ta - GENERIC_TOKENS, tb - GENERIC_TOKENS
    if not ca or not cb:                       # e.g. "id" vs "code": compare full token sets
        ca, cb = ta, tb
    token = len(ca & cb) / min(len(ca), len(cb)) if ca and cb else 0.0
    # Same core attribute with different entity prefixes, e.g. customer_city vs geolocation_city,
    # customer_zip_code_prefix vs seller_zip_code_prefix: the final non-generic word matches.
    core_a = [t for t in _tokens(a) if t not in GENERIC_TOKENS]
    core_b = [t for t in _tokens(b) if t not in GENERIC_TOKENS]
    if core_a and core_b and core_a[-1] == core_b[-1] and core_a[-1] not in MEASURE_WORDS:
        token = max(token, 0.85)
    return round(max(char, token), 4), round(token, 4)


def containment(values_a, values_b):
    """Share of A's distinct values found in B (exact match on string form)."""
    a = set(pd.Series(values_a).dropna().astype(str).unique())
    b = set(pd.Series(values_b).dropna().astype(str).unique())
    if not a or not b:
        return 0.0, 0.0
    inter = len(a & b)
    return round(inter / len(a), 4), round(inter / len(b), 4)


def pair_features(name_a, series_a, name_b, series_b, sampled_overlap=0.0,
                  accepted_pairs=frozenset(), rejected_pairs=frozenset()):
    """Features + kinds for one candidate pair. series_b should be the FULL column when possible."""
    pa, pb = profile_column(series_a, name_a), profile_column(series_b, name_b)
    a_in_b, b_in_a = containment(series_a, series_b)
    value_score = max(float(sampled_overlap or 0), a_in_b, b_in_a)
    name_score, token_score = name_similarity(name_a, name_b)
    kinds = frozenset({pa["kind"], pb["kind"]})
    norm_pair = (_norm(name_a), _norm(name_b))
    shape_match = (pa["shape"][0] == pb["shape"][0]
                   and abs(pa["shape"][1] - pb["shape"][1]) <= max(1, 0.15 * max(pa["shape"][1], pb["shape"][1])))
    feats = {
        "value_score": round(value_score, 4),
        "name_score": name_score,
        "pattern_match": 1.0 if shape_match else 0.0,
        "kind_compatible": 1.0 if kinds in COMPATIBLE else 0.0,
        "small_domain": 1.0 if min(pa["distinct"], pb["distinct"]) <= SMALL_DOMAIN else 0.0,
        "row_number": 1.0 if "row_number" in kinds else 0.0,
        "measure": 1.0 if "measure" in kinds else 0.0,
        "free_text": 1.0 if "free_text" in kinds or "datetime" in kinds else 0.0,
        "low_overlap": 1.0 if value_score < 0.3 else 0.0,
        "key_like": 1.0 if (max(pa["unique_ratio"], pb["unique_ratio"]) > 0.95
                            and max(a_in_b, b_in_a) >= 0.9 and kinds & JOIN_KINDS) else 0.0,
        "prev_accepted": 1.0 if norm_pair in accepted_pairs else 0.0,
        "prev_rejected": 1.0 if norm_pair in rejected_pairs else 0.0,
    }
    meta = {"kind_a": pa["kind"], "kind_b": pb["kind"], "containment_a_in_b": a_in_b,
            "containment_b_in_a": b_in_a, "token_similarity": token_score,
            "distinct_a": pa["distinct"], "distinct_b": pb["distinct"]}
    return feats, meta


def _norm(col):
    return "".join(ch.lower() for ch in str(col) if ch.isalnum())


# ---------------------------------------------------------------- interpretable prior
def prior_score(f, meta=None):
    """Interpretable plausibility in [0, 1] plus the reasons that moved it."""
    meta = meta or {}
    reasons = []
    score = 0.50 * f["value_score"] + 0.35 * f["name_score"] + 0.15 * f["pattern_match"]

    if f["row_number"]:
        score *= 0.35
        reasons.append("row numbers (1, 2, 3…) match any numbered table")
    if f["measure"]:
        score *= 0.25
        reasons.append("amounts/sizes are measurements, not join keys")
    if f["free_text"]:
        score *= 0.30
        reasons.append("dates or free text rarely identify the same record")
    if f["small_domain"]:
        if f["name_score"] < 0.6:
            score *= 0.20
            reasons.append(f"only a few distinct values (≤{SMALL_DOMAIN}) and different names: likely chance")
        elif f["name_score"] < 0.8:
            score *= 0.60
            reasons.append(f"only a few distinct values (≤{SMALL_DOMAIN})")
    if not f["kind_compatible"] and not (f["row_number"] or f["measure"] or f["free_text"]):
        score *= 0.35
        reasons.append(f"different kinds of data ({meta.get('kind_a', '?')} vs {meta.get('kind_b', '?')})")
    if f["low_overlap"] and f["name_score"] >= 0.6:
        score *= 0.50
        reasons.append("similar names but most values differ")
    if f["key_like"]:
        score = min(1.0, score + 0.05)
        reasons.append("looks like a foreign key → primary key")
    if f["prev_accepted"]:
        score = min(1.0, score + 0.10)
        reasons.append("you accepted this column pair before")
    if f["prev_rejected"]:
        score *= 0.50
        reasons.append("you rejected this column pair before")
    if not reasons:
        reasons.append("values and names agree")
    return round(float(min(max(score, 0.0), 1.0)), 4), reasons


def confidence_label(score):
    return "HIGH" if score >= HIGH_THRESHOLD else "MEDIUM" if score >= SUGGEST_THRESHOLD else "LOW"


# ---------------------------------------------------------------- learning from feedback
class LinkModel:
    """Logistic regression on the user's Accept/Reject decisions, blended with the prior.

    weight = min(0.6, labels / 25): the more decisions, the more the learned model counts.
    Needs at least 4 decisions with both an accept and a reject before it is used.
    """
    MIN_LABELS = 4

    def __init__(self, path):
        self.path = Path(path)
        self.params = json.loads(self.path.read_text()) if self.path.exists() else None

    @property
    def active(self):
        return bool(self.params)

    def weight(self):
        return min(0.6, self.params["labels"] / 25) if self.params else 0.0

    def fit(self, candidates):
        labelled = [c for c in candidates if c.get("status") in ("accepted", "rejected") and c.get("features")]
        y = np.array([1 if c["status"] == "accepted" else 0 for c in labelled])
        if len(labelled) < self.MIN_LABELS or len(set(y)) < 2:
            self.params = None
            if self.path.exists():
                self.path.unlink()
            return None
        from sklearn.linear_model import LogisticRegression
        X = np.array([[c["features"].get(k, 0.0) for k in FEATURES] for c in labelled])
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(X, y)
        acc = float((clf.predict(X) == y).mean())
        self.params = {
            "features": FEATURES, "coef": clf.coef_[0].round(4).tolist(),
            "intercept": round(float(clf.intercept_[0]), 4), "labels": int(len(y)),
            "accepted": int(y.sum()), "rejected": int(len(y) - y.sum()),
            "train_accuracy": round(acc, 3), "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        self.path.write_text(json.dumps(self.params, indent=2))
        return self.params

    def predict(self, features):
        if not self.params:
            return None
        z = self.params["intercept"] + sum(w * features.get(k, 0.0)
                                           for w, k in zip(self.params["coef"], self.params["features"]))
        return round(1 / (1 + math.exp(-z)), 4)

    def score(self, features, prior):
        """Final score: prior alone, or prior blended with the learned probability."""
        p = self.predict({**features, "prior": prior})
        if p is None:
            return prior, None
        w = self.weight()
        return round((1 - w) * prior + w * p, 4), p

    def top_weights(self, n=5):
        if not self.params:
            return []
        pairs = sorted(zip(self.params["features"], self.params["coef"]), key=lambda kv: -abs(kv[1]))
        return pairs[:n]
