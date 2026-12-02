"""Add Dataset page: upload -> profile -> incremental pipeline -> review suggested links."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.evolution.incremental_updater import IncrementalUpdater

try:
    from components.upload_report import live_states, render_upload_report, stepper_html
except ImportError:  # keep the page working if the report module is missing
    live_states = render_upload_report = stepper_html = None

STAGES = ["Ingest", "Understand", "Discover", "Graph"]


@st.cache_resource
def _updater(root):
    return IncrementalUpdater(root)


def _save_upload(root, uploaded):
    folder = Path(root) / "datasets" / "raw" / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / uploaded.name
    dest.write_bytes(uploaded.getbuffer())
    return dest


_fragment = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None) or (lambda f: f)


def _rerun_fragment():
    try:
        st.rerun(scope="fragment")      # only this list refreshes, not the whole dashboard
    except TypeError:
        st.rerun()


FEATURE_LABELS = {
    "value_score": "values match", "name_score": "names match", "pattern_match": "same value format",
    "kind_compatible": "same kind of data", "small_domain": "few distinct values", "row_number": "row numbers",
    "measure": "measurements", "free_text": "dates / free text", "low_overlap": "low value overlap",
    "key_like": "foreign-key shape", "prev_accepted": "accepted before", "prev_rejected": "rejected before",
    "prior": "rule-based score",
}


def _model_box(up):
    info = up.model_info()
    with st.container(border=True):
        if not info["active"]:
            need = max(info["needed"], 0)
            st.markdown("**🧠 Link model:** learning from your decisions. "
                        + (f"It switches on after **{need} more** decision(s), with at least one accept and one reject."
                           if need else "It needs at least one accept **and** one reject."))
            st.caption("Until then, links are scored by the semantic rules: kind of data, full-column value match, "
                       "name meaning, and coincidence checks (row numbers, small codes, measurements).")
            return
        prm = info["params"]
        st.markdown(f"**🧠 Link model active** · learned from **{prm['labels']}** decisions "
                    f"({prm['accepted']} accepted, {prm['rejected']} rejected) · "
                    f"counts for **{info['weight']:.0%}** of each score · training accuracy {prm['train_accuracy']:.0%}")
        st.caption("Strongest signals it learned: " + ", ".join(
            f"{FEATURE_LABELS.get(k, k)} ({'+' if v > 0 else '−'}{abs(v):.2f})" for k, v in info["top_weights"]))


@_fragment
def _review_fragment(up):
    up.state = up._load_state()
    _model_box(up)
    pending = up.list_candidates("pending")
    hidden = up.list_candidates("hidden")
    st.caption("Candidates are hypotheses, not verified relationships. Every Accept / Reject retrains the "
               "link model and re-scores everything still open.")
    if not pending:
        st.success("Nothing waiting for review.")
    else:
        st.caption(f"{len(pending)} waiting for review")
    for cand in pending[:25]:
        with st.container(border=True):
            left, right = st.columns([4, 1.4])
            why = " · ".join(cand.get("reasons", [])[:2])
            ml = f" · learned {cand['ml_score']:.2f}" if cand.get("ml_score") is not None else ""
            left.markdown(
                f"**{cand['dataset_a']}.{cand['column_a']}** → **{cand['dataset_b']}.{cand['column_b']}**  \n"
                f"**{cand['confidence']}** · score {cand['score']:.2f}{ml} · {cand['evidence']}"
                + (f"  \n_{why}_" if why else ""))
            a_col, r_col = right.columns(2)
            if a_col.button("Accept", key=f"acc_{cand['id']}"):
                up.decide(cand["id"], True)
                _rerun_fragment()
            if r_col.button("Reject", key=f"rej_{cand['id']}"):
                up.decide(cand["id"], False)
                _rerun_fragment()
    if len(pending) > 25:
        st.caption(f"Showing top 25 of {len(pending)}.")

    if hidden:
        with st.expander(f"Hidden as likely coincidences ({len(hidden)})"):
            st.caption("These matched on values, but the scorer judged them implausible as joins. "
                       "Use **Review anyway** if you think one is real.")
            for cand in hidden[:40]:
                left, right = st.columns([4.2, 1.2], vertical_alignment="center")
                reason = (cand.get("reasons") or ["low score"])[0]
                left.markdown(f"`{cand['dataset_a']}.{cand['column_a']}` → `{cand['dataset_b']}.{cand['column_b']}`"
                              f" · score {cand['score']:.2f} · _{reason}_")
                if right.button("Review anyway", key=f"rst_{cand['id']}"):
                    up.restore(cand["id"])
                    _rerun_fragment()
            if len(hidden) > 40:
                st.caption(f"Showing 40 of {len(hidden)}.")


def render_add_dataset(root):
    up = _updater(str(root))
    up.state = up._load_state()          # pick up changes made in earlier reruns
    if any(c["status"] in ("pending", "hidden") and not c.get("features") for c in up.state["candidates"]):
        with st.spinner("Re-scoring earlier link candidates with the new link scorer…"):
            up.upgrade_candidates()

    # ---- summary strip ----
    s = up.stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Graph version", f"v{s['version']}")
    c2.metric("Uploaded datasets", s["uploaded_datasets"])
    c3.metric("Links to review", s["pending"])
    c4.metric("Accepted links", s["accepted"])

    tab_add, tab_review, tab_history = st.tabs(["Add dataset", "Review links", "Version history"])

    # ================= ADD =================
    with tab_add:
        uploaded = st.file_uploader("Drop a CSV, JSON, Parquet or Excel file",
                                    type=["csv", "json", "parquet", "xlsx", "xls"])
        if uploaded is not None:
            size_mb = uploaded.size / 1024 / 1024
            if size_mb > 500:
                st.error("File is larger than 500 MB. Split it or upload a sample.")
            else:
                col_a, col_b = st.columns(2)
                name = col_a.text_input("Dataset name", value=Path(uploaded.name).stem)
                domain = col_b.text_input("Domain tag", value="new_domain",
                                          help="e.g. logistics, finance, healthcare")
                st.caption(f"{uploaded.name} · {size_mb:.1f} MB · only this file is compared against "
                           "existing datasets; nothing already in the graph is recomputed.")

                if st.button("Run incremental pipeline", type="primary"):
                    steps = st.empty()             # live pipeline stepper
                    bar = st.progress(0, text="Starting...")

                    def _progress(stage, pct):
                        bar.progress(int(pct), text=f"{stage}...")
                        if stepper_html:
                            steps.markdown(stepper_html(live_states(stage)), unsafe_allow_html=True)

                    try:
                        dest = _save_upload(root, uploaded)
                        diff = up.add_dataset(dest, name, domain, progress=_progress)
                        bar.progress(100, text="Done")
                        st.session_state["last_diff"] = diff
                        st.session_state["upload_report_pick"] = diff["dataset"]   # show the new upload's report
                        st.cache_data.clear()      # refresh cached dataset inventory
                        st.rerun()                 # redraw so the version / counts at the top update
                    except Exception as exc:      # clear message instead of a stack trace
                        bar.empty()
                        st.error(f"Could not add dataset: {exc}")

        # ---- full report for an uploaded dataset (latest by default) ----
        diff = st.session_state.get("last_diff")
        names = list(up.state["datasets"].keys())
        if names and render_upload_report:
            st.divider()
            default = diff["dataset"] if diff and diff.get("dataset") in names else names[-1]
            if st.session_state.get("upload_report_pick") not in names:
                st.session_state["upload_report_pick"] = default
            chosen = st.selectbox("Report for uploaded dataset", list(reversed(names)), key="upload_report_pick")
            render_upload_report(up, chosen, diff)

    # ================= REVIEW =================
    with tab_review:
        _review_fragment(up)

    # ================= HISTORY =================
    with tab_history:
        hist = up.history()
        if hist:
            st.dataframe(pd.DataFrame(hist).drop(columns=["evolution"], errors="ignore"),
                         width="stretch", hide_index=True)
        else:
            st.caption("No changes yet.")
        uploaded_names = list(up.state["datasets"].keys())
        if uploaded_names:
            st.divider()
            target = st.selectbox("Undo an uploaded dataset", uploaded_names)
            if st.button("Roll back this dataset"):
                up.rollback_dataset(target)
                st.cache_data.clear()
                st.session_state.pop("last_diff", None)
                st.rerun()