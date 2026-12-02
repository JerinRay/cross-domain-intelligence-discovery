"""Knowledge Graph page: graph intelligence panels.

* Most influential sellers, products and customers (PageRank + business numbers)
* Seller risk with plain-language reasons
* Connection finder: shortest path between any two records, drawn as a chain

Reads logs/graph_intelligence/ (written by the pipeline or by
`python -m src.knowledge_graph.graph_intelligence`). If it is missing, the page offers to build it.
"""
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

GOLD = "#e9b765"
TYPE_COLORS = {"customer": "#f5b35b", "order": "#56d4e6", "order_item": "#b57bff", "product": "#ff8fb1",
               "seller": "#7fd6a8", "payment": "#6aa8ff", "review": "#ffd479"}
RISK_COLORS = {"High": "#ff7b7b", "Medium": "#f5c26b", "Low": "#7fd6a8"}

CSS = """
<style>
.gi-chips{display:flex;flex-wrap:wrap;gap:8px;margin:2px 0 12px}
.gi-chip{padding:6px 13px;border-radius:999px;font-size:13px;color:#f3efe6;border:1px solid rgba(255,255,255,.12);
  background:rgba(255,255,255,.04)}
.gi-chip b{color:#f5cd86;margin-right:4px}
.gi-list{max-height:380px;overflow-y:auto;display:flex;flex-direction:column;gap:8px;padding-right:4px}
.gi-list::-webkit-scrollbar{width:6px}.gi-list::-webkit-scrollbar-thumb{background:rgba(233,183,101,.35);border-radius:3px}
.gi-item{border:1px solid rgba(255,255,255,.08);background:rgba(255,255,255,.03);border-radius:12px;padding:9px 12px}
.gi-item .gi-top{display:flex;align-items:center;gap:8px;font-size:12.5px;color:#a7a399;margin-bottom:3px}
.gi-item code,.gi-path code{font-size:11.5px;color:#cfcabd;background:rgba(0,0,0,.25);padding:1px 5px;border-radius:5px}
.gi-item .gi-txt{font-size:13.5px;color:#f1ede4;line-height:1.5}
.gi-dot{display:inline-block;width:8px;height:8px;border-radius:50%}
.gi-path{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:10px 0 6px}
.gi-node{border-radius:10px;padding:6px 10px;font-size:12.5px;color:#14110b;font-weight:700;line-height:1.25}
.gi-node small{display:block;font-weight:500;font-size:11px;opacity:.8}
.gi-edge{font-size:11px;color:#a7a399;text-align:center;line-height:1.1}
.gi-edge b{display:block;color:#f5cd86;font-size:14px}
.gi-say{font-size:13.5px;color:#cfcabd;line-height:1.55}
</style>
"""


def _mtime(path):
    try:
        return Path(path).stat().st_mtime_ns
    except OSError:
        return 0


@st.cache_resource(show_spinner="Loading the knowledge graph…", max_entries=1)
def _load_graph(folder, stamp):
    from src.knowledge_graph.graph_intelligence import GraphIntelligence
    return GraphIntelligence.load(folder)


def load_graph(root):
    """Shared loader (also used by the chat box). Returns None if not built yet."""
    folder = Path(root) / "logs" / "graph_intelligence"
    if not (folder / "graph_adjacency.npz").exists():
        return None
    return _load_graph(str(folder), _mtime(folder / "graph_intelligence.json"))


def _fmt_money(v):
    return "—" if v is None else f"R$ {v:,.0f}"


def _short_id(x, n=12):
    return f"{str(x)[:n]}…"


def _table(rows, columns):
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame[[c for c, _ in columns if c in frame.columns]]
    return frame.rename(columns=dict(columns))


def render_graph_intelligence(root, glass_panel, panel_header):
    root = Path(root)
    st.markdown(CSS, unsafe_allow_html=True)
    gi = load_graph(root)
    if gi is None:
        with glass_panel("gi_build"):
            panel_header("✦", "Graph intelligence",
                         subtitle="Influence ranking, seller risk and a connection finder for the whole graph.")
            st.info("Graph intelligence has not been built yet. It is built by the pipeline, or now with the button "
                    "(about 10 seconds).")
            if st.button("Build graph intelligence", type="primary", key="gi_build_btn"):
                from src.knowledge_graph.graph_intelligence import build_and_save
                with st.spinner("Building graph intelligence…"):
                    build_and_save(root / "datasets" / "processed" / "olist", root / "logs" / "graph_intelligence",
                                   root / "logs" / "pipeline" / "olist_anomaly_investigation.csv")
                st.rerun()
        return
    s = gi.summary
    base = s.get("baseline", {})
    conc = s.get("concentration", {})

    # ------------------------------------------------------------ influence
    with glass_panel("gi_rank"):
        panel_header("✦", "Who matters most",
                     subtitle="Influence = PageRank on the knowledge graph (100 = most connected). A seller is "
                              "influential when it links many orders, products and customers.")
        chips = [
            f"<b>{conc.get('top_1pct_sellers_revenue_share', 0):.0%}</b>of revenue goes to the top 1% of sellers",
            f"<b>{conc.get('top_10pct_products_sales_share', 0):.0%}</b>of sales come from the top 10% of products",
            f"<b>{base.get('repeat_customers', 0):,}</b>repeat customers of {base.get('customers', 0):,}",
        ]
        st.markdown('<div class="gi-chips">' + "".join(f'<span class="gi-chip">{c}</span>' for c in chips) + "</div>",
                    unsafe_allow_html=True)
        t1, t2, t3 = st.tabs(["Sellers", "Products", "Customers"])
        with t1:
            frame = _table(s.get("top_sellers", []), [
                ("id", "Seller"), ("influence_score", "Influence"), ("orders", "Orders"), ("revenue", "Revenue (R$)"),
                ("customers", "Customers"), ("products", "Products"), ("review", "Avg review"), ("state", "State"),
                ("risk_level", "Risk")])
            st.dataframe(frame, hide_index=True, width="stretch", height=320, column_config={
                "Influence": st.column_config.ProgressColumn("Influence", min_value=0, max_value=100, format="%.0f"),
                "Revenue (R$)": st.column_config.NumberColumn(format="localized"),
                "Avg review": st.column_config.NumberColumn(format="%.2f ★")})
        with t2:
            frame = _table(s.get("top_products", []), [
                ("id", "Product"), ("influence_score", "Influence"), ("sold", "Items sold"), ("revenue", "Revenue (R$)"),
                ("sellers", "Sellers"), ("category", "Category"), ("review", "Avg review")])
            st.dataframe(frame, hide_index=True, width="stretch", height=320, column_config={
                "Influence": st.column_config.ProgressColumn("Influence", min_value=0, max_value=100, format="%.0f"),
                "Revenue (R$)": st.column_config.NumberColumn(format="localized"),
                "Avg review": st.column_config.NumberColumn(format="%.2f ★")})
        with t3:
            frame = _table(s.get("top_customers", []), [
                ("id", "Customer (unique)"), ("spend", "Spend (R$)"), ("orders", "Orders"), ("sellers", "Sellers"),
                ("review", "Avg review")])
            st.dataframe(frame, hide_index=True, width="stretch", height=320, column_config={
                "Spend (R$)": st.column_config.NumberColumn(format="localized"),
                "Avg review": st.column_config.NumberColumn(format="%.2f ★")})
            st.caption("Customers are grouped by customer_unique_id (one real person), ranked by total spend.")

    # ------------------------------------------------------------ seller risk
    with glass_panel("gi_risk"):
        rc = s.get("risk_counts", {})
        panel_header("⚠", "Seller risk",
                     subtitle=f"Late deliveries, low reviews and anomaly share compared with all sellers "
                              f"(typical late rate {base.get('late_rate', 0):.0%}, typical review "
                              f"{base.get('review', 0):.1f}★). Small sellers are pulled toward the average, so a "
                              "seller with 3 orders cannot outrank one with 300.")
        chips = "".join(
            f'<span class="gi-chip"><span class="gi-dot" style="background:{RISK_COLORS[k]}"></span> '
            f'{k} <b style="margin-left:6px">{rc.get(k, 0):,}</b></span>' for k in ("High", "Medium", "Low"))
        chips += (f'<span class="gi-chip">Not enough orders to judge <b style="margin-left:6px">'
                  f'{rc.get("Not enough orders", 0):,}</b></span>')
        st.markdown(f'<div class="gi-chips">{chips}</div>', unsafe_allow_html=True)
        risky = s.get("risky_sellers", [])
        if risky:
            items = "".join(
                f'<div class="gi-item"><div class="gi-top"><span class="gi-dot" style="background:'
                f'{RISK_COLORS.get(r["risk_level"], GOLD)}"></span><b style="color:#f5cd86">{escape(r["risk_level"])} '
                f'risk</b>· {r["orders"]:,} orders · {escape(r.get("state") or "")} · <code title="{escape(r["id"])}">'
                f'{escape(_short_id(r["id"]))}</code></div><div class="gi-txt">{escape(r["reason"])}</div></div>'
                for r in risky)
            st.markdown(f'<div class="gi-list">{items}</div>', unsafe_allow_html=True)
        else:
            st.success("No seller stands out as risky.")

    # ------------------------------------------------------------ connection finder
    with glass_panel("gi_path"):
        panel_header("⛓", "Connection finder",
                     subtitle="Paste any two IDs (customer, customer_unique_id, order, product or seller; the "
                              "first 8+ characters are enough) to see how they are connected.")
        top_sel = (s.get("top_sellers") or [{}])[0].get("id", "")
        top_cus = (s.get("top_customers") or [{}])[0].get("id", "")
        c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
        a = c1.text_input("From", value=st.session_state.get("gi_a", top_cus), key="gi_a_in")
        b = c2.text_input("To", value=st.session_state.get("gi_b", top_sel), key="gi_b_in")
        go_btn = c3.button("Find connection", type="primary", key="gi_go", width="stretch")
        if go_btn:
            st.session_state.gi_a, st.session_state.gi_b = a, b
        if go_btn or st.session_state.get("gi_result_for") == (a, b):
            st.session_state.gi_result_for = (a, b)
            ra, rb = gi.resolve(a), gi.resolve(b)
            if not ra or not rb:
                st.warning("Not found in the graph: " + ", ".join(x for x, r in ((a, ra), (b, rb)) if not r))
            else:
                path = gi.shortest_path(ra[0], rb[0])
                _draw_path(path, gi)


def _draw_path(path, gi):
    if not path:
        st.warning("These two records are not connected in the knowledge graph.")
        return
    parts = []
    for i, (node, edge, forward) in enumerate(path):
        if i:
            arrow = "→" if forward else "←"
            parts.append(f'<div class="gi-edge"><b>{arrow}</b>{escape(edge)}</div>')
        kind, _, rest = node.partition(":")
        label = kind.replace("_", " ").title()
        parts.append(f'<div class="gi-node" style="background:{TYPE_COLORS.get(kind, GOLD)}">{escape(label)}'
                     f'<small>{escape(rest[:10])}…</small></div>')
    st.markdown(f'<div class="gi-path">{"".join(parts)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="gi-say">{escape(gi.describe_path(path))}</div>', unsafe_allow_html=True)
