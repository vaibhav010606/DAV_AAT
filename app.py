"""Retail Intelligence System — interactive dashboard.

Run from the project folder:   streamlit run app.py
Needs the files written by the notebooks (data/clean.parquet, data/customers.parquet, outputs/*.csv).
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
SEG_ORDER = ["Champions", "Recent / promising", "At risk", "Lost / one-time"]
GUEST = "Guest (no ID)"
SEG_COLOUR = {"Champions": "#1b9e77", "Recent / promising": "#7570b3", "At risk": "#d95f02",
              "Lost / one-time": "#999999", GUEST: "#d9d9d9"}
BLUE = "#3b6ea5"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.set_page_config(page_title="Retail Intelligence System", page_icon="🛒", layout="wide")


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading sales data…")
def load():
    sales = pd.read_parquet(DATA / "clean.parquet")
    customers = pd.read_parquet(DATA / "customers.parquet")
    sales["Segment"] = sales.CustomerID.map(customers.set_index("CustomerID").Segment).fillna(GUEST)
    for col in ["Country", "ProductGroup", "DayOfWeek", "YearMonth"]:
        sales[col] = sales[col].astype(str)
    rules = pd.read_csv(OUT / "rules.csv", dtype={"antecedent_codes": str, "consequent_codes": str})
    edges = pd.read_csv(OUT / "network_edges.csv", dtype={"a": str, "b": str})
    communities = pd.read_csv(OUT / "product_communities.csv", dtype={"StockCode": str})
    sequences = pd.read_csv(OUT / "sequences.csv")
    iso = pd.read_csv(OUT / "country_summary.csv").set_index("Country").ISO3.dropna().to_dict()
    return sales, customers, rules, edges, communities, sequences, iso


missing = [p for p in [DATA / "clean.parquet", DATA / "customers.parquet", OUT / "rules.csv", OUT / "network_edges.csv",
                       OUT / "product_communities.csv", OUT / "sequences.csv", OUT / "country_summary.csv"] if not p.exists()]
if missing:
    st.error("Run the notebooks first (`python src/build_notebooks.py`). Missing: "
             + ", ".join(str(p.relative_to(ROOT)) for p in missing))
    st.stop()

sales, customers, rules, edges, communities, sequences, ISO = load()


def money(v):
    return f"£{v / 1e6:,.2f}M" if abs(v) >= 1e6 else f"£{v / 1e3:,.1f}k" if abs(v) >= 1e3 else f"£{v:,.0f}"


# ---------------------------------------------------------------- sidebar filters
st.sidebar.title("Filters")
st.sidebar.caption("Every page responds to these.")
lo, hi = sales.Date.min().date(), sales.Date.max().date()
dates = st.sidebar.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
start, end = (dates if isinstance(dates, tuple) and len(dates) == 2 else (lo, hi))
country_rank = sales.groupby("Country").Revenue.sum().sort_values(ascending=False).index.tolist()
pick_countries = st.sidebar.multiselect("Countries", country_rank, placeholder="All countries")
exclude_uk = st.sidebar.toggle("Exclude the United Kingdom", help="The UK is about 85% of revenue and hides the other markets.")
pick_segments = st.sidebar.multiselect("Customer segments", SEG_ORDER + [GUEST], placeholder="All segments")
pick_groups = st.sidebar.multiselect("Product groups", sorted(sales.ProductGroup.unique()), placeholder="All product groups")

mask = (sales.Date >= pd.Timestamp(start)) & (sales.Date <= pd.Timestamp(end))
if pick_countries:
    mask &= sales.Country.isin(pick_countries)
if exclude_uk:
    mask &= sales.Country != "United Kingdom"
if pick_segments:
    mask &= sales.Segment.isin(pick_segments)
if pick_groups:
    mask &= sales.ProductGroup.isin(pick_groups)
view = sales[mask]
st.sidebar.caption(f"{len(view):,} of {len(sales):,} sales lines selected")

st.title("Retail Intelligence System")
st.caption("Online Retail II · Dec 2009 – Dec 2011 · what sells together, who our customers are, and where and when to focus")
if view.empty:
    st.warning("No sales match these filters. Widen the date range or clear a filter.")
    st.stop()

n_orders = view.Invoice.nunique()
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Revenue", money(view.Revenue.sum()))
k2.metric("Orders", f"{n_orders:,}")
k3.metric("Identified customers", f"{view.CustomerID.nunique():,}")
k4.metric("Average order value", money(view.Revenue.sum() / n_orders))
k5.metric("Products sold", f"{view.StockCode.nunique():,}")

tab_over, tab_prod, tab_cust, tab_olap, tab_sim, tab_about = st.tabs(
    ["Overview", "Products & rules", "Customers", "OLAP explorer", "What-if simulation", "About"])

# ---------------------------------------------------------------- overview
with tab_over:
    left, right = st.columns([3, 2])
    with left:
        level = st.radio("Time level (roll-up / drill-down)", ["Year", "Quarter", "Month", "Week", "Day"], index=2, horizontal=True)
        freq = {"Year": "Y", "Quarter": "Q", "Month": "M", "Week": "W", "Day": "D"}[level]
        series = view.groupby(view.InvoiceDate.dt.to_period(freq)).Revenue.sum()
        series.index = series.index.to_timestamp()
        fig = px.line(series.reset_index(), x="InvoiceDate", y="Revenue", markers=level != "Day",
                      title=f"Revenue by {level.lower()}", labels={"InvoiceDate": "", "Revenue": "Revenue (£)"})
        fig.update_traces(line_color=BLUE)
        fig.update_yaxes(rangemode="tozero")
        st.plotly_chart(fig, width="stretch")
    with right:
        heat = view.pivot_table(index="DayOfWeek", columns="Hour", values="Revenue", aggfunc="sum").reindex(DAYS)
        fig = px.imshow(heat, color_continuous_scale="YlGnBu", aspect="auto", title="When orders are placed (revenue)",
                        labels={"x": "Hour of day", "y": "", "color": "£"})
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns([3, 2])
    with left:
        by_country = view.groupby("Country").agg(Revenue=("Revenue", "sum"), Orders=("Invoice", "nunique")).reset_index()
        by_country["ISO3"] = by_country.Country.map(ISO)
        by_country["Log revenue"] = np.log10(by_country.Revenue.clip(lower=1))
        fig = px.choropleth(by_country.dropna(subset=["ISO3"]), locations="ISO3", color="Log revenue", hover_name="Country",
                            hover_data={"Revenue": ":,.0f", "Orders": ":,", "ISO3": False, "Log revenue": False},
                            color_continuous_scale="Blues", title="Revenue by country (log colour scale — scroll to zoom)")
        fig.update_coloraxes(colorbar=dict(title="£", tickvals=[2, 3, 4, 5, 6, 7], ticktext=["100", "1k", "10k", "100k", "1M", "10M"]))
        fig.update_layout(margin=dict(l=0, r=0, b=0))
        st.plotly_chart(fig, width="stretch")
    with right:
        tree = view.groupby(["ProductGroup", "Description"]).Revenue.sum().reset_index()
        tree = tree.sort_values("Revenue", ascending=False).groupby("ProductGroup").head(8)
        fig = px.treemap(tree, path=["ProductGroup", "Description"], values="Revenue",
                         title="Revenue treemap: group → top 8 products (click to zoom)")
        fig.update_traces(hovertemplate="%{label}<br>£%{value:,.0f}<extra></extra>")
        fig.update_layout(margin=dict(l=0, r=0, b=0))
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- products and rules
with tab_prod:
    left, right = st.columns([2, 3])
    with left:
        top_n = st.slider("Top products to show", 5, 25, 10)
        top = view.groupby("Description").Revenue.sum().nlargest(top_n).sort_values().reset_index()
        fig = px.bar(top, x="Revenue", y="Description", orientation="h", title=f"Top {top_n} products by revenue",
                     labels={"Description": "", "Revenue": "Revenue (£)"})
        fig.update_traces(marker_color=BLUE)
        fig.update_layout(height=max(380, 26 * top_n + 120))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Association rules")
        st.caption("Mined once with FP-Growth on all baskets (minimum support 1%); the sidebar filters do not change them.")
        c1, c2, c3 = st.columns(3)
        min_sup = c1.slider("Min support %", 1.0, 5.0, 1.0, 0.1)
        min_conf = c2.slider("Min confidence %", 30, 95, 50, 5)
        min_lift = c3.slider("Min lift", 1.0, 50.0, 5.0, 0.5)
        search = st.text_input("Product name contains", placeholder="for example TEACUP or LUNCH BAG").upper().strip()
        shown = rules[(rules.support * 100 >= min_sup) & (rules.confidence * 100 >= min_conf) & (rules.lift >= min_lift)]
        if search:
            shown = shown[shown.antecedent.str.contains(search, regex=False) | shown.consequent.str.contains(search, regex=False)]
        st.write(f"**{len(shown):,} rules** match")
        st.dataframe(
            shown[["antecedent", "consequent", "support", "confidence", "lift", "count"]],
            width="stretch", height=330, hide_index=True,
            column_config={"antecedent": "If the basket has", "consequent": "it also has",
                           "support": st.column_config.NumberColumn("Support", format="percent"),
                           "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="percent"),
                           "lift": st.column_config.NumberColumn("Lift", format="%.1f"), "count": "Baskets"})

    st.subheader("Co-purchase network")
    n_edges = st.slider("Strongest links to draw", 20, 300, 100, 10)
    net = edges.nlargest(n_edges, "lift")
    comm = communities.set_index("StockCode").Community.to_dict()
    G = nx.Graph()
    for r in net.itertuples():
        G.add_edge(r.a, r.b, lift=r.lift)
        G.nodes[r.a]["name"], G.nodes[r.b]["name"] = r.a_name, r.b_name
    pos = nx.spring_layout(G, seed=7, k=0.5)
    ex, ey = [], []
    for u, v in G.edges():
        ex += [pos[u][0], pos[v][0], None]
        ey += [pos[u][1], pos[v][1], None]
    nodes = pd.DataFrame({"x": [pos[n][0] for n in G], "y": [pos[n][1] for n in G], "Product": [G.nodes[n]["name"].title() for n in G],
                          "Partners": [G.degree(n) for n in G], "Community": [str(comm.get(n, -1)) for n in G]})
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#bbbbbb", width=1), hoverinfo="skip", showlegend=False))
    for community, part in nodes.groupby("Community"):
        fig.add_trace(go.Scatter(x=part.x, y=part.y, mode="markers", name=f"Community {community}", text=part.Product,
                                 customdata=part.Partners, marker=dict(size=8 + 3 * part.Partners, line=dict(color="white", width=1)),
                                 hovertemplate="%{text}<br>%{customdata} partners<extra></extra>"))
    fig.update_layout(height=620, showlegend=False, xaxis_visible=False, yaxis_visible=False, margin=dict(l=0, r=0, t=30, b=0),
                      title=f"{G.number_of_nodes()} products, {G.number_of_edges()} links · colour = community · hover for names, drag to zoom")
    st.plotly_chart(fig, width="stretch")

    st.subheader("What customers buy next (sequential patterns)")
    two = sequences[sequences.length == 2].copy()
    two[["First order led by", "A later order led by"]] = two.pattern.str.split(" → ", expand=True)
    fig = px.imshow(two.pivot(index="First order led by", columns="A later order led by", values="lift"), text_auto=".2f",
                    color_continuous_scale="RdBu_r", color_continuous_midpoint=1, aspect="auto",
                    title="Lift of group → group sequences (above 1 = more likely than average)")
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- customers
with tab_cust:
    ids = view.CustomerID.dropna().unique()
    cview = customers[customers.CustomerID.isin(ids)]
    if cview.empty:
        st.info("The current filters contain only guest sales, so there are no identified customers to show.")
    else:
        st.caption(f"{len(cview):,} identified customers with sales in the current selection. RFM values and segments are "
                   "computed over the whole two years.")
        left, mid, right = st.columns([1, 1, 1])
        counts = cview.Segment.value_counts().reindex(SEG_ORDER).fillna(0).reset_index()
        counts.columns = ["Segment", "Customers"]
        with left:
            fig = px.pie(counts, names="Segment", values="Customers", color="Segment", color_discrete_map=SEG_COLOUR,
                         category_orders={"Segment": SEG_ORDER}, title="Customers by segment", hole=0.35)
            st.plotly_chart(fig, width="stretch")
        with mid:
            shares = cview.groupby("Segment").agg(Customers=("CustomerID", "size"), Revenue=("Monetary", "sum")).reindex(SEG_ORDER).fillna(0)
            shares = (shares / shares.sum() * 100).reset_index().melt("Segment", var_name="Share of", value_name="%")
            fig = px.bar(shares, x="Segment", y="%", color="Share of", barmode="group", title="Share of customers vs share of revenue",
                         color_discrete_sequence=["#9ecae1", "#3182bd"], labels={"Segment": ""})
            st.plotly_chart(fig, width="stretch")
        with right:
            prof = cview.groupby("Segment")[["Recency", "Frequency", "Monetary"]].median().reindex(SEG_ORDER).dropna()
            scaled = (prof - prof.min()) / (prof.max() - prof.min()).replace(0, 1)
            fig = go.Figure()
            for seg, row in scaled.iterrows():
                fig.add_trace(go.Scatterpolar(r=row.tolist() + [row.iloc[0]], theta=list(prof.columns) + [prof.columns[0]],
                                              name=seg, fill="toself", line_color=SEG_COLOUR[seg], opacity=0.7))
            fig.update_layout(title="Radar: median RFM profile (each axis min → max)", polar=dict(radialaxis=dict(showticklabels=False)))
            st.plotly_chart(fig, width="stretch")

        left, right = st.columns(2)
        with left:
            method = st.selectbox("Colour the clusters by", ["Segment", "Hierarchical", "BIRCH", "GMM", "DBSCAN", "Grid"],
                                  help="Segment = k-means (k = 4). −1 means noise / outlier for DBSCAN and Grid.")
            plot = cview.assign(Cluster=cview[method].astype(str))
            fig = px.scatter(plot, x="PC1", y="PC2", color="Cluster", opacity=0.6,
                             color_discrete_map=SEG_COLOUR if method == "Segment" else None,
                             category_orders={"Cluster": SEG_ORDER} if method == "Segment" else None,
                             hover_data={"CustomerID": True, "Recency": True, "Frequency": True, "Monetary": ":,.0f", "PC1": False, "PC2": False},
                             title="Clusters in PCA space (PC1 = value, PC2 = recency)")
            fig.update_traces(marker_size=5)
            st.plotly_chart(fig, width="stretch")
        with right:
            fig = px.box(cview, x="Segment", y="Monetary", color="Segment", color_discrete_map=SEG_COLOUR, log_y=True,
                         category_orders={"Segment": SEG_ORDER}, title="Spend per customer by segment (log scale)",
                         labels={"Monetary": "Spend (£)", "Segment": ""})
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, width="stretch")

        left, right = st.columns([3, 2])
        with left:
            fig = px.scatter(cview, x="Recency", y="Monetary", color="Segment", color_discrete_map=SEG_COLOUR, log_y=True, opacity=0.55,
                             category_orders={"Segment": SEG_ORDER}, symbol="Outlier", symbol_map={False: "circle", True: "diamond-open"},
                             hover_data=["CustomerID", "Frequency", "Country"], title="Recency vs monetary (diamonds = DBSCAN outliers)",
                             labels={"Recency": "Days since last order", "Monetary": "Spend (£)"})
            st.plotly_chart(fig, width="stretch")
        with right:
            st.subheader("Big-spender outliers (DBSCAN)")
            outliers = cview[cview.Outlier].nlargest(15, "Monetary")[["CustomerID", "Country", "Recency", "Frequency", "Monetary", "Segment"]]
            st.dataframe(outliers, hide_index=True, width="stretch",
                         column_config={"CustomerID": st.column_config.NumberColumn(format="%d"),
                                        "Monetary": st.column_config.NumberColumn("Spend £", format="%.0f")})

# ---------------------------------------------------------------- OLAP
with tab_olap:
    st.caption("Slice and dice with the sidebar filters; roll up, drill down and pivot with the controls below.")
    DIMS = {"Year": "Year", "Quarter": "Quarter", "Month": "YearMonth", "Weekday": "DayOfWeek", "Hour": "Hour",
            "Product group": "ProductGroup", "Country": "Country", "Segment": "Segment"}
    MEASURES = {"Revenue (£)": ("Revenue", "sum"), "Units": ("Quantity", "sum"), "Orders": ("Invoice", "nunique"),
                "Customers": ("CustomerID", "nunique")}
    c1, c2, c3, c4 = st.columns(4)
    row_dim = c1.selectbox("Rows", list(DIMS), index=5)
    col_dim = c2.selectbox("Columns", list(DIMS), index=1)
    measure = c3.selectbox("Measure", list(MEASURES))
    threshold = c4.number_input("Iceberg threshold (hide cells below)", min_value=0, value=0, step=1000)
    if row_dim == col_dim:
        st.warning("Choose two different dimensions.")
    else:
        column, agg = MEASURES[measure]
        cube = view.pivot_table(index=DIMS[row_dim], columns=DIMS[col_dim], values=column, aggfunc=agg, fill_value=0)
        if row_dim == "Weekday":
            cube = cube.reindex([d for d in DAYS if d in cube.index])
        if col_dim == "Weekday":
            cube = cube[[d for d in DAYS if d in cube.columns]]
        if row_dim in ("Country", "Product group", "Segment"):
            cube = cube.loc[cube.sum(axis=1).sort_values(ascending=False).index[:20]]
        cells = cube.size
        iceberg = cube.where(cube >= threshold)
        kept = int(iceberg.notna().sum().sum())
        st.write(f"**{row_dim} × {col_dim}** cuboid: {cells:,} cells, {kept:,} at or above the threshold "
                 f"({kept / cells:.0%} of cells, {iceberg.sum().sum() / max(cube.values.sum(), 1):.0%} of the total)")
        fig = px.imshow(iceberg, aspect="auto", color_continuous_scale="Blues", text_auto=".2s",
                        labels={"x": col_dim, "y": row_dim, "color": measure})
        fig.update_layout(height=max(380, 28 * len(cube) + 140))
        fig.update_xaxes(type="category")
        st.plotly_chart(fig, width="stretch")
        with st.expander("Show the pivot table with totals"):
            totals = cube.copy()
            totals["Total"] = totals.sum(axis=1)
            totals.loc["Total"] = totals.sum()
            st.dataframe(totals.round(0), width="stretch")

# ---------------------------------------------------------------- what-if
with tab_sim:
    st.caption("Offer a discount on product B to customers who buy product A. Uses all baskets, not the sidebar filters.")
    single = rules[(~rules.antecedent_codes.str.contains("|", regex=False)) & (~rules.consequent_codes.str.contains("|", regex=False))]
    single = single.sort_values("support", ascending=False).head(150)
    labels = single.antecedent.str.title() + "  →  " + single.consequent.str.title()
    choice = st.selectbox("Rule A → B (150 most frequent single-product rules)", labels.tolist())
    rule = single.iloc[labels.tolist().index(choice)]

    @st.cache_data
    def rule_stats(a, b):
        has_a = set(sales.loc[sales.StockCode == a, "Invoice"])
        b_rev = sales[sales.StockCode == b].groupby("Invoice").Revenue.sum()
        b_with_a = b_rev[b_rev.index.isin(has_a)]
        return len(has_a), len(b_with_a), float(b_with_a.mean()), float(b_with_a.std())

    n_a, n_both, avg_b, sd_b = rule_stats(rule.antecedent_codes, rule.consequent_codes)
    n_a_only = n_a - n_both
    c1, c2 = st.columns(2)
    discount = c1.slider("Discount on B (%)", 0, 50, 10, 5) / 100
    uplift = c2.slider("Uplift: share of A-only baskets that now add B (%)", 0, 100, 20, 5) / 100

    rng = np.random.default_rng(0)
    new = rng.binomial(n_a_only, uplift, 5000)
    spend = rng.normal(avg_b, sd_b / np.sqrt(np.maximum(new, 1))).clip(min=0)
    net = new * spend * (1 - discount) - n_both * avg_b * discount
    breakeven = n_both * discount / (n_a_only * (1 - discount)) if n_a_only and discount < 1 else float("inf")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Confidence", f"{rule.confidence:.0%}")
    m2.metric("Lift", f"{rule.lift:.1f}")
    m3.metric("Baskets with A and B", f"{n_both:,}")
    m4.metric("Baskets with A, not B", f"{n_a_only:,}")
    m5.metric("Expected net change", money(net.mean()), delta=f"{(net > 0).mean():.0%} of runs profitable", delta_color="off")
    fig = px.histogram(x=net, nbins=50, title="Net change in revenue from B over 5,000 simulated runs (two years of baskets)",
                       labels={"x": "Net revenue change (£)"}, color_discrete_sequence=["#1b9e77" if net.mean() > 0 else "#d95f02"])
    fig.add_vline(x=0, line_color="black")
    fig.update_layout(yaxis_title="Runs", showlegend=False)
    st.plotly_chart(fig, width="stretch")
    if breakeven > 1:
        st.warning(f"At a {discount:.0%} discount this promotion cannot break even: the discount handed to the {n_both:,} baskets "
                   f"that already contain both products is larger than anything the {n_a_only:,} A-only baskets could add.")
    else:
        st.info(f"Break-even: at a {discount:.0%} discount, at least **{breakeven:.0%}** of A-only baskets must add B.")
    st.caption("Assumptions: new buyers of B spend the same on it as existing A+B baskets; the discount applies to every basket "
               "containing both; no effect on other products.")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown("""
**Retail Intelligence System** is one mini project for two subjects:

- **Knowledge Discovery** — cleaning, a star-schema warehouse and OLAP cube, FP-Growth rules, PrefixSpan sequences,
  and six clustering methods on RFM features (notebooks `01`–`05`).
- **Data Analysis and Visualization** — EDA, a chart gallery and this dashboard (notebooks `02`, `06` and `app.py`).

**Visualization reference model:** raw data → data tables (clean data, warehouse, RFM, rules) → visual structures
(bars, maps, networks, treemaps) → views (these pages). The filters, sliders and cluster selector are the interaction
that feeds back into each stage.

**Interaction techniques used here:** filtering (sidebar, sliders, search box), zooming (drag on any chart, scroll on
the map, click into the treemap), details on demand (hover), and roll-up / drill-down (time level, OLAP explorer).

**Data:** Online Retail II, UCI Machine Learning Repository (CC BY 4.0). Customers are anonymous numeric IDs.
""")
