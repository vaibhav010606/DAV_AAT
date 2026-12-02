# %% [markdown]
# # 06 · Visualization gallery
#
# **Retail Intelligence System** — Phase 7. Covers **DAV Units 3, 4 and 5**. Every chart type on the
# syllabus is used on a question it naturally answers. The interactive versions (filter, zoom, hover)
# are in the Streamlit dashboard, `app.py`.
#
# | Unit | Topics in this notebook |
# |---|---|
# | 3 | bar, stacked bar, line, histogram, pie, frequency polygon, box plot, scatter; Gestalt principles; the visualization reference model |
# | 4 | trees (dendrogram, treemap), networks, clusters, multi-dimensional data (parallel coordinates, radar), text (word cloud), metaphor (calendar heatmap), misleading vs honest charts |
# | 5 | maps (choropleth), vector field (quiver), simulation (what-if), 3-D view |

# %%
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import networkx as nx
import squarify
from wordcloud import WordCloud
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data").is_dir())
DATA, FIG, OUT = ROOT / "data", ROOT / "outputs" / "figures", ROOT / "outputs"
sns.set_theme(style="whitegrid", palette="deep")
BLUE, GREY = "#3b6ea5", "#b8b8b8"
SEG_ORDER = ["Champions", "Recent / promising", "At risk", "Lost / one-time"]
SEG_COLOUR = dict(zip(SEG_ORDER, ["#1b9e77", "#7570b3", "#d95f02", "#999999"]))


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


df = pd.read_parquet(DATA / "clean.parquet")
cust = pd.read_parquet(DATA / "customers.parquet")
rules = pd.read_csv(OUT / "rules.csv", dtype={"antecedent_codes": str, "consequent_codes": str})
df["Segment"] = df.CustomerID.map(cust.set_index("CustomerID").Segment).fillna("Guest (no ID)")
orders = df.groupby("Invoice").agg(OrderValue=("Revenue", "sum"), When=("InvoiceDate", "first"))
print(f"{len(df):,} sales lines, {len(cust):,} customers, {len(rules):,} rules")

# %% [markdown]
# ## Unit 3 — the eight basic charts
#
# **Gestalt principles applied throughout:**
#
# - **Similarity** — one colour means one thing. Each segment keeps its colour in every chart; a single
#   blue is used when colour carries no meaning.
# - **Proximity** — related bars are placed together (segments within a country).
# - **Figure and ground** — the item that matters is coloured, the rest is grey.
# - **Avoiding overload** — top-N only (10 products, 6 countries), at most five colours, direct labels instead of legends where possible.

# %%
fig, ax = plt.subplots(2, 2, figsize=(16, 10))

# Bar — which products earn the most?
top = df.groupby("Description").Revenue.sum().nlargest(10)[::-1] / 1e3
ax[0, 0].barh(top.index.str.title(), top.values, color=[GREY] * 9 + [BLUE])
for y, v in enumerate(top.values):
    ax[0, 0].text(v, y, f" £{v:,.0f}k", va="center", fontsize=9)
ax[0, 0].set(title="Bar chart — top 10 products by revenue", xlabel="Revenue (£ thousand)", xlim=(0, top.max() * 1.15))

# Stacked bar — revenue by country and segment (UK shown separately because it dwarfs the rest)
top_c = df[df.Country != "United Kingdom"].groupby("Country", observed=True).Revenue.sum().nlargest(6).index
stack = df[df.Country.isin(top_c)].pivot_table(index="Country", columns="Segment", values="Revenue", aggfunc="sum",
                                               observed=True).fillna(0).loc[top_c] / 1e3
stack = stack[[c for c in SEG_ORDER + ["Guest (no ID)"] if c in stack]]
stack.plot.bar(stacked=True, ax=ax[0, 1], color=[{**SEG_COLOUR, "Guest (no ID)": "#dddddd"}[c] for c in stack], rot=0, width=0.7)
ax[0, 1].set(title="Stacked bar — revenue by country and segment (top 6 outside the UK)", xlabel="", ylabel="Revenue (£ thousand)")
ax[0, 1].legend(title="", fontsize=8)

# Line — how does revenue move over time?
monthly = df.groupby(df.InvoiceDate.dt.to_period("M")).Revenue.sum().iloc[:-1] / 1e3
monthly.index = monthly.index.to_timestamp()
ax[1, 0].plot(monthly.index, monthly.values, marker="o", color=BLUE)
for peak in monthly.nlargest(2).index:
    ax[1, 0].annotate(f"{peak:%b %Y}\n£{monthly[peak]:,.0f}k", (peak, monthly[peak]), xytext=(-55, -8),
                      textcoords="offset points", fontsize=9)
ax[1, 0].set(title="Line chart — monthly revenue", ylabel="Revenue (£ thousand)", ylim=(0, None))
ax[1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

# Histogram — how big is a typical order?
ax[1, 1].hist(orders.OrderValue.clip(upper=1500), bins=50, color=BLUE)
ax[1, 1].axvline(orders.OrderValue.median(), color="black", ls="--", label=f"median £{orders.OrderValue.median():,.0f}")
ax[1, 1].set(title="Histogram — order value (orders above £1,500 grouped in the last bar)", xlabel="Order value (£)", ylabel="Orders")
ax[1, 1].legend()
save("06_unit3_a")

# %%
fig, ax = plt.subplots(2, 2, figsize=(16, 10))

# Pie — share of customers by segment (four slices; a pie works only with few parts of one whole)
counts = cust.Segment.value_counts().reindex(SEG_ORDER)
ax[0, 0].pie(counts, labels=[f"{s}\n{n:,}" for s, n in counts.items()], colors=[SEG_COLOUR[s] for s in SEG_ORDER],
             autopct="%1.0f%%", startangle=90, counterclock=False, wedgeprops={"edgecolor": "white"})
ax[0, 0].set(title="Pie chart — customers by segment")

# Frequency polygon — when in the day are orders placed?
hours = orders.When.dt.hour
for label, mask, colour in [("Mon–Thu", orders.When.dt.dayofweek <= 3, BLUE), ("Fri & Sun", orders.When.dt.dayofweek >= 4, "#d95f02")]:
    freq = hours[mask].value_counts(normalize=True).reindex(range(6, 21), fill_value=0) * 100
    ax[0, 1].plot(freq.index, freq.values, marker="o", color=colour, label=label)
ax[0, 1].set(title="Frequency polygon — share of orders by hour of day", xlabel="Hour", ylabel="% of that group's orders")
ax[0, 1].legend()

# Box plot — how does spend differ between segments?
sns.boxplot(data=cust, x="Segment", y="Monetary", order=SEG_ORDER, palette=SEG_COLOUR, ax=ax[1, 0], fliersize=2)
ax[1, 0].set(yscale="log", title="Box plot — total spend per customer by segment (log scale)", xlabel="", ylabel="Spend (£)")

# Scatter — recency against monetary
for seg in SEG_ORDER:
    s = cust[cust.Segment == seg]
    ax[1, 1].scatter(s.Recency, s.Monetary, s=7, alpha=0.5, color=SEG_COLOUR[seg], label=seg)
ax[1, 1].set(yscale="log", title="Scatter plot — recency vs monetary", xlabel="Days since last order", ylabel="Spend (£)")
ax[1, 1].legend(markerscale=3, fontsize=8)
save("06_unit3_b")

# %% [markdown]
# ### The visualization reference model
#
# Card, Mackinlay and Shneiderman describe visualization as a pipeline of three transformations, with
# the user able to adjust each one. Our project maps onto it stage by stage.

# %%
fig, ax = plt.subplots(figsize=(15, 4.4))
ax.axis("off")
stages = [
    ("Raw data", "online_retail_II.xlsx\n1,067,371 rows", "#f2f2f2"),
    ("Data tables", "clean.parquet\nstar schema · RFM table\nrules · sequences", "#d6e6f5"),
    ("Visual structures", "bars · lines · maps\nnetworks · treemaps\n(position, colour, size)", "#d9ead3"),
    ("Views", "dashboard pages\nfiltered · zoomed\nhover details", "#fde2c4"),
]
arrows = ["Data\ntransformations\n(notebooks 01–05)", "Visual\nmappings\n(06 and app.py)", "View\ntransformations\n(Streamlit + Plotly)"]
xs = [0.09, 0.36, 0.63, 0.90]
for (title, body, colour), x in zip(stages, xs):
    ax.text(x, 0.6, f"{title}\n\n{body}", ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.7", fc=colour, ec="#444"))
for i, label in enumerate(arrows):
    ax.annotate("", xy=(xs[i + 1] - 0.085, 0.6), xytext=(xs[i] + 0.085, 0.6), arrowprops=dict(arrowstyle="->", lw=1.8))
    ax.text((xs[i] + xs[i + 1]) / 2, 0.83, label, ha="center", va="bottom", fontsize=8.5, style="italic")
ax.annotate("", xy=(0.09, 0.2), xytext=(0.90, 0.2), arrowprops=dict(arrowstyle="->", lw=1.2, color="crimson", ls="--"))
ax.text(0.5, 0.11, "Human interaction: date / country / segment filters, cluster choice, what-if sliders feed back into every stage",
        ha="center", color="crimson", fontsize=9.5)
ax.set(xlim=(0, 1), ylim=(0, 1), title="Visualization reference model applied to this project")
save("06_reference_model")

# %% [markdown]
# **Why this is visual *analytics*, not just visualization.** The charts are not only drawn from raw
# numbers. Automated analysis — FP-Growth rules, k-means segments, DBSCAN outliers — produces new data
# tables, and the user then steers with filters and sliders and sees the models respond. Analysis and
# interaction work in a loop.

# %% [markdown]
# ## Unit 4 — trees
#
# **Treemap:** area shows revenue; the hierarchy is product group → product. **Dendrogram:** product
# groups merged by how similar their seasonal pattern is.

# %%
fig, ax = plt.subplots(1, 2, figsize=(17, 6.4), gridspec_kw={"width_ratios": [1.5, 1]})
grp = df.groupby("ProductGroup", observed=True).Revenue.sum().sort_values(ascending=False)
colours = sns.color_palette("tab20", len(grp))
squarify.plot(sizes=grp.values, label=[f"{g}\n£{v / 1e6:.1f}M" for g, v in grp.items()], color=colours, ax=ax[0],
              text_kwargs={"fontsize": 9}, ec="white", linewidth=2)
ax[0].set(title="Treemap — revenue by product group")
ax[0].axis("off")

season = df.pivot_table(index="ProductGroup", columns="Month", values="Revenue", aggfunc="sum", observed=True)
season = season.div(season.sum(axis=1), axis=0)
dendrogram(linkage(season.values, "ward"), labels=season.index.astype(str).tolist(), orientation="right", ax=ax[1],
           color_threshold=0.12)
ax[1].set(title="Dendrogram — product groups by seasonal profile", xlabel="Merge distance")
save("06_trees")

# %% [markdown]
# ## Unit 4 — graphs and networks
#
# Products are nodes; an edge means "bought together more often than chance" (from the association
# rules). Only the strongest edges are drawn to avoid a hairball.

# %%
edges = pd.read_csv(OUT / "network_edges.csv", dtype={"a": str, "b": str})
comm = pd.read_csv(OUT / "product_communities.csv", dtype={"StockCode": str}).set_index("StockCode").Community
strong = edges.nlargest(120, "lift")
G = nx.Graph()
for r in strong.itertuples():
    G.add_edge(r.a_name.title(), r.b_name.title(), weight=r.lift, c=comm.get(r.a, 0))
pos = nx.spring_layout(G, seed=11, k=0.55)
fig, ax = plt.subplots(figsize=(15, 9))
nx.draw_networkx_edges(G, pos, width=[d["weight"] / 15 for *_, d in G.edges(data=True)], alpha=0.4, ax=ax)
node_comm = {}
for r in strong.itertuples():
    node_comm[r.a_name.title()], node_comm[r.b_name.title()] = comm.get(r.a, 0), comm.get(r.b, 0)
nx.draw_networkx_nodes(G, pos, node_size=[60 + 40 * G.degree(n) for n in G], node_color=[node_comm[n] % 20 for n in G],
                       cmap="tab20", ax=ax)
nx.draw_networkx_labels(G, pos, labels={n: n[:24] for n in G if G.degree(n) >= 3}, font_size=7, ax=ax)
ax.set(title="Co-purchase network — the 120 strongest links (colour = community, width = lift)")
ax.axis("off")
save("06_network")

# %% [markdown]
# ## Unit 4 — clusters and multi-dimensional data
#
# A scatter plot shows two variables. **Parallel coordinates** and **radar charts** show all the
# dimensions of a segment profile at once.

# %%
prof = cust.assign(logF=np.log1p(cust.Frequency), logM=np.log1p(cust.Monetary))
profile = cust.groupby("Segment").agg(Recency=("Recency", "median"), Frequency=("Frequency", "median"),
                                      Monetary=("Monetary", "median"), AvgOrder=("Monetary", lambda s: (s / cust.loc[s.index, "Frequency"]).median()),
                                      Customers=("Recency", "size")).reindex(SEG_ORDER)
scaled = (profile - profile.min()) / (profile.max() - profile.min())
dims = list(profile.columns)

fig = plt.figure(figsize=(17, 5.6))
ax1 = fig.add_subplot(1, 3, 1)
for seg in SEG_ORDER:
    s = cust[cust.Segment == seg]
    ax1.scatter(s.PC1, s.PC2, s=6, alpha=0.5, color=SEG_COLOUR[seg], label=seg)
ax1.set(title="Clusters — segments in PCA space", xlabel="PC1 (value)", ylabel="PC2 (recency)")
ax1.legend(markerscale=3, fontsize=8)

ax2 = fig.add_subplot(1, 3, 2)
for seg in SEG_ORDER:
    ax2.plot(dims, scaled.loc[seg], marker="o", color=SEG_COLOUR[seg], lw=2, label=seg)
for i, d in enumerate(dims):
    ax2.axvline(i, color="grey", lw=0.8)
    ax2.text(i, 1.04, f"{profile[d].max():,.0f}", ha="center", fontsize=8)
    ax2.text(i, -0.07, f"{profile[d].min():,.0f}", ha="center", fontsize=8)
ax2.set(title="Parallel coordinates — segment medians (each axis min → max)", ylim=(-0.12, 1.1), yticks=[])

ax3 = fig.add_subplot(1, 3, 3, polar=True)
angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
for seg in SEG_ORDER:
    vals = scaled.loc[seg].tolist()
    ax3.plot(angles + angles[:1], vals + vals[:1], color=SEG_COLOUR[seg], lw=2)
    ax3.fill(angles + angles[:1], vals + vals[:1], color=SEG_COLOUR[seg], alpha=0.12)
ax3.set_xticks(angles, dims)
ax3.set_yticklabels([])
ax3.set_title("Radar chart — segment profiles")
save("06_clusters_multidim")
profile.round(0)

# %% [markdown]
# ## Unit 4 — text and metaphor
#
# **Word cloud:** word size = how often the word appears in product names, weighted by units sold.
# **Calendar heatmap:** a metaphor — the data are laid out like a wall calendar, so weekly rhythm and
# seasons are read the way we already read dates.

# %%
words = df.groupby("Description").Quantity.sum()
stop = {"OF", "AND", "SET", "PACK", "WITH", "IN", "THE", "SMALL", "LARGE", "S", "X", "TO", "FOR", "ON", "A", "ASSORTED"}
freq = {}
for name, qty in words.items():
    for w in set(name.split()):
        if w.isalpha() and len(w) > 2 and w not in stop:
            freq[w] = freq.get(w, 0) + qty
cloud = WordCloud(width=1500, height=560, background_color="white", colormap="viridis", max_words=120,
                  random_state=3).generate_from_frequencies(freq)
fig, ax = plt.subplots(figsize=(15, 5.6))
ax.imshow(cloud, interpolation="bilinear")
ax.axis("off")
ax.set_title("Word cloud — product names, weighted by units sold")
save("06_wordcloud")
print("Top words:", ", ".join(w.title() for w, _ in sorted(freq.items(), key=lambda kv: -kv[1])[:12]))

# %%
daily = df.groupby("Date").Revenue.sum()
fig, axes = plt.subplots(2, 1, figsize=(16, 5.6))
for ax, year in zip(axes, [2010, 2011]):
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    values = daily.reindex(days)
    week = ((days.dayofyear + pd.Timestamp(f"{year}-01-01").dayofweek - 1) // 7).values
    grid = np.full((7, 54), np.nan)
    grid[days.dayofweek.values, week] = values.values / 1e3
    im = ax.imshow(grid, cmap="YlGn", aspect="auto", vmin=0, vmax=np.nanpercentile(daily.values / 1e3, 98))
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], fontsize=8)
    starts = [((pd.Timestamp(f"{year}-{m:02d}-01").dayofyear + pd.Timestamp(f"{year}-01-01").dayofweek - 1) // 7) for m in range(1, 13)]
    ax.set_xticks(starts, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_title(f"{year} — daily revenue (white = no trading)", loc="left", fontsize=10)
    ax.grid(False)
    plt.colorbar(im, ax=ax, label="£ thousand", pad=0.01)
fig.suptitle("Calendar heatmap — each column is a week, each cell a day")
save("06_calendar_heatmap")

# %% [markdown]
# ## Unit 4 — misleading vs honest charts
#
# The same numbers, drawn twice. Left: how to mislead. Right: the honest version.

# %%
q = df[df.Year.isin([2010, 2011])].groupby("Year").Revenue.sum() / 1e6
seg_rev = cust.groupby("Segment").Monetary.sum().reindex(SEG_ORDER)
fig = plt.figure(figsize=(16, 9.5))

ax = fig.add_subplot(2, 2, 1)
ax.bar(q.index.astype(str), q.values, color="crimson", width=0.5)
ax.set(ylim=(q.min() - 0.03, q.max() + 0.01), title="MISLEADING — truncated axis: “2011 revenue collapses”", ylabel="Revenue (£ million)")
ax = fig.add_subplot(2, 2, 2)
ax.bar(q.index.astype(str), q.values, color=BLUE, width=0.5)
for i, v in enumerate(q.values):
    ax.text(i, v, f"£{v:.2f}M", ha="center", va="bottom")
ax.set(ylim=(0, q.max() * 1.15), title=f"HONEST — axis starts at zero: a {abs(q[2011] / q[2010] - 1):.1%} change", ylabel="Revenue (£ million)")

ax = fig.add_subplot(2, 2, 3, projection="3d")
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

start, total, H = 200.0, seg_rev.sum(), 0.25
for seg, v in seg_rev.items():  # hand-built 3-D pie, tilted so the front slice looks bigger than it is
    theta = np.radians(np.linspace(start, start + 360 * v / total, 60))
    x, y = np.cos(theta), np.sin(theta)
    top_face = [[(0, 0, H)] + [(a, b, H) for a, b in zip(x, y)]]
    wall = [[(x[i], y[i], 0), (x[i + 1], y[i + 1], 0), (x[i + 1], y[i + 1], H), (x[i], y[i], H)] for i in range(len(x) - 1)]
    ax.add_collection3d(Poly3DCollection(wall, facecolor=SEG_COLOUR[seg], edgecolor="none", alpha=1))
    ax.add_collection3d(Poly3DCollection(top_face, facecolor=SEG_COLOUR[seg], edgecolor="white", alpha=1))
    start += 360 * v / total
ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(0, 1))
ax.view_init(elev=18, azim=-70)
ax.set_box_aspect((1, 1, 0.5))
ax.set_axis_off()
ax.set_title("MISLEADING — 3-D pie, no labels: perspective distorts the slices")

ax = fig.add_subplot(2, 2, 4)
share = (seg_rev / total * 100)[::-1]
ax.barh(share.index, share.values, color=[SEG_COLOUR[s] for s in share.index])
for y, v in enumerate(share.values):
    ax.text(v, y, f" {v:.0f}%", va="center")
ax.set(title="HONEST — sorted bars with labels: share of customer revenue", xlabel="% of revenue", xlim=(0, 100))
save("06_misleading_vs_honest")

# %% [markdown]
# | Trick | Why it misleads | Fix |
# |---|---|---|
# | Truncated y-axis | bar *length* no longer matches the value, so a ~1% change looks like a collapse | start bar axes at zero |
# | 3-D pie | slices near the viewer cover more pixels; angles are distorted by perspective | flat sorted bars with value labels |
# | No labels or totals | the reader cannot check the visual impression against numbers | label directly |
#
# ## Unit 5 — maps
#
# A **choropleth** colours each country by revenue. The UK is about 85% of revenue, so a linear colour
# scale would show one dark country and a blank world; a **log scale** keeps the other markets visible.
# The interactive version is saved as `outputs/choropleth.html` and shown in the dashboard.

# %%
import plotly.express as px

ISO = {"United Kingdom": "GBR", "Ireland": "IRL", "Netherlands": "NLD", "Germany": "DEU", "France": "FRA", "Australia": "AUS",
       "Spain": "ESP", "Switzerland": "CHE", "Sweden": "SWE", "Belgium": "BEL", "Portugal": "PRT", "Channel Islands": "JEY",
       "Japan": "JPN", "Norway": "NOR", "Denmark": "DNK", "Italy": "ITA", "Finland": "FIN", "Cyprus": "CYP", "Austria": "AUT",
       "Greece": "GRC", "Hong Kong": "HKG", "Singapore": "SGP", "Israel": "ISR", "United Arab Emirates": "ARE", "Poland": "POL",
       "United States": "USA", "Iceland": "ISL", "Lithuania": "LTU", "Malta": "MLT", "Canada": "CAN", "South Africa": "ZAF",
       "Bahrain": "BHR", "Thailand": "THA", "Lebanon": "LBN", "Brazil": "BRA", "Bermuda": "BMU", "Korea": "KOR",
       "Czech Republic": "CZE", "Saudi Arabia": "SAU", "Nigeria": "NGA"}
country = df.groupby("Country", observed=True).agg(Revenue=("Revenue", "sum"), Orders=("Invoice", "nunique"),
                                                   Customers=("CustomerID", "nunique")).reset_index()
country["Country"] = country.Country.astype(str)
country["ISO3"] = country.Country.map(ISO)
country["AvgOrderValue"] = country.Revenue / country.Orders
country.to_csv(OUT / "country_summary.csv", index=False)
mapped = country.dropna(subset=["ISO3"]).assign(LogRevenue=lambda d: np.log10(d.Revenue))
choropleth = px.choropleth(mapped, locations="ISO3", color="LogRevenue", hover_name="Country",
                           hover_data={"Revenue": ":,.0f", "Orders": ":,", "ISO3": False, "LogRevenue": False},
                           color_continuous_scale="Blues", title="Revenue by country (log colour scale)")
choropleth.update_coloraxes(colorbar=dict(title="Revenue £", tickvals=[3, 4, 5, 6, 7], ticktext=["1k", "10k", "100k", "1M", "10M"]))
choropleth.write_html(OUT / "choropleth.html", include_plotlyjs="cdn")
print(f"{len(mapped)} countries mapped; not on the map: {', '.join(country[country.ISO3.isna()].Country)}")

top = country[country.Country != "United Kingdom"].nlargest(12, "Revenue")[::-1]
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.barh(top.Country, top.Revenue / 1e3, color=BLUE)
ax.set(title="Static companion to the map — revenue outside the UK (top 12)", xlabel="Revenue (£ thousand)")
save("06_country_revenue")

# %% [markdown]
# ## Unit 5 — vector field (quiver plot)
#
# Each customer active in **both** halves of the data has an RFM position in each half. The arrow field
# shows the average movement of customers starting in each region of PCA space: where arrows point left,
# customers lost value between the first and the second half.

# %%
cl = df[df.HasCustomer]
mid = cl.InvoiceDate.min() + (cl.InvoiceDate.max() - cl.InvoiceDate.min()) / 2


def rfm_at(lines, end):
    r = lines.groupby("CustomerID").agg(Recency=("InvoiceDate", lambda s: (end - s.max()).days + 1),
                                        Frequency=("Invoice", "nunique"), Monetary=("Revenue", "sum"))
    return np.log1p(r)


first, second = rfm_at(cl[cl.InvoiceDate <= mid], mid), rfm_at(cl[cl.InvoiceDate > mid], cl.InvoiceDate.max())
both = first.index.intersection(second.index)
scaler = StandardScaler().fit(pd.concat([first.loc[both], second.loc[both]]))
pca = PCA(2, random_state=42).fit(scaler.transform(pd.concat([first.loc[both], second.loc[both]])))
if pca.components_[0, 2] < 0:  # orient PC1 so that right = more value
    pca.components_[0] *= -1
A, B = pca.transform(scaler.transform(first.loc[both])), pca.transform(scaler.transform(second.loc[both]))
moves = pd.DataFrame({"CustomerID": both, "x0": A[:, 0], "y0": A[:, 1], "x1": B[:, 0], "y1": B[:, 1]})
moves.to_csv(OUT / "customer_movement.csv", index=False)

BINS = 9
gx = pd.cut(moves.x0, BINS)
gy = pd.cut(moves.y0, BINS)
field = moves.assign(dx=moves.x1 - moves.x0, dy=moves.y1 - moves.y0).groupby([gx, gy], observed=True).agg(
    x=("x0", "mean"), y=("y0", "mean"), dx=("dx", "mean"), dy=("dy", "mean"), n=("x0", "size")).query("n >= 8")
fig, ax = plt.subplots(figsize=(11, 6.4))
ax.scatter(moves.x0, moves.y0, s=4, color=GREY, alpha=0.5, label="position in the first half")
qv = ax.quiver(field.x, field.y, field.dx, field["dy"], field.dx, cmap="RdYlGn", angles="xy", scale_units="xy", scale=2,
               width=0.005, clim=(-1.5, 1.5))
plt.colorbar(qv, ax=ax, label="Change along PC1 (green = gained value)")
ax.set(title=f"Quiver plot — average movement of {len(moves):,} customers between the two halves (arrows at half length)",
       xlabel="PC1 (frequency and spend →)", ylabel="PC2")
ax.legend(loc="upper left")
save("06_quiver")
print(f"Split date {mid:%d %b %Y}. PC1 loadings: " + ", ".join(f"{n} {v:+.2f}" for n, v in zip(first.columns, pca.components_[0])))
print(f"{(moves.x1 > moves.x0).mean():.0%} of customers active in both halves moved towards higher value")

# %% [markdown]
# The field shows **regression to the mean**: the highest-value customers of the first half drift back
# (they could hardly rise further), while low-value customers who stayed active moved up.
#
# ## Unit 5 — process and simulation: a promotion what-if
#
# Take a strong rule **A → B**. Offer a discount on B to customers who buy A. Some baskets that had A
# but not B will now add B (the *uplift*), but every basket that already had both now pays less for B.
# A Monte-Carlo simulation shows when the promotion pays.

# %%
candidates = rules[(rules.antecedent_codes.str.count(r"\|") == 0) & (rules.consequent_codes.str.count(r"\|") == 0)
                   & (rules.support >= 0.02)]
rule = candidates.sort_values("confidence", ascending=False).iloc[0]
a, b = rule.antecedent_codes, rule.consequent_codes
has_a = set(df.loc[df.StockCode == a, "Invoice"])
b_lines = df[df.StockCode == b].groupby("Invoice").agg(Qty=("Quantity", "sum"), Rev=("Revenue", "sum"))
both_n = len(has_a & set(b_lines.index))
a_only_n = len(has_a) - both_n
b_with_a = b_lines.loc[b_lines.index.isin(has_a)]
avg_b_rev = b_with_a.Rev.mean()
print(f"Rule: {rule.antecedent.title()} → {rule.consequent.title()}")
print(f"support {rule.support:.1%}, confidence {rule.confidence:.0%}, lift {rule.lift:.1f}")
print(f"Baskets with A: {len(has_a):,} — already with B: {both_n:,}; without B: {a_only_n:,}. Average B revenue per basket: £{avg_b_rev:.2f}")


def simulate(discount, uplift, runs=2000, seed=0):
    """Net change in B revenue over the two years of data.
    discount: price cut on B for baskets containing A.  uplift: share of A-only baskets that now add B."""
    rng = np.random.default_rng(seed)
    new = rng.binomial(a_only_n, uplift, runs)
    spend = rng.normal(avg_b_rev, b_with_a.Rev.std() / np.sqrt(np.maximum(new, 1)), runs).clip(min=0)
    gained = new * spend * (1 - discount)
    given_away = both_n * avg_b_rev * discount
    return gained - given_away


discounts, uplifts = np.arange(0.05, 0.45, 0.05), np.arange(0.02, 0.32, 0.04)
grid = pd.DataFrame([[simulate(d, u).mean() for d in discounts] for u in uplifts],
                    index=[f"{u:.0%}" for u in uplifts], columns=[f"{d:.0%}" for d in discounts])
fig, ax = plt.subplots(1, 2, figsize=(16, 4.8))
sns.heatmap(grid.iloc[::-1] / 1e3, annot=True, fmt=".1f", cmap="RdYlGn", center=0, ax=ax[0], cbar_kws={"label": "£ thousand"})
ax[0].set(title="Expected net revenue change (£ thousand)", xlabel="Discount on B", ylabel="Uplift: A-only baskets that add B")
for d, u, colour in [(0.10, 0.10, "#1b9e77"), (0.20, 0.10, "#d95f02"), (0.20, 0.20, "#7570b3")]:
    sns.kdeplot(simulate(d, u) / 1e3, ax=ax[1], fill=True, color=colour, label=f"{d:.0%} discount, {u:.0%} uplift")
ax[1].axvline(0, color="black", lw=1)
ax[1].set(title="Distribution over 2,000 simulated runs", xlabel="Net revenue change (£ thousand)")
ax[1].legend()
save("06_whatif_simulation")
breakeven = {f"{d:.0%}": f"{both_n * d / (a_only_n * (1 - d)):.0%}" for d in [0.1, 0.2, 0.3]}
print("Break-even uplift needed at each discount:", breakeven)

# %% [markdown]
# Because confidence is already high, most baskets with A **already contain B** — a discount mostly
# gives money away to customers who would have bought anyway. Even a 10% discount needs more than half
# of the A-only baskets to add B just to break even, and at 20% no uplift is enough. A better use of a
# strong rule is **placement and bundling at full price**, not discounting.
#
# ## Unit 5 — a 3-D view (volumetric data, demo level)
#
# Volumetric data does not arise naturally in retail. This 3-D scatter of the three RFM dimensions is
# the closest honest analogue: customers as points in a volume.

# %%
fig = plt.figure(figsize=(9.5, 7))
ax = fig.add_subplot(projection="3d")
sample = cust.sample(2500, random_state=1)
for seg in SEG_ORDER:
    s = sample[sample.Segment == seg]
    ax.scatter(s.Recency, np.log10(s.Frequency), np.log10(s.Monetary), s=6, alpha=0.5, color=SEG_COLOUR[seg], label=seg)
ax.set(xlabel="Recency (days)", ylabel="log10 Frequency", zlabel="log10 Monetary", title="3-D RFM scatter (2,500 customers)")
ax.view_init(elev=22, azim=-55)
ax.legend(markerscale=3, fontsize=8, loc="upper left")
save("06_rfm_3d")

# %% [markdown]
# ## Unit 5 — collaborative visualization and evaluation
#
# - **Collaborative:** the dashboard is a web app. Deployed on Streamlit Community Cloud it has one link
#   that classmates and faculty open at the same time (steps in `README.md`).
# - **Evaluation:** `docs/usability_test.md` has the tasks and the rating form for the 5–10 classmate test.
#
# ## Business insight
#
# - **One chart, one question.** Top-N bars and direct labels made every finding in this project readable in seconds.
# - **Do not discount the strongest rules** — the simulation shows the discount is mostly given to people who would buy anyway.
# - **Watch the left-pointing arrows.** The quiver plot is an early-warning view: high-value customers
#   drifting left are the ones for a retention call.
