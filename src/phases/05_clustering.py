# %% [markdown]
# # 05 · Customer clustering
#
# **Retail Intelligence System** — Phase 6. Covers **KDD Units 4 and 5**:
#
# | Family | Method used here |
# |---|---|
# | Partitioning | k-means (baseline, elbow method) |
# | Hierarchical | agglomerative (Ward) with a dendrogram, and BIRCH |
# | Density-based | DBSCAN — also our outlier ("big spender") detector |
# | Grid-based | a simple STING-style grid of dense cells |
# | Probabilistic model-based | Gaussian mixture model, chosen by BIC |
# | High-dimensional | customer × product matrix, PCA, bi-clustering |
# | Graph / network | community detection on the product co-purchase network |
# | Evaluation | silhouette, Davies–Bouldin, elbow |

# %%
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from scipy import ndimage
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, Birch, DBSCAN, KMeans, SpectralCoclustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data").is_dir())
DATA, FIG, OUT = ROOT / "data", ROOT / "outputs" / "figures", ROOT / "outputs"
sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 30, "display.width", 200, "display.max_colwidth", 80)
SEED = 42


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


df = pd.read_parquet(DATA / "clean.parquet")
cust_lines = df[df.HasCustomer]
print(f"{cust_lines.CustomerID.nunique():,} identified customers, {len(cust_lines):,} sales lines")

# %% [markdown]
# ## 1. RFM features
#
# - **Recency** — days since the customer's last order (lower is better)
# - **Frequency** — number of orders
# - **Monetary** — total spend in £
#
# All three are right-skewed, so we take logs and then standardise (z-score) before clustering.

# %%
snapshot = df.InvoiceDate.max() + pd.Timedelta(days=1)
rfm = cust_lines.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda s: (snapshot - s.max()).days),
    Frequency=("Invoice", "nunique"),
    Monetary=("Revenue", "sum"),
    Country=("Country", lambda s: s.astype(str).mode().iat[0]))
FEATURES = ["Recency", "Frequency", "Monetary"]
X = StandardScaler().fit_transform(np.log1p(rfm[FEATURES]))

fig, ax = plt.subplots(2, 3, figsize=(14, 5.6))
for i, f in enumerate(FEATURES):
    sns.histplot(rfm[f], bins=50, ax=ax[0, i]).set(title=f"{f} (raw)")
    sns.histplot(X[:, i], bins=50, ax=ax[1, i]).set(title=f"{f} (log + z-score)")
save("05_rfm_distributions")
rfm[FEATURES].describe().round(1)

# %% [markdown]
# ## 2. How many clusters? Elbow, silhouette and Davies–Bouldin
#
# - **Elbow**: within-cluster sum of squares (inertia) against k; look for the bend.
# - **Silhouette** (−1 to 1, higher is better): how much closer a point is to its own cluster than to the next one.
# - **Davies–Bouldin** (lower is better): average similarity of each cluster to its most similar neighbour.

# %%
ks = range(2, 11)
scan = []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    scan.append({"k": k, "Inertia": km.inertia_, "Silhouette": silhouette_score(X, km.labels_),
                 "Davies-Bouldin": davies_bouldin_score(X, km.labels_)})
scan = pd.DataFrame(scan).set_index("k")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
for a, col, note in zip(ax, scan.columns, ["look for the elbow", "higher is better", "lower is better"]):
    a.plot(scan.index, scan[col], marker="o")
    a.axvline(4, color="crimson", ls="--", lw=1)
    a.set(title=f"{col} — {note}", xlabel="k")
save("05_choose_k")
scan.round(3)

# %% [markdown]
# Silhouette is highest at k = 2, but two clusters only separate "active" from "inactive" customers —
# true, and not useful. The elbow flattens after **k = 4**, and four segments are still easy to act on,
# so we use **k = 4** throughout and compare every method at that setting.

# %%
K = 4
kmeans = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit(X)
rfm["KMeans"] = kmeans.labels_

# Name the segments from their centroids so the labels survive a re-run
centres = pd.DataFrame(kmeans.cluster_centers_, columns=FEATURES)
value = centres.Frequency + centres.Monetary - centres.Recency
order = value.sort_values(ascending=False).index.tolist()
middle = sorted(order[1:3], key=lambda c: centres.Recency[c])
SEGMENT = {order[0]: "Champions", middle[0]: "Recent / promising", middle[1]: "At risk", order[3]: "Lost / one-time"}
SEG_ORDER = ["Champions", "Recent / promising", "At risk", "Lost / one-time"]
SEG_COLOUR = dict(zip(SEG_ORDER, ["#1b9e77", "#7570b3", "#d95f02", "#999999"]))
rfm["Segment"] = rfm.KMeans.map(SEGMENT)

profile = rfm.groupby("Segment").agg(Customers=("Recency", "size"), Recency=("Recency", "median"),
                                     Frequency=("Frequency", "median"), Monetary=("Monetary", "median"),
                                     Revenue=("Monetary", "sum")).reindex(SEG_ORDER)
profile["Customer share %"] = (profile.Customers / len(rfm) * 100).round(1)
profile["Revenue share %"] = (profile.Revenue / rfm.Monetary.sum() * 100).round(1)
profile.round(0)

# %% [markdown]
# ## 3. Hierarchical clustering and the dendrogram
#
# Agglomerative clustering starts with every customer as its own cluster and repeatedly merges the two
# closest. **Ward linkage** merges the pair that increases within-cluster variance the least. The
# dendrogram shows the whole merge history; cutting it at a height gives the clusters.

# %%
Z = linkage(X, method="ward")
fig, ax = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw={"width_ratios": [2, 1]})
dendrogram(Z, truncate_mode="lastp", p=40, ax=ax[0], color_threshold=Z[-(K - 1), 2], show_contracted=True,
           leaf_rotation=90, leaf_font_size=8)
ax[0].axhline(Z[-(K - 1), 2], color="crimson", ls="--", label=f"cut for {K} clusters")
ax[0].set(title="Ward dendrogram (last 40 merges; leaf labels = customers in that branch)", ylabel="Merge distance")
ax[0].legend()
ax[1].plot(range(1, 16), Z[-15:, 2][::-1], marker="o")
ax[1].set(title="Merge distance of the last 15 merges", xlabel="Number of clusters after the merge")
save("05_dendrogram")

hier = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(X)
rfm["Hierarchical"] = hier.labels_
linkages = {m: AgglomerativeClustering(n_clusters=K, linkage=m).fit(X).labels_ for m in ["ward", "complete", "average", "single"]}
pd.DataFrame({m: {"Silhouette": silhouette_score(X, l), "Largest cluster %": np.bincount(l).max() / len(l) * 100}
              for m, l in linkages.items()}).round(3)

# %% [markdown]
# Single and average linkage "chain": they put almost everyone in one cluster and peel off a few extreme
# customers. Ward gives balanced, usable clusters.
#
# ## 4. BIRCH
#
# BIRCH summarises the data in one pass into a **CF-tree** of small sub-clusters (each stored as a
# clustering feature: count, linear sum, squared sum) and then clusters those summaries. It is built for
# data too large to hold as a distance matrix.

# %%
birch = Birch(threshold=0.4, branching_factor=50, n_clusters=K).fit(X)
rfm["BIRCH"] = birch.labels_
print(f"BIRCH compressed {len(X):,} customers into {len(birch.subcluster_centers_)} CF sub-clusters, "
      f"then merged them into {K} clusters")

# %% [markdown]
# ## 5. DBSCAN — density clusters and outliers
#
# DBSCAN needs no k. A point is a **core point** if at least `min_samples` points lie within `eps`;
# clusters are connected core points; everything else is **noise**. `eps` is read off the knee of the
# sorted k-distance plot.

# %%
MIN_SAMPLES = 10
kdist = np.sort(NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X).kneighbors(X)[0][:, -1])
EPS = 0.45
dbscan = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit(X)
rfm["DBSCAN"] = dbscan.labels_
rfm["Outlier"] = rfm.DBSCAN == -1

fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].plot(kdist)
ax[0].axhline(EPS, color="crimson", ls="--", label=f"eps = {EPS}")
ax[0].set(title=f"Sorted distance to the {MIN_SAMPLES}th nearest neighbour", xlabel="Customers", ylabel="Distance")
ax[0].legend()
inl, out = rfm[~rfm.Outlier], rfm[rfm.Outlier]
ax[1].scatter(inl.Frequency, inl.Monetary, s=6, alpha=0.3, label=f"clustered ({len(inl):,})")
ax[1].scatter(out.Frequency, out.Monetary, s=22, color="crimson", label=f"noise / outliers ({len(out)})")
ax[1].set(xscale="log", yscale="log", xlabel="Frequency (orders)", ylabel="Monetary (£)", title="DBSCAN outliers")
ax[1].legend()
save("05_dbscan")

print(f"DBSCAN: {len(set(dbscan.labels_) - {-1})} cluster(s), {rfm.Outlier.sum()} outliers ({rfm.Outlier.mean():.1%})")
display(rfm.groupby("Outlier")[FEATURES].median().round(0).rename(index={False: "Clustered", True: "Outlier"}))
big = out[out.Monetary > rfm.Monetary.quantile(0.99)]
print(f"{len(big)} outliers are in the top 1% by spend; together the outliers bring "
      f"{out.Monetary.sum() / rfm.Monetary.sum():.0%} of customer revenue")
out.nlargest(8, "Monetary")[FEATURES + ["Country"]].round(0)

# %% [markdown]
# DBSCAN sees the customer base as **two dense slabs plus scattered extremes**: customers with exactly one
# order form their own slab (frequency is a whole number, so there is a gap between 1 and 2 orders), and
# everyone else is one continuous mass. That makes it a poor segmenter here but an excellent
# **outlier detector**: the noise points are the big spenders that deserve individual attention.
#
# ## 6. Grid-based clustering (a simple STING-style version)
#
# Grid methods cluster **cells, not points**: divide the space into a grid, keep the dense cells, and
# join dense cells that touch. The cost depends on the number of cells, not the number of customers.

# %%
BINS, DENSE = 7, 12
edges = [np.linspace(X[:, i].min(), X[:, i].max() + 1e-9, BINS + 1) for i in range(3)]
cell = np.stack([np.clip(np.digitize(X[:, i], edges[i]) - 1, 0, BINS - 1) for i in range(3)], axis=1)
counts = np.zeros((BINS,) * 3, int)
np.add.at(counts, tuple(cell.T), 1)
labelled, n_grid = ndimage.label(counts >= DENSE, structure=np.ones((3, 3, 3)))
grid_labels = labelled[tuple(cell.T)] - 1  # -1 = customer in a sparse cell
rfm["Grid"] = grid_labels
print(f"{BINS}³ = {BINS ** 3} cells, {(counts > 0).sum()} occupied, {(counts >= DENSE).sum()} dense (≥ {DENSE} customers)")
print(f"Dense cells join into {n_grid} cluster(s); {(grid_labels == -1).sum()} customers fall in sparse cells")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
flat = counts.sum(axis=2).T
sns.heatmap(flat, cmap="Blues", ax=ax[0], cbar_kws={"label": "customers"})
ax[0].invert_yaxis()
ax[0].set(title="Grid density: Recency × Frequency (summed over Monetary)", xlabel="Recency bin", ylabel="Frequency bin")
ax[1].scatter(X[:, 0], X[:, 1], c=np.where(grid_labels < 0, -1, grid_labels), cmap="tab10", s=6, alpha=0.5)
ax[1].set(title="Grid clusters (dark = sparse cells)", xlabel="Recency (scaled)", ylabel="Frequency (scaled)")
save("05_grid")

# %% [markdown]
# **Result:** all the dense cells touch each other, so the grid finds a single connected mass and marks
# the customers in sparse cells as outliers — the same picture DBSCAN gave, at a fraction of the cost.
# Grid methods are fast but coarse; a finer grid would split the mass but leave most cells too empty.

# %% [markdown]
# ## 7. Gaussian mixture model and BIC (probabilistic clustering)
#
# A GMM assumes the data come from a mixture of Gaussian distributions and fits them with EM. Each
# customer gets a **probability** of belonging to each cluster (soft assignment) instead of a hard label.
# The number of components is chosen by **BIC**, which rewards fit and penalises parameters (lower is better).
#
# > **Probabilistic hierarchical clustering** (a syllabus topic) uses a generative model like this one to
# > decide merges: two clusters are merged when doing so *raises* the likelihood of the data, measured by
# > `dist(C1, C2) = −log [ P(C1 ∪ C2) / (P(C1) · P(C2)) ]`. No standard Python library implements it, so it is
# > explained here in theory and the GMM below is our practical probabilistic method.

# %%
bic = []
for cov in ["spherical", "diag", "full"]:
    for k in range(1, 11):
        g = GaussianMixture(n_components=k, covariance_type=cov, n_init=3, random_state=SEED).fit(X)
        bic.append({"Covariance": cov, "k": k, "BIC": g.bic(X), "AIC": g.aic(X)})
bic = pd.DataFrame(bic)
best = bic.loc[bic.BIC.idxmin()]
gmm_best = GaussianMixture(n_components=int(best.k), covariance_type=best.Covariance, n_init=3, random_state=SEED).fit(X)
gmm = GaussianMixture(n_components=K, covariance_type="full", n_init=5, random_state=SEED).fit(X)
proba = gmm.predict_proba(X)
rfm["GMM"] = proba.argmax(axis=1)
rfm["GMM_confidence"] = proba.max(axis=1)

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
sns.lineplot(data=bic, x="k", y="BIC", hue="Covariance", marker="o", ax=ax[0])
ax[0].set(title=f"BIC by number of components (lowest: {best.Covariance}, k = {int(best.k)})")
sns.histplot(rfm.GMM_confidence, bins=40, ax=ax[1])
ax[1].set(title=f"GMM (k = {K}): probability of the assigned cluster", xlabel="Highest membership probability")
save("05_gmm_bic")
print(f"Lowest BIC: {best.Covariance} covariance with k = {int(best.k)} components")
print(f"With k = {K}: {(rfm.GMM_confidence < 0.6).mean():.0%} of customers are borderline (highest probability below 0.6)")

# %% [markdown]
# BIC keeps improving as components are added, because the log-RFM cloud is not made of clean Gaussian
# blobs — more components simply trace its shape more closely. That is a finding in itself: the segments
# are **regions of a continuum**, not naturally separated groups. For comparability we keep k = 4.

# %% [markdown]
# ## 8. Comparing the methods

# %%
def score(labels):
    mask = labels >= 0
    n = len(set(labels[mask]))
    if n < 2:
        return {"Clusters": n, "Noise": int((~mask).sum()), "Silhouette": np.nan, "Davies-Bouldin": np.nan}
    return {"Clusters": n, "Noise": int((~mask).sum()), "Silhouette": silhouette_score(X[mask], labels[mask]),
            "Davies-Bouldin": davies_bouldin_score(X[mask], labels[mask])}


METHODS = {"k-means": "KMeans", "Hierarchical (Ward)": "Hierarchical", "BIRCH": "BIRCH", "GMM": "GMM",
           "DBSCAN": "DBSCAN", "Grid": "Grid"}
comparison = pd.DataFrame({name: score(rfm[col].values) for name, col in METHODS.items()}).T
comparison["Agreement with k-means (ARI)"] = [adjusted_rand_score(rfm.KMeans, rfm[c]) for c in METHODS.values()]
comparison.to_csv(OUT / "clustering_comparison.csv")
comparison.round(3)

# %%
pca = PCA(n_components=2, random_state=SEED).fit(X)
P = pca.transform(X)
rfm["PC1"], rfm["PC2"] = P[:, 0], P[:, 1]
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
for a, (name, col) in zip(ax.ravel(), METHODS.items()):
    labels = rfm[col].values
    a.scatter(P[labels >= 0, 0], P[labels >= 0, 1], c=labels[labels >= 0], cmap="tab10", s=5, alpha=0.5)
    a.scatter(P[labels < 0, 0], P[labels < 0, 1], c="black", s=9, marker="x", label="noise")
    a.set(title=name, xlabel="PC1", ylabel="PC2")
fig.suptitle(f"All six methods in the same PCA space (PC1 + PC2 explain {pca.explained_variance_ratio_.sum():.0%} of variance)")
save("05_methods_pca")
pd.DataFrame(pca.components_, columns=FEATURES, index=["PC1", "PC2"]).round(2)

# %% [markdown]
# ## 9. The final segments

# %%
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for seg in SEG_ORDER:
    s = rfm[rfm.Segment == seg]
    ax[0].scatter(s.PC1, s.PC2, s=6, alpha=0.5, color=SEG_COLOUR[seg], label=seg)
    ax[1].scatter(s.Recency, s.Monetary, s=6, alpha=0.5, color=SEG_COLOUR[seg])
ax[0].set(title="Segments in PCA space", xlabel="PC1", ylabel="PC2")
ax[0].legend(markerscale=3)
ax[1].set(yscale="log", title="Recency vs monetary", xlabel="Recency (days)", ylabel="Monetary £")
share = profile[["Customer share %", "Revenue share %"]]
share.plot.bar(ax=ax[2], color=["#9ecae1", "#3182bd"], rot=15)
ax[2].set(title="Share of customers vs share of revenue", xlabel="")
save("05_segments")
profile.round(0)

# %% [markdown]
# ## 10. High-dimensional clustering: the customer × product matrix
#
# RFM has three dimensions. Describing customers by **what they buy** gives hundreds. In that many
# dimensions distances concentrate (every customer looks about equally far from every other), so we
# reduce with **PCA** before clustering.

# %%
active = rfm[rfm.Frequency >= 3].index
top_products = cust_lines.groupby("StockCode").CustomerID.nunique().nlargest(300).index
lines = cust_lines[cust_lines.CustomerID.isin(active) & cust_lines.StockCode.isin(top_products)]
matrix = (lines.pivot_table(index="CustomerID", columns="StockCode", values="Quantity", aggfunc="sum", fill_value=0) > 0).astype(float)
matrix = matrix[matrix.sum(axis=1) >= 5]
print(f"Customer × product matrix: {matrix.shape[0]:,} customers × {matrix.shape[1]} products, "
      f"{(matrix.values == 0).mean():.0%} zeros")

pca_hd = PCA(n_components=50, random_state=SEED).fit(matrix)
cum = np.cumsum(pca_hd.explained_variance_ratio_)
reduced = pca_hd.transform(matrix)[:, :10]
labels_raw = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit_predict(matrix)
labels_pca = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit_predict(reduced)

from scipy.spatial.distance import pdist
sample = matrix.sample(600, random_state=SEED)
d_raw, d_pca = pdist(sample.values), pdist(pca_hd.transform(sample)[:, :10])
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
ax[0].plot(range(1, 51), cum * 100, marker=".")
ax[0].set(title="PCA: cumulative variance explained", xlabel="Components", ylabel="%")
sns.kdeplot(d_raw / d_raw.mean(), ax=ax[1], label=f"{matrix.shape[1]} dimensions", fill=True)
sns.kdeplot(d_pca / d_pca.mean(), ax=ax[1], label="10 principal components", fill=True)
ax[1].set(title="Pairwise distances ÷ mean distance (narrow = everything looks equally far)", xlabel="Relative distance")
ax[1].legend()
ax[2].scatter(reduced[:, 0], reduced[:, 1], c=labels_pca, cmap="tab10", s=6, alpha=0.6)
ax[2].set(title="k-means on 10 principal components", xlabel="PC1", ylabel="PC2")
save("05_high_dimensional")
print(f"10 components explain {cum[9]:.0%} of the variance; 50 explain {cum[49]:.0%}")
print(f"Silhouette — raw {matrix.shape[1]}-D: {silhouette_score(matrix, labels_raw):.3f};  "
      f"10 principal components: {silhouette_score(reduced, labels_pca):.3f}")
print(f"Relative spread of distances (std ÷ mean) — raw: {d_raw.std() / d_raw.mean():.2f};  PCA: {d_pca.std() / d_pca.mean():.2f}")

# %% [markdown]
# ## 11. Bi-clustering
#
# Ordinary clustering groups customers using *all* products. **Bi-clustering** groups rows and columns
# at the same time, finding blocks of **customers who buy a particular set of products**. Spectral
# co-clustering reorders the matrix so those blocks appear on the diagonal.

# %%
N_BI = 5
co = SpectralCoclustering(n_clusters=N_BI, random_state=SEED).fit(matrix.values)
row_order, col_order = np.argsort(co.row_labels_), np.argsort(co.column_labels_)
names = df.drop_duplicates("StockCode").set_index("StockCode").Description

fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
ax[0].imshow(matrix.values, aspect="auto", cmap="Greys", interpolation="nearest")
ax[0].set(title="Original customer × product matrix", xlabel="Products", ylabel="Customers")
ax[1].imshow(matrix.values[row_order][:, col_order], aspect="auto", cmap="Greys", interpolation="nearest")
ax[1].set(title=f"Reordered into {N_BI} bi-clusters", xlabel="Products (grouped)", ylabel="Customers (grouped)")
for a in ax:
    a.grid(False)
save("05_biclusters")

rows = []
for b in range(N_BI):
    r, c = co.row_labels_ == b, co.column_labels_ == b
    inside = matrix.values[r][:, c].mean() if r.any() and c.any() else np.nan
    top = matrix.loc[r, matrix.columns[c]].mean().nlargest(4).index if r.any() and c.any() else []
    rows.append({"Bi-cluster": b, "Customers": int(r.sum()), "Products": int(c.sum()),
                 "Density inside %": round(inside * 100, 1), "Typical products": "; ".join(names[top].str.title())})
print(f"Overall matrix density: {matrix.values.mean():.1%}")
pd.DataFrame(rows)

# %% [markdown]
# ## 12. Community detection on the product network
#
# Clustering a **graph**: the co-purchase network from notebook 04 is split into communities — groups of
# products with many links inside the group and few outside. The Louvain method maximises **modularity**.

# %%
edges = pd.read_csv(OUT / "network_edges.csv", dtype={"a": str, "b": str})
G = nx.Graph()
for r in edges.itertuples():
    G.add_edge(r.a, r.b, weight=r.lift)
communities = sorted(nx.community.louvain_communities(G, weight="weight", seed=SEED), key=len, reverse=True)
modularity = nx.community.modularity(G, communities, weight="weight")
membership = {n: i for i, c in enumerate(communities) for n in c}
pd.DataFrame({"StockCode": list(membership), "Community": list(membership.values())}) \
  .assign(Description=lambda d: d.StockCode.map(names)).to_csv(OUT / "product_communities.csv", index=False)
print(f"{G.number_of_nodes()} products, {G.number_of_edges()} edges → {len(communities)} communities, modularity {modularity:.2f}")

degree = dict(G.degree(weight="weight"))
summary = pd.DataFrame([{
    "Community": i, "Products": len(c),
    "Main group": df[df.StockCode.isin(c)].drop_duplicates("StockCode").ProductGroup.astype(str).mode().iat[0],
    "Hub products": "; ".join(names[sorted(c, key=degree.get, reverse=True)[:3]].str.title())}
    for i, c in enumerate(communities[:10])])
display(summary)

top = [n for c in communities[:8] for n in c]
H = G.subgraph(top)
pos = nx.spring_layout(H, seed=5, k=0.4)
fig, ax = plt.subplots(figsize=(13, 8))
nx.draw_networkx_edges(H, pos, alpha=0.25, ax=ax)
nx.draw_networkx_nodes(H, pos, node_size=60, node_color=[membership[n] for n in H], cmap="tab10", ax=ax)
hubs = [max(c, key=degree.get) for c in communities[:8]]
nx.draw_networkx_labels(H, pos, labels={n: names[n][:28].title() for n in hubs}, font_size=8, ax=ax)
ax.set_title("The eight largest product communities (colour = community, label = hub product)")
ax.axis("off")
save("05_communities")

# %% [markdown]
# ## 13. Save the customer table

# %%
out_cols = FEATURES + ["Country", "Segment", "KMeans", "Hierarchical", "BIRCH", "DBSCAN", "Grid", "GMM", "GMM_confidence",
                       "Outlier", "PC1", "PC2"]
rfm[out_cols].reset_index().to_parquet(DATA / "customers.parquet", index=False)
print(f"Saved data/customers.parquet: {len(rfm):,} customers")
rfm[out_cols].head()

# %% [markdown]
# ## Business insight
#
# | Segment | Who they are | Action |
# |---|---|---|
# | **Champions** | ordered recently, order often, spend the most | account manager, early access to new lines, never discount |
# | **Recent / promising** | ordered recently but only a few times | second-order incentive within 30 days |
# | **At risk** | used to order several times, have gone quiet | win-back offer referring to what they used to buy |
# | **Lost / one-time** | one or two small orders long ago | low-cost email only; do not spend on them |
#
# - **Champions are 20% of customers and 74% of customer revenue.** Retaining them matters more than any acquisition campaign.
# - The **DBSCAN outliers** are about a hundred accounts (under 2% of customers) bringing roughly 30% of
#   customer revenue — they need named relationships, not segment-level campaigns.
# - **Bi-clusters and product communities** say the same thing from two sides: there are distinct
#   "bag buyers", "baking / cake-case buyers" and "heart and home-decor buyers". Build catalogues around those themes.
