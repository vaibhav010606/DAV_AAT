# %% [markdown]
# # 04 · Pattern mining
#
# **Retail Intelligence System** — Phase 5. Covers **KDD Unit 3**: frequent itemsets (FP-Growth),
# association rules (support, confidence, lift), closed and maximal itemsets, constraint-based mining,
# multi-level patterns, sequential patterns (PrefixSpan) and a simplified frequent-subgraph search.
#
# Each **invoice is a basket**; each **stock code is an item**.

# %%
from pathlib import Path
from itertools import combinations
from collections import Counter
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from mlxtend.frequent_patterns import fpgrowth, association_rules
from prefixspan import PrefixSpan

warnings.filterwarnings("ignore")
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data").is_dir())
DATA, FIG, OUT = ROOT / "data", ROOT / "outputs" / "figures", ROOT / "outputs"
sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 30, "display.width", 200, "display.max_colwidth", 70)


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


df = pd.read_parquet(DATA / "clean.parquet")
NAME = df.drop_duplicates("StockCode").set_index("StockCode").Description.to_dict()
GROUP = df.drop_duplicates("StockCode").set_index("StockCode").ProductGroup.astype(str).to_dict()
PRICE = df.groupby("StockCode").Price.median().to_dict()
N = df.Invoice.nunique()
sizes = df.groupby("Invoice").StockCode.nunique()
print(f"{N:,} baskets, {df.StockCode.nunique():,} items; median basket {sizes.median():.0f} items, mean {sizes.mean():.1f}")


def names(itemset):
    return " + ".join(sorted(NAME.get(i, i) for i in itemset))


def basket_matrix(lines, min_support, key="StockCode"):
    """One-hot basket × item matrix. Items below min_support can never be in a frequent itemset
    (Apriori property), so dropping them first changes nothing and saves memory."""
    n = lines.Invoice.nunique()
    counts = lines.groupby(key, observed=True).Invoice.nunique()
    frequent = counts[counts >= min_support * n].index
    pairs = lines[lines[key].isin(frequent)].drop_duplicates(["Invoice", key])
    matrix = pd.crosstab(pairs.Invoice, pairs[key].astype(str)).astype(bool)
    return matrix.reindex(lines.Invoice.unique(), fill_value=False)


# %% [markdown]
# ## 1. Frequent itemsets with FP-Growth
#
# FP-Growth compresses all baskets into a prefix tree (the FP-tree) and mines it without generating
# candidates, so it needs only two passes over the data — much faster than Apriori on a million rows.
#
# **Minimum support = 1%** (an itemset must appear in at least 395 baskets).

# %%
MIN_SUPPORT = 0.01
baskets = basket_matrix(df, MIN_SUPPORT)
itemsets = fpgrowth(baskets, min_support=MIN_SUPPORT, use_colnames=True)
itemsets["length"] = itemsets.itemsets.map(len)
itemsets["count"] = (itemsets.support * N).round().astype(int)
itemsets["items"] = itemsets.itemsets.map(names)
print(f"Basket matrix {baskets.shape[0]:,} × {baskets.shape[1]} items → {len(itemsets):,} frequent itemsets")
display(itemsets.length.value_counts().sort_index().rename("itemsets").to_frame().T)
itemsets[itemsets.length >= 2].nlargest(10, "support")[["items", "support", "count", "length"]].round(4)

# %% [markdown]
# ## 2. Association rules
#
# For a rule **A → B**:
#
# - **support** = share of all baskets containing A and B
# - **confidence** = P(B | A) — of the baskets with A, how many also have B
# - **lift** = confidence ÷ P(B) — how many times more likely B is when A is present (1 = independent)
#
# We keep rules with confidence ≥ 30% and lift > 1.

# %%
rules = association_rules(itemsets[["support", "itemsets"]], metric="confidence", min_threshold=0.30)
rules = rules[rules.lift > 1].copy()
rules["antecedent"] = rules.antecedents.map(names)
rules["consequent"] = rules.consequents.map(names)
rules["antecedent_codes"] = rules.antecedents.map(lambda s: "|".join(sorted(s)))
rules["consequent_codes"] = rules.consequents.map(lambda s: "|".join(sorted(s)))
rules["count"] = (rules.support * N).round().astype(int)
cols = ["antecedent", "consequent", "support", "confidence", "lift", "leverage", "conviction", "count"]
rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
rules[cols + ["antecedent_codes", "consequent_codes", "antecedent support", "consequent support"]] \
    .to_csv(OUT / "rules.csv", index=False)
print(f"{len(rules):,} rules; lift from {rules.lift.min():.1f} to {rules.lift.max():.1f}")
rules[cols].head(12).round(3)

# %%
# The strongest rules among everyday, high-volume products (support ≥ 2%)
rules[rules.support >= 0.02][cols].sort_values("confidence", ascending=False).head(10).round(3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
sc = ax[0].scatter(rules.support * 100, rules.confidence * 100, c=rules.lift, cmap="viridis", s=14, alpha=0.7)
plt.colorbar(sc, ax=ax[0], label="lift")
ax[0].set(xlabel="Support (% of baskets)", ylabel="Confidence (%)", title=f"{len(rules):,} association rules")
sns.histplot(rules.lift, bins=40, ax=ax[1])
ax[1].set(title="Distribution of lift", xlabel="Lift")
save("04_rules_scatter")

# %% [markdown]
# ## 3. Closed and maximal itemsets
#
# The full list of frequent itemsets is redundant: every subset of a frequent itemset is also frequent.
#
# - **Closed** itemset: no superset has the *same* support. Closed sets lose no information — every
#   frequent itemset and its support can be recovered from them.
# - **Maximal** itemset: no superset is frequent at all. The most compact summary, but supports of
#   subsets are lost.
#
# `maximal ⊆ closed ⊆ frequent`. It is enough to compare each itemset with the frequent itemsets one
# item larger.

# %%
support = dict(zip(itemsets.itemsets, itemsets["count"]))
has_frequent_superset, has_equal_superset = set(), set()
for itemset, count in support.items():
    if len(itemset) < 2:
        continue
    for sub in combinations(itemset, len(itemset) - 1):
        sub = frozenset(sub)
        has_frequent_superset.add(sub)
        if support[sub] == count:
            has_equal_superset.add(sub)

itemsets["closed"] = ~itemsets.itemsets.isin(has_equal_superset)
itemsets["maximal"] = ~itemsets.itemsets.isin(has_frequent_superset)
compact = pd.DataFrame({
    "Frequent": itemsets.groupby("length").size(),
    "Closed": itemsets[itemsets.closed].groupby("length").size(),
    "Maximal": itemsets[itemsets.maximal].groupby("length").size(),
}).fillna(0).astype(int)
compact.loc["Total"] = compact.sum()
display(compact)
print("Largest maximal itemsets:")
itemsets[itemsets.maximal].sort_values(["length", "support"], ascending=False)[["items", "support", "count"]].head(6).round(4)

# %% [markdown]
# Almost every frequent itemset here is closed: with 39,000 baskets it is very rare for a set and its
# superset to occur in *exactly* the same number of baskets. Maximal itemsets give the real compression.

# %% [markdown]
# ## 4. Constraint-based mining
#
# A manager rarely wants all rules. Constraints focus the search:
#
# | Constraint | Type | How it is applied |
# |---|---|---|
# | itemset **contains product X** | succinct / data constraint | mine only the baskets that contain X — a far smaller database, so a lower support threshold becomes affordable |
# | **every item costs ≥ £3** | anti-monotone (if a set fails, all supersets fail) | drop cheap items *before* mining |
# | consequent is in a chosen product group | rule constraint | filter the rules |

# %%
# (a) Item constraint, pushed into the data: baskets containing the best-selling product
target = df.groupby("StockCode").Invoice.nunique().idxmax()
target_invoices = df.loc[df.StockCode == target, "Invoice"].unique()
sub = df[df.Invoice.isin(target_invoices)]
sub_matrix = basket_matrix(sub, 0.08)
sub_sets = fpgrowth(sub_matrix, min_support=0.08, use_colnames=True)
sub_sets = sub_sets[sub_sets.itemsets.map(lambda s: target in s and len(s) >= 2)].copy()
sub_sets["bought with it"] = sub_sets.itemsets.map(lambda s: names(s - {target}))
sub_sets["share of its baskets"] = sub_sets.support
sub_sets["global support"] = sub_sets.support * len(target_invoices) / N
print(f"Target: {NAME[target]} ({target}) — in {len(target_invoices):,} baskets ({len(target_invoices) / N:.1%})")
print(f"{len(sub_sets)} itemsets contain it at ≥ 8% of its own baskets "
      f"(global support as low as {sub_sets['global support'].min():.2%} — below the 1% used above)")
sub_sets.nlargest(10, "support")[["bought with it", "share of its baskets", "global support"]].round(4)

# %%
# (b) Anti-monotone price constraint: only items with a median price of £3 or more
premium = df[df.StockCode.map(PRICE) >= 3]
premium_sets = fpgrowth(basket_matrix(premium, MIN_SUPPORT), min_support=MIN_SUPPORT, use_colnames=True)
premium_rules = association_rules(premium_sets, metric="confidence", min_threshold=0.30)
premium_rules["antecedent"] = premium_rules.antecedents.map(names)
premium_rules["consequent"] = premium_rules.consequents.map(names)
premium_rules["consequent price £"] = premium_rules.consequents.map(lambda s: np.mean([PRICE[i] for i in s]))
print(f"Items priced ≥ £3: {premium.StockCode.nunique():,} → {len(premium_sets)} frequent itemsets, {len(premium_rules)} rules")
display(premium_rules.nlargest(8, "lift")[["antecedent", "consequent", "support", "confidence", "lift", "consequent price £"]].round(3))

# (c) Rule constraint: what leads customers to a Christmas product?
xmas = rules[rules.consequent_codes.map(lambda c: all(GROUP[i] == "Christmas & Seasonal" for i in c.split("|")))]
print(f"Rules whose consequent is a Christmas & Seasonal product: {len(xmas)}")
xmas[cols].head(5).round(3)

# %% [markdown]
# ## 5. Multi-level patterns
#
# Products roll up into product groups (the concept hierarchy built in notebook 01). Patterns can be
# mined at each level:
#
# - **Level 1 — product group.** Groups are in most baskets, so a *high* support threshold is needed.
# - **Level 2 — product.** Individual products are rare, so the threshold is *reduced*.
#
# Using one threshold for both levels (**uniform support**) either drowns level 1 in trivial patterns or
# finds nothing at level 2; **reduced support** at lower levels is the standard fix.

# %%
level1 = basket_matrix(df, 0.05, key="ProductGroup")
l1_sets = fpgrowth(level1, min_support=0.25, use_colnames=True)
l1_rules = association_rules(l1_sets, metric="confidence", min_threshold=0.6)
l1_rules["antecedent"] = l1_rules.antecedents.map(lambda s: " + ".join(sorted(s)))
l1_rules["consequent"] = l1_rules.consequents.map(lambda s: " + ".join(sorted(s)))

levels = pd.DataFrame({
    "Level": ["1 — product group", "2 — product", "2 — product (uniform 25%)"],
    "Min support": ["25%", "1%", "25%"],
    "Items": [level1.shape[1], baskets.shape[1], int((baskets.mean() >= 0.25).sum())],
    "Frequent itemsets": [len(l1_sets), len(itemsets), int((itemsets.support >= 0.25).sum())],
})
display(levels)
print("Share of baskets containing each group:")
display((level1.mean().sort_values(ascending=False) * 100).round(1).rename("% of baskets").to_frame().T)
l1_rules.nlargest(8, "lift")[["antecedent", "consequent", "support", "confidence", "lift"]].round(3)

# %%
# Cross-level check: which groups do the item-level rules connect?
pair_rules = rules[(rules.antecedents.map(len) == 1) & (rules.consequents.map(len) == 1)].copy()
pair_rules["from"] = pair_rules.antecedent_codes.map(GROUP)
pair_rules["to"] = pair_rules.consequent_codes.map(GROUP)
within = (pair_rules["from"] == pair_rules["to"]).mean()
print(f"{within:.0%} of single-item rules stay inside one product group "
      f"(e.g. one colour of a design → another colour of the same design)")
cross = pd.crosstab(pair_rules["from"], pair_rules["to"])
fig, ax = plt.subplots(figsize=(8.5, 5.2))
sns.heatmap(cross, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
ax.set(title="Item-level rules rolled up to group level (antecedent → consequent)", xlabel="Consequent group",
       ylabel="Antecedent group")
save("04_multilevel_rules")

# %% [markdown]
# ## 6. Sequential patterns with PrefixSpan
#
# Association rules ignore order. A **sequential pattern** asks what a customer buys *next*.
# Each customer becomes a sequence of orders in date order; each order is represented by its
# **dominant product group** (the group with the highest revenue in that order).
#
# PrefixSpan grows patterns by projecting the database onto each frequent prefix, so it never generates
# candidates. Gaps are allowed: ⟨A, B⟩ means "A, and some time later B".

# %%
cust_lines = df[df.HasCustomer]
by_group = cust_lines.groupby(["Invoice", "ProductGroup"], observed=True).Revenue.sum().reset_index()
dominant = by_group.loc[by_group.groupby("Invoice").Revenue.idxmax(), ["Invoice", "ProductGroup"]]
order_info = cust_lines.groupby("Invoice").agg(CustomerID=("CustomerID", "first"), When=("InvoiceDate", "first"))
dominant = dominant.merge(order_info, on="Invoice").sort_values("When")
dominant["ProductGroup"] = dominant.ProductGroup.astype(str)
sequences = dominant.groupby("CustomerID").ProductGroup.agg(lambda s: tuple(s))
sequences = sequences[sequences.map(len) >= 2]
MAX_ORDERS = 15
db = [list(s[:MAX_ORDERS]) for s in sequences]
print(f"{len(db):,} customers with at least two orders; median sequence length {np.median([len(s) for s in db]):.0f} "
      f"(capped at the first {MAX_ORDERS} orders)")
print("Example:", " → ".join(db[0][:6]))

MIN_SEQ_SUPPORT = 0.05
ps = PrefixSpan(db)
ps.minlen, ps.maxlen = 1, 4
found = ps.frequent(int(MIN_SEQ_SUPPORT * len(db)))
seq_support = {tuple(p): s for s, p in found}
patterns = pd.DataFrame([{"pattern": " → ".join(p), "length": len(p), "customers": s, "support": s / len(db),
                          "seq": p} for p, s in seq_support.items()])
# Sequential rule: prefix → last item. confidence = sup(pattern) / sup(prefix)
multi = patterns[patterns.length >= 2].copy()
multi["confidence"] = multi.seq.map(lambda p: seq_support[p] / seq_support[p[:-1]])
multi["lift"] = multi.apply(lambda r: r.confidence / (seq_support[(r.seq[-1],)] / len(db)), axis=1)
multi.drop(columns="seq").to_csv(OUT / "sequences.csv", index=False)
print(f"{len(multi)} sequential patterns of length ≥ 2 at support ≥ {MIN_SEQ_SUPPORT:.0%}")
display(patterns.length.value_counts().sort_index().rename("patterns").to_frame().T)
multi.nlargest(10, "support").drop(columns="seq").round(3)

# %%
# Which next purchase is most *over*-represented? (lift > 1 means the first group raises the odds of the second)
two = multi[multi.length == 2].copy()
two["first"] = two.seq.map(lambda p: p[0])
two["then"] = two.seq.map(lambda p: p[1])
fig, ax = plt.subplots(1, 2, figsize=(16, 5.2))
sns.heatmap(two.pivot(index="first", columns="then", values="confidence") * 100, annot=True, fmt=".0f", cmap="YlGnBu",
            ax=ax[0], cbar_kws={"label": "confidence %"})
ax[0].set(title="P(later order is led by column | an earlier order was led by row)", xlabel="Then", ylabel="First")
sns.heatmap(two.pivot(index="first", columns="then", values="lift"), annot=True, fmt=".2f", cmap="RdBu_r", center=1,
            ax=ax[1], cbar_kws={"label": "lift"})
ax[1].set(title="Lift of the same sequences", xlabel="Then", ylabel="")
save("04_sequences")
two.nlargest(8, "lift")[["pattern", "customers", "support", "confidence", "lift"]].round(3)

# %% [markdown]
# ## 7. Product co-purchase network
#
# Every single-item rule becomes an edge between two products, weighted by lift. This graph is reused
# for community detection in notebook 05 and drawn interactively in the dashboard.

# %%
edges = pair_rules.assign(a=pair_rules.antecedent_codes, b=pair_rules.consequent_codes)
edges["pair"] = edges.apply(lambda r: tuple(sorted([r.a, r.b])), axis=1)
edges = edges.sort_values("lift", ascending=False).drop_duplicates("pair")
edges = edges[["a", "b", "support", "confidence", "lift"]].assign(
    a_name=edges.a.map(NAME), b_name=edges.b.map(NAME), a_group=edges.a.map(GROUP), b_group=edges.b.map(GROUP))
edges.to_csv(OUT / "network_edges.csv", index=False)

G = nx.Graph()
for r in edges.itertuples():
    G.add_edge(r.a, r.b, weight=r.lift, support=r.support)
print(f"Network: {G.number_of_nodes()} products, {G.number_of_edges()} edges, "
      f"{nx.number_connected_components(G)} connected components, density {nx.density(G):.3f}")

big = G.subgraph(max(nx.connected_components(G), key=len))
palette = dict(zip(sorted(set(GROUP.values())), sns.color_palette("tab20", 11)))
pos = nx.spring_layout(big, seed=3, k=0.35)
degree = dict(big.degree())
fig, ax = plt.subplots(figsize=(13, 8.5))
nx.draw_networkx_edges(big, pos, alpha=0.25, width=[min(d["weight"] / 8, 3) for _, _, d in big.edges(data=True)], ax=ax)
nx.draw_networkx_nodes(big, pos, node_size=[30 + 22 * degree[n] for n in big], node_color=[palette[GROUP[n]] for n in big],
                       edgecolors="white", linewidths=0.5, ax=ax)
hubs = sorted(degree, key=degree.get, reverse=True)[:12]
nx.draw_networkx_labels(big, pos, labels={n: NAME[n][:26].title() for n in hubs}, font_size=7, ax=ax)
ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=g) for g, c in palette.items()],
          fontsize=7, loc="lower left", frameon=True)
ax.set_title(f"Largest connected component of the co-purchase network ({big.number_of_nodes()} products); "
             "node size = number of partners")
ax.axis("off")
save("04_copurchase_network")

# %% [markdown]
# ## 8. Frequent subgraphs — a simplified version
#
# True frequent-subgraph mining (gSpan and similar) searches for arbitrary structures repeated across
# many graphs, and is hard to implement. **Simplification, stated openly:** we build one co-purchase
# graph per month and look for the simplest non-trivial subgraphs — **triangles** and larger **cliques** —
# that recur across months. A triangle recurring in most months is a stable three-product bundle.

# %%
# Very large baskets (100+ products, mostly bulk web orders) link everything to everything and would
# flood the monthly graphs with meaningless triangles, so they are left out of this step.
normal = df[df.Invoice.map(sizes) <= 100]
print(f"Baskets with more than 100 products left out: {(sizes > 100).sum():,} of {N:,}")
monthly_graphs = {}
for month, lines in normal.groupby("YearMonth", observed=True):
    if lines.Invoice.nunique() < 800:  # skip the partial final month
        continue
    m = basket_matrix(lines, 0.015)
    pairs = fpgrowth(m, min_support=0.015, use_colnames=True, max_len=2)
    g = nx.Graph()
    g.add_edges_from(tuple(s) for s in pairs.itemsets if len(s) == 2)
    monthly_graphs[str(month)] = g

triangle_months, clique_months = Counter(), Counter()
for month, g in monthly_graphs.items():
    for clique in nx.enumerate_all_cliques(g):  # yields cliques in order of size
        if len(clique) > 3:
            break
        if len(clique) == 3:
            triangle_months[frozenset(clique)] += 1
    for clique in nx.find_cliques(g):
        if len(clique) >= 4:
            clique_months[frozenset(clique)] += 1

n_months = len(monthly_graphs)
graph_stats = pd.DataFrame({m: {"products": g.number_of_nodes(), "edges": g.number_of_edges(),
                                "triangles": sum(nx.triangles(g).values()) // 3} for m, g in monthly_graphs.items()}).T
display(graph_stats.T)
recurring = pd.DataFrame([{"triangle": names(t), "months": c, "share of months": c / n_months}
                          for t, c in triangle_months.most_common(10)])
print(f"{n_months} monthly graphs; {len(triangle_months):,} distinct triangles; "
      f"{sum(c >= n_months / 2 for c in triangle_months.values())} recur in at least half of the months")
display(recurring.round(2))
print("Recurring cliques of 4+ products:")
pd.DataFrame([{"clique": names(c), "size": len(c), "months": k} for c, k in clique_months.most_common(5)])

# %%
fig, ax = plt.subplots(figsize=(11, 3.4))
ax.bar(graph_stats.index, graph_stats.triangles)
ax.set(title="Triangles in each monthly co-purchase graph (min pair support 1.5%)", ylabel="Triangles")
ax.tick_params(axis="x", rotation=60)
save("04_monthly_triangles")

# %% [markdown]
# ## Business insight
#
# - **Bundle colour and design variants.** The highest-lift rules link variants of one design (the same
#   teacup, lunch bag or charlotte bag in another colour). Sell them as sets and show "complete the set" at checkout.
# - **Use the constraint run for the hero product.** The best-selling product is bought with a short,
#   stable list of partners — put those next to it on the page and in the warehouse pick-face.
# - **Recurring triangles are safe permanent bundles**: they hold in most months, not just at Christmas.
# - **Sequences give the follow-up offer.** Customers come back for the *same* group: a bag-led order makes a
#   later bag-led order 2.3 times more likely than average, and candles and storage behave the same way.
#   The follow-up email should show new lines in the group the customer last bought, not a generic catalogue.
