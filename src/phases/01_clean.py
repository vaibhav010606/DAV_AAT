# %% [markdown]
# # 01 · Problem, data and cleaning
#
# **Retail Intelligence System** — Phases 1 and 2.
#
# | Subject | Syllabus covered here |
# |---|---|
# | KDD Unit 1 | KDD process, kinds of knowledge, data types, data quality, cleaning, integration, reduction, transformation, similarity and distance |
# | DAV Units 1–2 | analysis steps, structured vs unstructured, quantitative vs qualitative, error types, missing data, string manipulation, wrangling |
#
# ## Business questions
#
# 1. **What sells together?** Which products should be bundled or placed side by side? *(association rules — Phase 5)*
# 2. **Who are our customers?** Can we group them into segments that need different treatment? *(clustering — Phase 6)*
# 3. **When do people buy?** Which months, weekdays and hours carry the revenue? *(OLAP, EDA — Phases 3–4)*
# 4. **Where is the revenue?** Which countries matter outside the home market? *(OLAP, maps — Phases 4 and 7)*
# 5. **What do customers buy next?** Is there an order in which product groups are bought? *(sequential patterns — Phase 5)*
#
# ## The KDD process in this project
#
# `selection → cleaning → integration → transformation → mining → evaluation → presentation`
#
# This notebook covers the first four steps and writes `data/clean.parquet`, which every later notebook reads.

# %%
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data").is_dir())
DATA, FIG = ROOT / "data", ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 30, "display.width", 160)


def save(name):
    """Save the current figure for the report, then show it."""
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


# %% [markdown]
# ## 1. Load the raw data
#
# The UCI file has two Excel sheets (Dec 2009 – Dec 2010 and Dec 2010 – Dec 2011). `src/convert_raw.py`
# stacks them into one file — that is the **integration** step.

# %%
raw_path = DATA / "online_retail_II.parquet"
raw = pd.read_parquet(raw_path) if raw_path.exists() else pd.read_csv(
    DATA / "online_retail_II.csv.gz", dtype={"Invoice": str, "StockCode": str}, parse_dates=["InvoiceDate"])
print(f"{len(raw):,} rows × {raw.shape[1]} columns, {raw.InvoiceDate.min():%d %b %Y} to {raw.InvoiceDate.max():%d %b %Y}")
raw.head()

# %% [markdown]
# ## 2. Classify every column
#
# The dataset is **structured** (fixed rows and columns). `Description` is the one field with
# **unstructured** free text inside it. It was collected by **observation** — it is the shop's own
# transaction log, not a survey or an experiment.

# %%
column_types = pd.DataFrame(
    [
        ("Invoice", "Categorical", "Nominal", "Qualitative", "6-digit invoice number; a leading C marks a cancellation"),
        ("StockCode", "Categorical", "Nominal", "Qualitative", "Product code"),
        ("Description", "Text", "Nominal (free text)", "Qualitative", "Product name — unstructured"),
        ("Quantity", "Numeric", "Ratio (discrete)", "Quantitative", "Units per invoice line"),
        ("InvoiceDate", "Date-time", "Interval", "Quantitative", "Timestamp of the invoice"),
        ("Price", "Numeric", "Ratio (continuous)", "Quantitative", "Unit price in pounds sterling"),
        ("CustomerID", "Categorical", "Nominal", "Qualitative", "5-digit customer number (a number, but not a quantity)"),
        ("Country", "Categorical", "Nominal", "Qualitative", "Country of the customer"),
    ],
    columns=["Column", "Data type", "Measurement scale", "Quantitative / qualitative", "Meaning"],
)
column_types

# %% [markdown]
# ## 3. Data-quality audit (before cleaning)
#
# Error types we look for: **missing values**, **duplicates**, **invalid values** (negative quantity,
# zero price), **non-product rows** (postage, fees, manual adjustments) and **inconsistent text**.

# %%
is_cancel = raw.Invoice.str.startswith("C", na=False)
is_product = raw.StockCode.str.match(r"^\d{5}[A-Za-z]*$", na=False)
audit = pd.Series(
    {
        "Total rows": len(raw),
        "Exact duplicate rows": int(raw.duplicated().sum()),
        "Cancelled invoice lines (Invoice starts with C)": int(is_cancel.sum()),
        "Quantity <= 0": int((raw.Quantity <= 0).sum()),
        "Price <= 0": int((raw.Price <= 0).sum()),
        "Missing CustomerID": int(raw.CustomerID.isna().sum()),
        "Missing Description": int(raw.Description.isna().sum()),
        "Non-product stock codes (POST, DOT, M, fees ...)": int((~is_product).sum()),
    },
    name="Rows",
).to_frame()
audit["% of rows"] = (audit.Rows / len(raw) * 100).round(2)
audit

# %%
# What the non-product codes look like
raw.loc[~is_product].groupby("StockCode").agg(Rows=("Invoice", "size"), Example=("Description", "first")) \
   .sort_values("Rows", ascending=False).head(12)

# %% [markdown]
# ## 4. Cleaning
#
# Each step is applied in turn and the row count is recorded, so the report can show a before/after table.
#
# **Missing customer IDs** are a real decision. About a fifth of the rows have none (guest checkouts).
# Dropping them would throw away valid sales, so we **keep** them for product and basket analysis and
# only exclude them where a customer is required (RFM, clustering, sequences).

# %%
steps = [("Raw data", len(raw))]
df = raw.copy()

df = df.drop_duplicates()
steps.append(("Remove exact duplicates", len(df)))

df = df[~df.Invoice.str.startswith("C", na=False)]
steps.append(("Remove cancelled invoices", len(df)))

df = df[df.StockCode.str.match(r"^\d{5}[A-Za-z]*$", na=False)]
steps.append(("Remove non-product codes", len(df)))

df = df[(df.Quantity > 0) & (df.Price > 0)]
steps.append(("Remove quantity <= 0 or price <= 0", len(df)))

df = df[df.Description.notna()]
steps.append(("Remove missing descriptions", len(df)))

# %% [markdown]
# ### Outliers
#
# Revenue per line is heavily right-skewed. The 1.5 × IQR rule would flag a large share of ordinary
# wholesale lines, so we only *report* it, and remove just the extreme tail (above the 99.99th
# percentile of quantity or price) — a handful of data-entry-sized lines such as one order for 80,995 units.
# Genuine big spenders stay in; DBSCAN finds them in Phase 6.

# %%
df["Revenue"] = df.Quantity * df.Price
q1, q3 = df.Revenue.quantile([0.25, 0.75])
iqr = q3 - q1
iqr_flag = (df.Revenue < q1 - 1.5 * iqr) | (df.Revenue > q3 + 1.5 * iqr)
print(f"Revenue per line: Q1 = {q1:.2f}, Q3 = {q3:.2f}, IQR = {iqr:.2f}")
print(f"1.5 × IQR rule flags {iqr_flag.sum():,} lines ({iqr_flag.mean():.1%}) — too many to call errors")

q_cap, p_cap = df.Quantity.quantile(0.9999), df.Price.quantile(0.9999)
extreme = (df.Quantity > q_cap) | (df.Price > p_cap)
print(f"Extreme tail: Quantity > {q_cap:,.0f} or Price > {p_cap:,.2f} → {extreme.sum()} lines removed")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
sns.boxplot(x=df.Revenue, ax=ax[0], fliersize=2)
ax[0].set(title="Line revenue before removing the extreme tail", xscale="log", xlabel="Revenue (£, log scale)")
df = df[~extreme]
sns.boxplot(x=df.Revenue, ax=ax[1], fliersize=2)
ax[1].set(title="After", xscale="log", xlabel="Revenue (£, log scale)")
save("01_outliers_boxplot")
steps.append(("Remove extreme outliers (99.99th percentile)", len(df)))

# %% [markdown]
# ### Text cleaning (string manipulation)
#
# Product names come with stray spaces, mixed case and several spellings for one stock code.
# We trim, upper-case, collapse repeated spaces, and then give every stock code its single most common name.

# %%
before_names = df.Description.nunique()
df["StockCode"] = df.StockCode.str.upper().str.strip()
df["Description"] = (
    df.Description.astype(str).str.upper().str.strip()
      .str.replace(r"\s+", " ", regex=True)
      .str.replace(r"[^A-Z0-9 &'/+.-]", "", regex=True)
)
canonical = df.groupby("StockCode").Description.agg(lambda s: s.value_counts().index[0])
df["Description"] = df.StockCode.map(canonical)
df["Country"] = df.Country.str.strip().replace({"EIRE": "Ireland", "RSA": "South Africa", "USA": "United States"})
print(f"Distinct product names: {before_names:,} → {df.Description.nunique():,} "
      f"for {df.StockCode.nunique():,} stock codes")

# %% [markdown]
# ## 5. Transformation — new features
#
# - **Time features** from `InvoiceDate` (for OLAP and the time charts).
# - **ProductGroup** from keywords in the product name. This gives a two-level concept hierarchy
#   (product → group) used by the warehouse, multi-level pattern mining and the treemap.

# %%
df["CustomerID"] = df.CustomerID.astype("Int64")
df["HasCustomer"] = df.CustomerID.notna()
df["Date"] = df.InvoiceDate.dt.normalize()
df["Year"] = df.InvoiceDate.dt.year
df["Quarter"] = df.InvoiceDate.dt.quarter
df["Month"] = df.InvoiceDate.dt.month
df["YearMonth"] = df.InvoiceDate.dt.to_period("M").astype(str)
df["DayOfWeek"] = df.InvoiceDate.dt.day_name()
df["Hour"] = df.InvoiceDate.dt.hour

GROUP_KEYWORDS = {  # checked in order; first match wins
    "Christmas & Seasonal": ["CHRISTMAS", "XMAS", "SANTA", "REINDEER", "ADVENT", "EASTER", "HALLOWEEN", "BAUBLE", "WREATH"],
    "Bags & Luggage": ["BAG", "SHOPPER", "LUGGAGE", "PURSE", "WALLET", "BACKPACK"],
    "Candles & Lighting": ["CANDLE", "T-LIGHT", "LANTERN", "LIGHT", "LAMP", "INCENSE"],
    "Kitchen & Dining": ["MUG", "CUP", "TEA", "COFFEE", "PLATE", "BOWL", "JUG", "CAKE", "BAKING", "KITCHEN", "LUNCH",
                         "BOTTLE", "JAR", "TRAY", "NAPKIN", "CUTLERY", "SPOON", "APRON", "GLASS", "DISH", "EGG", "PANTRY"],
    "Stationery & Gift Wrap": ["CARD", "WRAP", "NOTEBOOK", "PENCIL", "PEN ", "PAPER", "TAPE", "STICKER", "RIBBON", "TAG",
                               "ENVELOPE", "JOURNAL", "BOOK", "CALENDAR", "ERASER", "RULER", "STAMP"],
    "Toys & Games": ["TOY", "GAME", "DOLL", "PUZZLE", "JIGSAW", "TEDDY", "SKITTLES", "BALLOON", "CHILDREN", "CHILDS",
                     "PLAYING", "DOMINO", "SPACEBOY", "DOLLY", "CRAYON", "SOLDIER"],
    "Jewellery & Accessories": ["NECKLACE", "BRACELET", "EARRING", "RING", "BEAD", "JEWEL", "BROOCH", "HAIR", "SCARF",
                                "UMBRELLA", "CHARM", "BANGLE"],
    "Storage & Boxes": ["BOX", "TIN", "BASKET", "STORAGE", "CABINET", "DRAWER", "CRATE", "HOLDER", "RACK", "HOOK", "TRINKET"],
    "Garden & Outdoor": ["GARDEN", "PLANT", "FLOWER", "WATERING", "BIRD", "PICNIC", "PARASOL", "HERB", "SEED"],
    "Home Decor": ["HEART", "DECORATION", "FRAME", "CLOCK", "CUSHION", "SIGN", "BUNTING", "MIRROR", "DOORMAT", "WALL",
                   "HANGING", "GARLAND", "DOILY", "ORNAMENT", "VINTAGE", "HOT WATER", "QUILT", "THROW", "RUG", "CURTAIN",
                   "METAL", "WOOD", "WICKER", "CERAMIC", "ZINC", "PARTY", "RETRO"],
}


def product_group(name):
    padded = f" {name} "
    for group, words in GROUP_KEYWORDS.items():
        if any(w in padded for w in words):
            return group
    return "Other"


groups = {code: product_group(name) for code, name in canonical.items()}
df["ProductGroup"] = df.StockCode.map(groups)
df.groupby("ProductGroup").agg(Products=("StockCode", "nunique"), Lines=("Invoice", "size"),
                               Revenue=("Revenue", "sum")).sort_values("Revenue", ascending=False).round(0)

# %% [markdown]
# ## 6. Before / after
#
# This table is the "data and cleaning" slide.

# %%
cleaning_log = pd.DataFrame(steps, columns=["Step", "Rows left"])
cleaning_log["Removed"] = -cleaning_log["Rows left"].diff().fillna(0).astype(int)
cleaning_log["% of raw kept"] = (cleaning_log["Rows left"] / len(raw) * 100).round(1)
cleaning_log.to_csv(ROOT / "outputs" / "cleaning_log.csv", index=False)
cleaning_log

# %%
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(cleaning_log.Step[::-1], cleaning_log["Rows left"][::-1], color=sns.color_palette()[0])
for y, v in enumerate(cleaning_log["Rows left"][::-1]):
    ax.text(v, y, f" {v:,}", va="center", fontsize=9)
ax.set(xlabel="Rows left", title="Rows surviving each cleaning step", xlim=(0, len(raw) * 1.15))
save("01_cleaning_steps")

summary = pd.DataFrame({
    "Before": [len(raw), raw.Invoice.nunique(), raw.StockCode.nunique(), raw.CustomerID.nunique(), raw.Country.nunique()],
    "After": [len(df), df.Invoice.nunique(), df.StockCode.nunique(), df.CustomerID.nunique(), df.Country.nunique()],
}, index=["Rows", "Invoices", "Products", "Customers", "Countries"])
summary

# %% [markdown]
# ## 7. Normalisation
#
# Clustering and distance measures need features on one scale. We build a small per-customer table and
# show both **min–max** scaling (to 0–1) and **z-score** standardisation. Spend and order counts are
# log-transformed first because they are strongly right-skewed.

# %%
from sklearn.preprocessing import MinMaxScaler, StandardScaler

cust = df[df.HasCustomer].groupby("CustomerID").agg(
    Orders=("Invoice", "nunique"), Items=("Quantity", "sum"), Spend=("Revenue", "sum"),
    Products=("StockCode", "nunique"), AvgPrice=("Price", "mean"))
logged = np.log1p(cust)
minmax = pd.DataFrame(MinMaxScaler().fit_transform(logged), index=cust.index, columns=cust.columns)
zscore = pd.DataFrame(StandardScaler().fit_transform(logged), index=cust.index, columns=cust.columns)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
sns.histplot(cust.Spend, bins=60, ax=ax[0]).set(title="Raw spend (£)")
sns.histplot(minmax.Spend, bins=60, ax=ax[1]).set(title="log + min–max (0 to 1)")
sns.histplot(zscore.Spend, bins=60, ax=ax[2]).set(title="log + z-score (mean 0, sd 1)")
save("01_normalisation")
pd.concat({"raw": cust.describe().T[["mean", "std", "min", "max"]],
           "min-max": minmax.describe().T[["mean", "std", "min", "max"]],
           "z-score": zscore.describe().T[["mean", "std", "min", "max"]]}, axis=1).round(2)

# %% [markdown]
# ## 8. Similarity and distance between customers
#
# Three measures, each answering a different question:
#
# | Measure | Computed on | Reads as |
# |---|---|---|
# | **Euclidean** | scaled numeric profile | how far apart two customers are in size and behaviour |
# | **Cosine** | quantity bought per product | whether two customers buy the same *mix*, regardless of volume |
# | **Jaccard** | set of products bought | how much two product sets overlap (shared ÷ combined) |
#
# Shown for the ten highest-spending customers.

# %%
from scipy.spatial.distance import pdist, squareform

top10 = cust.Spend.nlargest(10).index
sub = df[df.CustomerID.isin(top10)]
qty = sub.pivot_table(index="CustomerID", columns="StockCode", values="Quantity", aggfunc="sum", fill_value=0).loc[top10]
labels = [str(c) for c in top10]

dist = {
    "Euclidean (scaled profile)": squareform(pdist(zscore.loc[top10], "euclidean")),
    "Cosine (product quantities)": squareform(pdist(qty.values, "cosine")),
    "Jaccard (product sets)": squareform(pdist(qty.values > 0, "jaccard")),
}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for a, (title, m) in zip(ax, dist.items()):
    sns.heatmap(pd.DataFrame(m, labels, labels), annot=True, fmt=".2f", cmap="viridis_r", ax=a,
                annot_kws={"size": 7}, cbar=False)
    a.set(title=title, xlabel="", ylabel="")
save("01_customer_distances")

a, b = top10[0], top10[1]
set_a, set_b = set(qty.columns[qty.loc[a] > 0]), set(qty.columns[qty.loc[b] > 0])
print(f"Worked example, customers {a} and {b}:")
print(f"  products bought: {len(set_a)} and {len(set_b)}, shared {len(set_a & set_b)}, combined {len(set_a | set_b)}")
print(f"  Jaccard similarity = {len(set_a & set_b)}/{len(set_a | set_b)} = {len(set_a & set_b) / len(set_a | set_b):.3f}"
      f"  → distance {dist['Jaccard (product sets)'][0, 1]:.3f}")
print(f"  Cosine distance = {dist['Cosine (product quantities)'][0, 1]:.3f},  "
      f"Euclidean distance = {dist['Euclidean (scaled profile)'][0, 1]:.3f}")

# %% [markdown]
# ## 9. Save
#
# **Reduction:** we keep only the columns later phases use and store compact types.

# %%
keep = ["Invoice", "StockCode", "Description", "ProductGroup", "Quantity", "Price", "Revenue", "InvoiceDate", "Date",
        "Year", "Quarter", "Month", "YearMonth", "DayOfWeek", "Hour", "CustomerID", "HasCustomer", "Country"]
clean = df[keep].sort_values(["InvoiceDate", "Invoice"]).reset_index(drop=True)
for col in ["ProductGroup", "DayOfWeek", "Country", "YearMonth"]:
    clean[col] = clean[col].astype("category")
clean.to_parquet(DATA / "clean.parquet", index=False)
print(f"Saved data/clean.parquet: {len(clean):,} rows, {(DATA / 'clean.parquet').stat().st_size / 1e6:.1f} MB")
clean.head()

# %% [markdown]
# ## Privacy and ethics (data mining and society)
#
# - **No personal data.** Customers appear only as 5-digit numbers; there are no names, addresses or payment details.
# - **Licence.** Online Retail II is published by the UCI Machine Learning Repository under CC BY 4.0 for research use.
# - **Re-identification.** A very unusual buying history could still single out a business customer, so we
#   report segments and aggregates, never individual purchase histories.
# - **Fair use of segments.** Segments should decide *what offer to send*, not who gets worse prices or service.
# - **Bias.** 90%+ of the rows are from the UK, so patterns describe UK wholesale-style buyers and should not
#   be assumed for other markets.
#
# ## Business insight
#
# About a fifth of all sales lines have no customer ID. Those shoppers cannot be segmented or
# re-contacted — **asking guests to register at checkout** would make a large share of revenue visible to
# every customer-level analysis that follows.
