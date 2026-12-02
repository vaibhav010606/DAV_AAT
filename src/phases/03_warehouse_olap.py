# %% [markdown]
# # 03 · Data warehouse and OLAP
#
# **Retail Intelligence System** — Phase 4. Covers **KDD Unit 2**: data warehouse, star schema,
# OLAP operations, the data cube and cube computation (full cube and iceberg cube).
#
# The clean sales table is loaded into a **star schema** in SQLite (`data/warehouse.db`):
# one fact table surrounded by four dimension tables.

# %%
from pathlib import Path
from itertools import combinations
import sqlite3
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data").is_dir())
DATA, FIG = ROOT / "data", ROOT / "outputs" / "figures"
sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 30, "display.width", 160)


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


df = pd.read_parquet(DATA / "clean.parquet")
print(f"{len(df):,} clean sales lines to load")

# %% [markdown]
# ## 1. Build the dimensions
#
# Each dimension gets a surrogate integer key. Guest sales (no customer ID) point to a single
# "Unknown" customer row with key 0, so no fact row is lost.

# %%
REGION = {
    "United Kingdom": "UK & Ireland", "Ireland": "UK & Ireland", "Channel Islands": "UK & Ireland",
    "Germany": "Western Europe", "France": "Western Europe", "Netherlands": "Western Europe", "Belgium": "Western Europe",
    "Switzerland": "Western Europe", "Austria": "Western Europe", "Spain": "Southern Europe", "Portugal": "Southern Europe",
    "Italy": "Southern Europe", "Greece": "Southern Europe", "Cyprus": "Southern Europe", "Malta": "Southern Europe",
    "Norway": "Nordics", "Sweden": "Nordics", "Denmark": "Nordics", "Finland": "Nordics", "Iceland": "Nordics",
    "Poland": "Eastern Europe", "Czech Republic": "Eastern Europe", "Lithuania": "Eastern Europe",
    "Australia": "Asia-Pacific", "Japan": "Asia-Pacific", "Singapore": "Asia-Pacific", "Hong Kong": "Asia-Pacific",
    "Korea": "Asia-Pacific", "Thailand": "Asia-Pacific",
    "United States": "Americas", "Canada": "Americas", "Brazil": "Americas", "Bermuda": "Americas", "West Indies": "Americas",
    "Israel": "Middle East & Africa", "United Arab Emirates": "Middle East & Africa", "Bahrain": "Middle East & Africa",
    "Saudi Arabia": "Middle East & Africa", "Lebanon": "Middle East & Africa", "South Africa": "Middle East & Africa",
    "Nigeria": "Middle East & Africa",
}

dim_time = pd.DataFrame({"Date": pd.date_range(df.Date.min(), df.Date.max(), freq="D")})
dim_time["TimeKey"] = dim_time.Date.dt.strftime("%Y%m%d").astype(int)
dim_time["Year"] = dim_time.Date.dt.year
dim_time["Quarter"] = "Q" + dim_time.Date.dt.quarter.astype(str)
dim_time["Month"] = dim_time.Date.dt.month
dim_time["MonthName"] = dim_time.Date.dt.strftime("%b")
dim_time["Day"] = dim_time.Date.dt.day
dim_time["DayOfWeek"] = dim_time.Date.dt.day_name()
dim_time["IsWeekend"] = (dim_time.Date.dt.dayofweek >= 5).astype(int)
dim_time["Date"] = dim_time.Date.dt.strftime("%Y-%m-%d")

dim_product = df.groupby("StockCode", as_index=False).agg(Description=("Description", "first"),
                                                          ProductGroup=("ProductGroup", "first"))
dim_product["ProductGroup"] = dim_product.ProductGroup.astype(str)
dim_product.insert(0, "ProductKey", range(1, len(dim_product) + 1))

dim_country = pd.DataFrame({"Country": sorted(df.Country.astype(str).unique())})
dim_country["Region"] = dim_country.Country.map(REGION).fillna("Other")
dim_country.insert(0, "CountryKey", range(1, len(dim_country) + 1))

known = df[df.HasCustomer].groupby("CustomerID").agg(
    HomeCountry=("Country", lambda s: s.astype(str).mode().iat[0]), FirstPurchase=("Date", "min"))
known["FirstPurchase"] = known.FirstPurchase.dt.strftime("%Y-%m-%d")
dim_customer = pd.concat([
    pd.DataFrame({"CustomerKey": [0], "CustomerID": [None], "HomeCountry": ["Unknown"], "FirstPurchase": [None]}),
    known.reset_index().assign(CustomerKey=range(1, len(known) + 1)),
], ignore_index=True)[["CustomerKey", "CustomerID", "HomeCountry", "FirstPurchase"]]

fact = pd.DataFrame({
    "Invoice": df.Invoice,
    "TimeKey": df.Date.dt.strftime("%Y%m%d").astype(int),
    "ProductKey": df.StockCode.map(dim_product.set_index("StockCode").ProductKey),
    "CustomerKey": df.CustomerID.map(dim_customer.dropna(subset=["CustomerID"]).set_index("CustomerID").CustomerKey)
                     .fillna(0).astype(int),
    "CountryKey": df.Country.astype(str).map(dim_country.set_index("Country").CountryKey),
    "Hour": df.Hour, "Quantity": df.Quantity, "UnitPrice": df.Price, "Revenue": df.Revenue.round(2),
})
{name: len(t) for name, t in [("Dim_Time", dim_time), ("Dim_Product", dim_product), ("Dim_Customer", dim_customer),
                              ("Dim_Country", dim_country), ("Fact_Sales", fact)]}

# %% [markdown]
# ## 2. Create the star schema in SQLite

# %%
DB = DATA / "warehouse.db"
DB.unlink(missing_ok=True)
con = sqlite3.connect(DB)
con.executescript("""
CREATE TABLE Dim_Time (
    TimeKey INTEGER PRIMARY KEY, Date TEXT, Year INTEGER, Quarter TEXT, Month INTEGER, MonthName TEXT,
    Day INTEGER, DayOfWeek TEXT, IsWeekend INTEGER);
CREATE TABLE Dim_Product (
    ProductKey INTEGER PRIMARY KEY, StockCode TEXT, Description TEXT, ProductGroup TEXT);
CREATE TABLE Dim_Customer (
    CustomerKey INTEGER PRIMARY KEY, CustomerID INTEGER, HomeCountry TEXT, FirstPurchase TEXT);
CREATE TABLE Dim_Country (
    CountryKey INTEGER PRIMARY KEY, Country TEXT, Region TEXT);
CREATE TABLE Fact_Sales (
    SalesKey INTEGER PRIMARY KEY AUTOINCREMENT,
    Invoice TEXT,
    TimeKey INTEGER REFERENCES Dim_Time(TimeKey),
    ProductKey INTEGER REFERENCES Dim_Product(ProductKey),
    CustomerKey INTEGER REFERENCES Dim_Customer(CustomerKey),
    CountryKey INTEGER REFERENCES Dim_Country(CountryKey),
    Hour INTEGER, Quantity INTEGER, UnitPrice REAL, Revenue REAL);
""")
for name, table in [("Dim_Time", dim_time), ("Dim_Product", dim_product), ("Dim_Customer", dim_customer),
                    ("Dim_Country", dim_country), ("Fact_Sales", fact)]:
    table.to_sql(name, con, if_exists="append", index=False, chunksize=50_000)
con.executescript("""
CREATE INDEX ix_fact_time ON Fact_Sales(TimeKey);
CREATE INDEX ix_fact_product ON Fact_Sales(ProductKey);
CREATE INDEX ix_fact_customer ON Fact_Sales(CustomerKey);
CREATE INDEX ix_fact_country ON Fact_Sales(CountryKey);
""")
con.commit()


def sql(query):
    return pd.read_sql_query(query, con)


# Integrity check: every fact row joins to all four dimensions and revenue is preserved
check = sql("""
SELECT COUNT(*) AS FactRows, ROUND(SUM(f.Revenue), 0) AS Revenue
FROM Fact_Sales f
JOIN Dim_Time t ON t.TimeKey = f.TimeKey JOIN Dim_Product p ON p.ProductKey = f.ProductKey
JOIN Dim_Customer c ON c.CustomerKey = f.CustomerKey JOIN Dim_Country k ON k.CountryKey = f.CountryKey""")
assert check.FactRows[0] == len(df), "some fact rows do not join to a dimension"
print(f"warehouse.db: {DB.stat().st_size / 1e6:.0f} MB; source revenue £{df.Revenue.sum():,.0f}")
check

# %%
# Star schema diagram
fig, ax = plt.subplots(figsize=(11, 6.2))
ax.axis("off")
boxes = {
    "Fact_Sales": (0.5, 0.5, "SalesKey (PK)\nInvoice\nTimeKey (FK)\nProductKey (FK)\nCustomerKey (FK)\nCountryKey (FK)\n"
                             "Hour\nQuantity · UnitPrice · Revenue", "#fde2c4"),
    "Dim_Time": (0.14, 0.82, "TimeKey (PK)\nDate · Year · Quarter\nMonth · MonthName · Day\nDayOfWeek · IsWeekend", "#d6e6f5"),
    "Dim_Product": (0.86, 0.82, "ProductKey (PK)\nStockCode\nDescription\nProductGroup", "#d6e6f5"),
    "Dim_Customer": (0.14, 0.16, "CustomerKey (PK)\nCustomerID\nHomeCountry\nFirstPurchase", "#d6e6f5"),
    "Dim_Country": (0.86, 0.16, "CountryKey (PK)\nCountry\nRegion", "#d6e6f5"),
}
for name, (x, y, body, colour) in boxes.items():
    if name != "Fact_Sales":
        ax.annotate("", xy=(0.5, 0.5), xytext=(x, y), arrowprops=dict(arrowstyle="-", color="grey", lw=1.5))
for name, (x, y, body, colour) in boxes.items():
    ax.text(x, y, f"{name}\n" + "─" * 22 + f"\n{body}", ha="center", va="center", fontsize=9, family="monospace",
            bbox=dict(boxstyle="round,pad=0.6", fc=colour, ec="#444"))
ax.set_title("Star schema: one fact table, four dimensions")
save("03_star_schema")

# %% [markdown]
# **Concept hierarchies** in the dimensions make roll-up and drill-down possible:
#
# - Time: `Day → Month → Quarter → Year`
# - Product: `StockCode → ProductGroup`
# - Location: `Country → Region`

# %% [markdown]
# ## 3. OLAP operations
#
# ### Roll-up — climb the time hierarchy (month → quarter → year)

# %%
rollup_month = sql("""
SELECT t.Year, t.Quarter, t.Month, ROUND(SUM(f.Revenue)) AS Revenue, COUNT(DISTINCT f.Invoice) AS Orders
FROM Fact_Sales f JOIN Dim_Time t ON t.TimeKey = f.TimeKey
GROUP BY t.Year, t.Quarter, t.Month ORDER BY 1, 3""")
rollup_quarter = sql("""
SELECT t.Year, t.Quarter, ROUND(SUM(f.Revenue)) AS Revenue, COUNT(DISTINCT f.Invoice) AS Orders
FROM Fact_Sales f JOIN Dim_Time t ON t.TimeKey = f.TimeKey
GROUP BY t.Year, t.Quarter ORDER BY 1, 2""")
rollup_year = sql("""
SELECT t.Year, ROUND(SUM(f.Revenue)) AS Revenue, COUNT(DISTINCT f.Invoice) AS Orders
FROM Fact_Sales f JOIN Dim_Time t ON t.TimeKey = f.TimeKey
GROUP BY t.Year ORDER BY 1""")
print(f"Month level: {len(rollup_month)} rows  →  quarter level: {len(rollup_quarter)} rows  →  year level: {len(rollup_year)} rows")
display(rollup_quarter)
rollup_year

# %% [markdown]
# ### Drill-down — from a year into its quarters, months and days
#
# 2011 → Q4 → November → the individual days of the busiest month.

# %%
drill_q = sql("""
SELECT t.Quarter, ROUND(SUM(f.Revenue)) AS Revenue FROM Fact_Sales f JOIN Dim_Time t ON t.TimeKey = f.TimeKey
WHERE t.Year = 2011 GROUP BY t.Quarter""")
drill_m = sql("""
SELECT t.MonthName, ROUND(SUM(f.Revenue)) AS Revenue FROM Fact_Sales f JOIN Dim_Time t ON t.TimeKey = f.TimeKey
WHERE t.Year = 2011 AND t.Quarter = 'Q4' GROUP BY t.Month""")
drill_d = sql("""
SELECT t.Date, t.DayOfWeek, ROUND(SUM(f.Revenue)) AS Revenue FROM Fact_Sales f JOIN Dim_Time t ON t.TimeKey = f.TimeKey
WHERE t.Year = 2011 AND t.Month = 11 GROUP BY t.Date ORDER BY t.Date""")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.4), gridspec_kw={"width_ratios": [1, 1, 2.4]})
ax[0].bar(drill_q.Quarter, drill_q.Revenue / 1e3)
ax[0].set(title="2011 by quarter", ylabel="£ thousand")
ax[1].bar(drill_m.MonthName, drill_m.Revenue / 1e3)
ax[1].set(title="→ Q4 2011 by month (Dec ends on the 9th)")
ax[2].bar(pd.to_datetime(drill_d.Date).dt.day, drill_d.Revenue / 1e3)
ax[2].set(title="→ November 2011 by day", xlabel="Day of month")
save("03_drill_down")
drill_d.nlargest(5, "Revenue")

# %% [markdown]
# ### Slice — fix one dimension to a single value
#
# `Country = 'Germany'`: the cube loses a dimension and becomes a Time × Product table.

# %%
slice_de = sql("""
SELECT p.ProductGroup, t.Year, ROUND(SUM(f.Revenue)) AS Revenue
FROM Fact_Sales f JOIN Dim_Time t ON t.TimeKey = f.TimeKey JOIN Dim_Product p ON p.ProductKey = f.ProductKey
JOIN Dim_Country k ON k.CountryKey = f.CountryKey
WHERE k.Country = 'Germany' GROUP BY p.ProductGroup, t.Year""")
slice_de.pivot(index="ProductGroup", columns="Year", values="Revenue").fillna(0).astype(int) \
        .sort_values(2011, ascending=False)

# %% [markdown]
# ### Dice — pick a sub-cube with conditions on several dimensions
#
# Year 2011 **and** three continental countries **and** three product groups.

# %%
dice = sql("""
SELECT k.Country, p.ProductGroup, t.Quarter, ROUND(SUM(f.Revenue)) AS Revenue
FROM Fact_Sales f JOIN Dim_Time t ON t.TimeKey = f.TimeKey JOIN Dim_Product p ON p.ProductKey = f.ProductKey
JOIN Dim_Country k ON k.CountryKey = f.CountryKey
WHERE t.Year = 2011 AND k.Country IN ('Germany', 'France', 'Netherlands')
  AND p.ProductGroup IN ('Kitchen & Dining', 'Bags & Luggage', 'Christmas & Seasonal')
GROUP BY k.Country, p.ProductGroup, t.Quarter""")
dice.pivot_table(index=["Country", "ProductGroup"], columns="Quarter", values="Revenue", fill_value=0).astype(int)

# %% [markdown]
# ### Pivot (rotate) — swap the axes of the same result
#
# The same Product × Quarter numbers, shown first with groups as rows, then rotated.

# %%
pq = sql("""
SELECT p.ProductGroup, t.Quarter, ROUND(SUM(f.Revenue) / 1000) AS RevenueK
FROM Fact_Sales f JOIN Dim_Time t ON t.TimeKey = f.TimeKey JOIN Dim_Product p ON p.ProductKey = f.ProductKey
WHERE t.Year = 2011 GROUP BY p.ProductGroup, t.Quarter""")
view1 = pq.pivot(index="ProductGroup", columns="Quarter", values="RevenueK").astype(int)
display(view1)
view1.T

# %% [markdown]
# ## 4. The data cube: Time × Product × Country
#
# With three dimensions (Year, ProductGroup, Country) there are **2³ = 8 cuboids**, from the base cuboid
# (all three dimensions) up to the apex cuboid (the grand total). SQLite has no `CUBE` operator, so we
# compute each group-by ourselves — this *is* full cube materialisation.

# %%
base = sql("""
SELECT t.Year, p.ProductGroup, k.Country, SUM(f.Revenue) AS Revenue, SUM(f.Quantity) AS Quantity,
       COUNT(*) AS Lines
FROM Fact_Sales f JOIN Dim_Time t ON t.TimeKey = f.TimeKey JOIN Dim_Product p ON p.ProductKey = f.ProductKey
JOIN Dim_Country k ON k.CountryKey = f.CountryKey
GROUP BY t.Year, p.ProductGroup, k.Country""")

DIMS = ["Year", "ProductGroup", "Country"]
cuboids = {}
for n in range(len(DIMS), -1, -1):
    for dims in combinations(DIMS, n):
        if dims:
            cuboids[dims] = base.groupby(list(dims), as_index=False)[["Revenue", "Quantity", "Lines"]].sum()
        else:
            cuboids[dims] = base[["Revenue", "Quantity", "Lines"]].sum().to_frame().T

lattice = pd.DataFrame([
    {"Cuboid": "(" + ", ".join(d) + ")" if d else "() apex", "Dimensions": len(d), "Cells": len(c),
     "Total revenue": round(c.Revenue.sum())} for d, c in cuboids.items()])
print(f"{len(cuboids)} cuboids, {lattice.Cells.sum():,} cells in the full cube")
lattice

# %%
# Lattice of cuboids
level_x = {3: [0.5], 2: [0.2, 0.5, 0.8], 1: [0.2, 0.5, 0.8], 0: [0.5]}
pos, seen = {}, {3: 0, 2: 0, 1: 0, 0: 0}
for dims in cuboids:
    n = len(dims)
    pos[dims] = (level_x[n][seen[n]], n)
    seen[n] += 1
fig, ax = plt.subplots(figsize=(10, 5))
for a in cuboids:
    for b in cuboids:
        if len(a) == len(b) + 1 and set(b) <= set(a):
            ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color="grey", lw=1)
for dims, (x, y) in pos.items():
    label = (", ".join(dims) if dims else "ALL (apex)") + f"\n{len(cuboids[dims]):,} cells"
    ax.text(x, y, label, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.4", fc="#d6e6f5", ec="#444"))
ax.set(xlim=(0, 1), ylim=(-0.4, 3.4), title="Lattice of cuboids — roll-up goes down, drill-down goes up")
ax.set_yticks([0, 1, 2, 3], ["0-D (apex)", "1-D", "2-D", "3-D (base)"])
ax.set_xticks([])
ax.grid(False)
save("03_cuboid_lattice")

# %%
# One 2-D cuboid in full: Year × ProductGroup
cuboids[("Year", "ProductGroup")].pivot(index="ProductGroup", columns="Year", values="Revenue").fillna(0).round(0).astype(int)

# %% [markdown]
# ## 5. Iceberg cube
#
# Most cells of the base cuboid are tiny (one country, one group, one year, a few pounds). An **iceberg
# cube** keeps only the cells above a minimum threshold — the visible "tip" — which is far cheaper to
# store and is all that a manager needs. Threshold here: **revenue ≥ £10,000**, done in SQL with `HAVING`.

# %%
THRESHOLD = 10_000
iceberg = sql(f"""
SELECT t.Year, p.ProductGroup, k.Country, ROUND(SUM(f.Revenue)) AS Revenue, COUNT(*) AS Lines
FROM Fact_Sales f JOIN Dim_Time t ON t.TimeKey = f.TimeKey JOIN Dim_Product p ON p.ProductKey = f.ProductKey
JOIN Dim_Country k ON k.CountryKey = f.CountryKey
GROUP BY t.Year, p.ProductGroup, k.Country
HAVING SUM(f.Revenue) >= {THRESHOLD}
ORDER BY Revenue DESC""")
kept, total = len(iceberg), len(base)
print(f"Base cuboid: {total:,} cells. Iceberg (revenue ≥ £{THRESHOLD:,}): {kept} cells = {kept / total:.0%} of the cells, "
      f"holding {iceberg.Revenue.sum() / base.Revenue.sum():.1%} of the revenue")

sizes = pd.DataFrame([{"Threshold £": t, "Cells kept": int((base.Revenue >= t).sum()),
                       "Revenue kept %": round(base.Revenue[base.Revenue >= t].sum() / base.Revenue.sum() * 100, 1)}
                      for t in [0, 1_000, 5_000, 10_000, 50_000, 100_000]])
display(sizes)
iceberg[iceberg.Country != "United Kingdom"].head(10)

# %%
fig, ax = plt.subplots(figsize=(9, 3.4))
ordered = np.sort(base.Revenue.values)[::-1]
ax.plot(range(1, len(ordered) + 1), ordered, color=sns.color_palette()[0])
ax.axhline(THRESHOLD, color="crimson", ls="--", label=f"iceberg threshold £{THRESHOLD:,}")
ax.fill_between(range(1, kept + 1), ordered[:kept], THRESHOLD, alpha=0.25)
ax.set(yscale="log", xlabel="Cells of the base cuboid, largest first", ylabel="Revenue £ (log)",
       title="The iceberg: only the cells above the line are materialised")
ax.legend()
save("03_iceberg")
con.close()

# %% [markdown]
# ## Business insight
#
# - The iceberg cube shows that **11% of the (year, group, country) cells hold 95% of revenue** —
#   reporting can be built on those cells alone, and everything below the line can be grouped as "long tail".
# - Outside the UK, the largest cells are **Kitchen & Dining in Ireland, the Netherlands and Germany** —
#   that is the export line worth a dedicated catalogue.
# - Drill-down pins the peak to **individual weekdays in November**: capacity planning needs a daily, not monthly, view.
