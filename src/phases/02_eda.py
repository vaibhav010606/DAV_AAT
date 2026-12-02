# %% [markdown]
# # 02 · Exploratory data analysis
#
# **Retail Intelligence System** — Phase 3. Covers **DAV Unit 2**: measures of centre and spread,
# distributions, categorical counts, correlation, and two- and three-variable exploration.
# The findings at the end are the case study.

# %%
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data").is_dir())
DATA, FIG = ROOT / "data", ROOT / "outputs" / "figures"
sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 30, "display.width", 160)
BLUE = sns.color_palette()[0]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


df = pd.read_parquet(DATA / "clean.parquet")
orders = df.groupby("Invoice").agg(
    OrderValue=("Revenue", "sum"), Items=("Quantity", "sum"), Lines=("StockCode", "size"),
    InvoiceDate=("InvoiceDate", "first"), Country=("Country", "first"), CustomerID=("CustomerID", "first"))
print(f"{len(df):,} sales lines in {len(orders):,} orders")

# %% [markdown]
# ## 1. Centre and spread
#
# The **trimmed mean** drops the top and bottom 10% before averaging. When it sits close to the median
# and far from the mean, a few very large values are pulling the mean up.

# %%
def describe(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return pd.Series({
        "Mean": s.mean(), "Median": s.median(), "Trimmed mean (10%)": stats.trim_mean(s, 0.10),
        "Mode": s.mode().iat[0], "Std dev": s.std(), "IQR": q3 - q1, "Min": s.min(), "Max": s.max(),
        "Skewness": s.skew(), "Kurtosis": s.kurt(),
    })


summary = pd.DataFrame({
    "Quantity (per line)": describe(df.Quantity), "Price (per unit, £)": describe(df.Price),
    "Revenue (per line, £)": describe(df.Revenue), "Order value (£)": describe(orders.OrderValue),
    "Lines per order": describe(orders.Lines),
}).T.round(2)
summary

# %% [markdown]
# Every variable has **mean > trimmed mean > median** and a large positive skew: most lines are small,
# a few are huge. The median and IQR describe a typical sale better than the mean and standard deviation.

# %% [markdown]
# ## 2. Distributions (univariate)

# %%
fig, ax = plt.subplots(2, 3, figsize=(15, 7))
sns.histplot(df.Quantity.clip(upper=50), bins=50, ax=ax[0, 0], color=BLUE).set(title="Quantity per line (capped at 50)")
sns.histplot(df.Price.clip(upper=20), bins=50, ax=ax[0, 1], color=BLUE).set(title="Unit price £ (capped at 20)")
sns.histplot(orders.OrderValue, bins=60, log_scale=True, ax=ax[0, 2], color=BLUE).set(title="Order value £ (log scale)")
for a, (name, s) in zip(ax[1], {"Quantity": df.Quantity, "Price": df.Price, "Order value": orders.OrderValue}.items()):
    sns.ecdfplot(s, ax=a, color=BLUE)
    a.set(xscale="log", title=f"{name}: cumulative share (ECDF)")
    a.axhline(0.5, color="grey", lw=0.8, ls="--")
    a.axvline(s.median(), color="grey", lw=0.8, ls="--")
save("02_distributions")

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
ax[0].hist(orders.OrderValue.clip(upper=2000), bins=50, color=BLUE)
for label, value, colour in [("mean", orders.OrderValue.mean(), "crimson"), ("median", orders.OrderValue.median(), "black"),
                             ("trimmed mean", stats.trim_mean(orders.OrderValue, 0.1), "darkorange")]:
    ax[0].axvline(value, color=colour, ls="--", label=f"{label} £{value:,.0f}")
ax[0].set(title="Order value: mean vs median vs trimmed mean", xlabel="Order value £ (capped at 2,000)", ylabel="Orders")
ax[0].legend()
stats.probplot(np.log(orders.OrderValue), plot=ax[1])
ax[1].set(title="Q–Q plot of log(order value) against a normal distribution")
save("02_centre_and_normality")

# %% [markdown]
# On a log scale the order value is close to bell-shaped (the Q–Q points follow the line except in the
# tails), which is why later phases log-transform spend before clustering.

# %% [markdown]
# ## 3. Categorical counts

# %%
fig, ax = plt.subplots(2, 2, figsize=(14, 8))
c = orders.Country.value_counts()
ax[0, 0].barh(c.index[:10][::-1], c.values[:10][::-1], color=BLUE)
ax[0, 0].set(title="Orders by country (top 10, log scale)", xscale="log")
g = df.ProductGroup.value_counts()
ax[0, 1].barh(g.index[::-1].astype(str), g.values[::-1], color=BLUE)
ax[0, 1].set(title="Sales lines by product group")
d = orders.InvoiceDate.dt.day_name().value_counts().reindex(DAYS).fillna(0)
ax[1, 0].bar(d.index, d.values, color=BLUE)
ax[1, 0].set(title="Orders by weekday")
ax[1, 0].tick_params(axis="x", rotation=30)
h = orders.InvoiceDate.dt.hour.value_counts().sort_index()
ax[1, 1].bar(h.index, h.values, color=BLUE)
ax[1, 1].set(title="Orders by hour of day", xlabel="Hour")
save("02_categorical_counts")
print(f"UK share of orders: {c.iloc[0] / c.sum():.1%}; share of revenue: "
      f"{df[df.Country == 'United Kingdom'].Revenue.sum() / df.Revenue.sum():.1%}")
print(f"Saturday orders: {int(d['Saturday'])}")
pd.DataFrame({"Orders": c, "Share %": (c / c.sum() * 100).round(2)}).head(8)

# %% [markdown]
# ## 4. Correlation matrix
#
# Computed per customer. **Pearson** measures straight-line association; **Spearman** uses ranks, so it
# is not distorted by the few very large customers.

# %%
last_day = df.InvoiceDate.max()
cust = df[df.HasCustomer].groupby("CustomerID").agg(
    Orders=("Invoice", "nunique"), Items=("Quantity", "sum"), Spend=("Revenue", "sum"),
    Products=("StockCode", "nunique"), AvgPrice=("Price", "mean"),
    Recency=("InvoiceDate", lambda s: (last_day - s.max()).days),
    Tenure=("InvoiceDate", lambda s: (last_day - s.min()).days))
cust["AvgOrderValue"] = cust.Spend / cust.Orders

fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
for a, method in zip(ax, ["pearson", "spearman"]):
    sns.heatmap(cust.corr(method=method), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=a, square=True,
                cbar=False, annot_kws={"size": 9})
    a.set_title(f"{method.title()} correlation (per customer)")
save("02_correlation")

# %% [markdown]
# ## 5. Two-variable exploration

# %%
monthly = df.groupby(df.InvoiceDate.dt.to_period("M")).agg(Revenue=("Revenue", "sum"), Orders=("Invoice", "nunique"))
monthly.index = monthly.index.to_timestamp()
complete = monthly.iloc[:-1]  # December 2011 stops on the 9th

fig, ax = plt.subplots(2, 2, figsize=(15, 9))
ax[0, 0].plot(complete.index, complete.Revenue / 1e3, marker="o", color=BLUE)
ax[0, 0].set(title="Time × revenue: monthly revenue (£ thousand)", ylim=(0, None))
heat = df.pivot_table(index="DayOfWeek", columns="Hour", values="Revenue", aggfunc="sum").reindex(DAYS) / 1e3
sns.heatmap(heat, cmap="YlGnBu", ax=ax[0, 1], cbar_kws={"label": "£ thousand"})
ax[0, 1].set(title="Weekday × hour: revenue", ylabel="")
sample = cust.sample(3000, random_state=1)
ax[1, 0].scatter(sample.Orders, sample.Spend, s=8, alpha=0.4, color=BLUE)
ax[1, 0].set(xscale="log", yscale="log", xlabel="Orders", ylabel="Spend £", title="Orders × spend per customer (log–log)")
o = orders.assign(Day=orders.InvoiceDate.dt.day_name())
sns.boxplot(data=o, x="Day", y="OrderValue", order=[d for d in DAYS if d in set(o.Day)], ax=ax[1, 1], showfliers=False,
            color=BLUE)
ax[1, 1].set(title="Weekday × order value (outliers hidden)", xlabel="", ylabel="Order value £")
save("02_bivariate")

# %% [markdown]
# ## 6. Three-variable exploration

# %%
fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
mg = df.pivot_table(index="ProductGroup", columns="Month", values="Revenue", aggfunc="sum")
share = mg.div(mg.sum(axis=1), axis=0) * 100
sns.heatmap(share, annot=True, fmt=".0f", cmap="OrRd", ax=ax[0], cbar_kws={"label": "% of the group's yearly revenue"})
ax[0].set(title="Product group × month × revenue share (seasonality)", ylabel="")

country = df.groupby("Country").agg(Revenue=("Revenue", "sum"), Orders=("Invoice", "nunique"),
                                    Customers=("CustomerID", "nunique"))
country["AvgOrderValue"] = country.Revenue / country.Orders
top = country.nlargest(15, "Revenue")
ax[1].scatter(top.Orders, top.AvgOrderValue, s=np.sqrt(top.Revenue) / 3, alpha=0.55, color=BLUE, edgecolor="k")
for name, r in top.iterrows():
    ax[1].annotate(name, (r.Orders, r.AvgOrderValue), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax[1].set(xscale="log", xlabel="Orders (log scale)", ylabel="Average order value £",
          title="Country: orders × average order value × revenue (bubble size)")
save("02_trivariate")

# %%
seg = sample.assign(Size=pd.qcut(sample.Spend, 4, labels=["Low spend", "Mid-low", "Mid-high", "High spend"]))
g = sns.relplot(data=seg, x="Recency", y="Orders", hue="Size", size="AvgOrderValue", sizes=(8, 160), alpha=0.5,
                height=4.6, aspect=1.9, palette="viridis")
g.set(yscale="log", title="Recency × orders × spend band (size = average order value)")
save("02_recency_orders_spend")

# %% [markdown]
# ## 7. Univariate vs multivariate
#
# | Analysis | Example above | What it can tell us |
# |---|---|---|
# | **Univariate** | histogram of order value | shape, centre and spread of one variable |
# | **Bivariate** | monthly revenue; orders × spend | how one variable moves with another |
# | **Multivariate** | group × month × revenue; recency × orders × spend | patterns that only appear when several variables are combined — the basis for clustering in Phase 6 |

# %%
# Numbers behind the findings below
pareto = cust.Spend.sort_values(ascending=False).cumsum() / cust.Spend.sum()
peak = complete.Revenue.idxmax()
nov = complete[complete.index.month == 11].Revenue.mean()
rest = complete[~complete.index.month.isin([9, 10, 11])].Revenue.mean()
hours = df.groupby("Hour").Revenue.sum()
xmas = share.loc["Christmas & Seasonal"]
print(f"Median order £{orders.OrderValue.median():,.0f} vs mean £{orders.OrderValue.mean():,.0f}")
print(f"Top 20% of customers bring {pareto.iloc[int(len(pareto) * 0.2) - 1]:.0%} of customer revenue")
print(f"Peak month {peak:%b %Y}: £{complete.Revenue.max() / 1e3:,.0f}k; average November is {nov / rest:.1f}× an average Dec–Aug month")
print(f"{hours.loc[10:14].sum() / hours.sum():.0%} of revenue is invoiced between 10:00 and 14:59")
print(f"Christmas & Seasonal: {xmas.loc[9:11].sum():.0f}% of its revenue falls in Sep–Nov")
print(f"Customers with a single order: {(cust.Orders == 1).mean():.0%}")
print(f"Spearman(Orders, Spend) = {cust.Orders.corr(cust.Spend, method='spearman'):.2f}, "
      f"Spearman(Recency, Orders) = {cust.Recency.corr(cust.Orders, method='spearman'):.2f}")
print(country.nlargest(6, "Revenue").round(0).to_string())

# %% [markdown]
# ## Findings (case study)
#
# 1. **Sales are right-skewed.** The median order is far below the mean, so "average order value" overstates a typical sale.
# 2. **A few customers carry the business.** The top fifth of customers bring roughly three quarters of customer revenue.
# 3. **The year peaks in autumn.** Revenue climbs from September and peaks in November as trade customers stock up for Christmas.
# 4. **It is a weekday, office-hours business.** Most revenue is invoiced between 10:00 and 15:00, and there are almost no Saturday orders.
# 5. **The UK dominates by volume, not by basket size.** It places over 90% of orders, but a few export accounts (the Netherlands, Ireland, Australia) place orders two to five times the UK average.
# 6. **Frequency drives spend.** Order count and total spend are strongly correlated; recency is negatively related to both.
#
# ## Business insight
#
# - **Stock and staff for September–November**, and get seasonal lines live by late August — that is when buyers start ordering them.
# - **Protect the top 20% of customers** with account management; losing a few of them moves total revenue.
# - **Send campaigns on weekday mornings**, when customers are already placing orders.
# - **Treat the large export accounts as a separate programme** (the Netherlands, Ireland, Australia): few orders, very large baskets.
