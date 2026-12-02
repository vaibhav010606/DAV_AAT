# Retail Intelligence System

Customer segmentation, market-basket mining and an interactive sales dashboard on the Online Retail II
dataset. One mini project for **Knowledge Discovery (24AM5PEKDD)** and **Data Analysis and
Visualization (24AM5PCDAV)**.

## What is here

| File | Phase | Subject and units |
|---|---|---|
| `notebooks/01_clean.ipynb` | 1–2: business questions, data types, cleaning, features, normalisation, distances, ethics | KDD U1 · DAV U1–U2 |
| `notebooks/02_eda.ipynb` | 3: centre and spread, distributions, counts, correlation, 2- and 3-variable exploration | DAV U2 |
| `notebooks/03_warehouse_olap.ipynb` | 4: star schema in SQLite, roll-up, drill-down, slice, dice, pivot, all 8 cuboids, iceberg cube | KDD U2 |
| `notebooks/04_patterns.ipynb` | 5: FP-Growth, association rules, closed and maximal itemsets, constraints, multi-level, PrefixSpan, recurring triangles | KDD U3 |
| `notebooks/05_clustering.ipynb` | 6: RFM, k-means, hierarchical, BIRCH, DBSCAN, grid, GMM + BIC, PCA, bi-clustering, communities | KDD U4–U5 |
| `notebooks/06_visualization.ipynb` | 7: every required chart, reference model, misleading vs honest, map, quiver, what-if simulation | DAV U3–U5 |
| `app.py` | 7: the interactive dashboard | DAV U3–U5 |
| `docs/usability_test.md` | 8: tasks and rating form for the classmate test | DAV U5 |
| `outputs/figures/` | every chart as a PNG, ready for the report and slides | |

The notebooks already contain their outputs, so they can be opened and read without running anything.

## Run it

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

To rebuild everything from the raw download (about 5 minutes):

```bash
python src/convert_raw.py
```

```bash
python src/build_notebooks.py
```

`src/phases/*.py` are the notebook sources. `build_notebooks.py` runs them in order and writes the
`.ipynb` files with outputs. Edit either the source and rebuild, or the notebook directly in Jupyter
(`pip install notebook`) — but a rebuild overwrites notebook edits.

Order matters: each notebook reads what the earlier ones wrote
(`01` → `data/clean.parquet`, `03` → `data/warehouse.db`, `04` → `outputs/rules.csv` and the network,
`05` → `data/customers.parquet`, `06` → `outputs/country_summary.csv`).

## Deploy the dashboard (collaborative visualization)

1. Put this folder in a GitHub repository. `.gitignore` already leaves out the raw download and the 94 MB warehouse; the dashboard only needs `data/clean.parquet`, `data/customers.parquet` and `outputs/*.csv`.
2. On [share.streamlit.io](https://share.streamlit.io), choose **New app**, pick the repository and set the main file to `app.py`.
3. Share the link with classmates for the usability test.

## Headline results

- **Cleaning:** 1,067,371 raw rows → 1,003,026 clean sales lines (94%) in 39,476 orders.
- **Seasonality:** revenue peaks every November, at about twice a normal month.
- **Rules:** 997 association rules; the strongest link colour or design variants of one product (lift up to 51).
- **Segments:** Champions are 20% of customers and 74% of customer revenue.
- **Outliers:** DBSCAN flags 107 accounts (under 2% of customers) that bring about 31% of customer revenue.
- **Simulation:** discounting the consequent of a high-confidence rule loses money; bundle at full price instead.

## Stretch topics (say this openly in the report)

- **Probabilistic hierarchical clustering** has no standard library. It is explained in theory in notebook 05; GMM is the practical probabilistic method.
- **Frequent subgraph mining** is simplified to triangles and cliques that recur across monthly co-purchase graphs (notebook 04).
- **Volumetric data** is only touched at demo level: the quiver plot, the simulation and a 3-D RFM scatter (notebook 06).

## Still to do by hand

- Run the usability test with 5–10 classmates and fill in the results sheet.
- Write the news-media case study (a Guardian or NYT data story) for DAV Unit 4.
- Write the report (Part A: KDD, Part B: DAV) and the slides.

## Data

Online Retail II, UCI Machine Learning Repository, CC BY 4.0. Chen, D. (2019). https://doi.org/10.24432/C5CG6D
