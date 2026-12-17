# Online Retail II – Data Mining Project

**Live app:** <https://online-retail-data-mining.streamlit.app>

Customer and basket analytics for a UK online gift-ware retailer (1.07 M transactions, Dec 2009 – Dec 2011), covering **all four topics**: outlier detection, clustering, association rules and classification.

## Project structure

| File / folder | What it is |
|---|---|
| `Data_Mining_Report.pdf` | The PDF report (Sections 1–4). Rebuild it with `python make_report.py` after editing the cover details at the top of that script |
| `analysis.ipynb` | The full notebook (Parts 2–5): cleaning, visualisation, modelling, comparison, conclusions |
| `analysis.html` | The executed notebook exported to HTML (for Section 3 of the report) |
| `app.py` | Streamlit GUI for non-technical users |
| `retail_mining.py` | All data-mining logic (cleaning, features, outliers, clustering, Apriori, classifiers) shared by the notebook and the GUI |
| `retail_plots.py` | All figures (shared by the notebook and the GUI) |
| `figures/` | 35 PNG figures saved by the notebook + 4 GUI screenshots (for Section 4 of the report) |
| `results/` | Comparison tables as CSV (outliers, clustering, rules, classification, scaling effect) |
| `data/` | the dataset: `online_retail_II.csv.gz` (GitHub, 15 MB) or the original `online_retail_II.xlsx` (submission zip) |

## Dataset

**Online Retail II** – UCI Machine Learning Repository, dataset id 502, licence CC BY 4.0
<https://archive.ics.uci.edu/dataset/502/online+retail+ii>

`data/` holds either the compressed `online_retail_II.csv.gz` (in the GitHub repository) or the original
`online_retail_II.xlsx` (in the submission zip). `retail_mining.load_default()` reads whichever is present. The xlsx is
converted once to `online_retail_II.csv`, which takes about 2–3 minutes; later starts take seconds.
If `data/` is empty, download the zip from the link above and extract `online_retail_II.xlsx` into `data/`.

## How to run

```powershell
pip install -r requirements.txt
```

**GUI** (opens in the browser at http://localhost:8501):

```powershell
streamlit run app.py
```

**Notebook** (Jupyter is not in `requirements.txt` so the cloud deployment stays small):

```powershell
pip install jupyter
jupyter notebook analysis.ipynb
```

## Using the GUI

1. **Data** – keep *Default dataset* (one click) or upload your own CSV with the columns
   `Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country`
   (the Kaggle names `InvoiceNo, UnitPrice, CustomerID` are also accepted).
   A **basket file** is also accepted: one transaction per row, items separated by commas, no header
   (e.g. Kaggle *Market_Basket_Optimisation.csv*). It only lists items, so only the overview and
   **Association rules** pages run on it. A gzip-compressed `.csv.gz` works too.
2. **Analysis** – pick a page, set the parameters, press **▶ Run**:

| Page | Methods | Parameters | Output | Evaluation |
|---|---|---|---|---|
| Data overview | cleaning summary | – | cleaning log, missing values | box plots before/after, control chart |
| Outlier detection | Z-Score, Standard Deviation, IQR, Mahalanobis, Isolation Forest | threshold / k / α / contamination, features | flagged customers (CSV download) | score histogram with threshold, scatter, method comparison |
| Clustering | K-means, Hierarchical | k, scaling, features, linkage | cluster label per customer | **SSE**, silhouette, elbow curve, dendrogram |
| Association rules | Apriori | country, min_support, min_confidence, min_lift, max length | rules table | **support / confidence / lift**, top-rules chart |
| Classification | Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes | churn window, test size, scaling, decision threshold | predicted class + probability | **confusion matrix, Precision / Recall / F1 / AUC**, ROC and PR curves |

## Key results

* **Cleaning:** 1,067,371 → 1,008,894 rows (duplicates, non-product codes, impossible values and reversed order-entry mistakes removed).
* **Outliers:** Z-score on log values flags 2.1 % of customers (big wholesalers and abnormally tiny accounts). IQR over-flags 17.9 % because the data is so skewed.
* **Clustering (k = 4, log + standard RFM):** Lost / New / Lapsing / Champions. K-means SSE 4,881 and silhouette 0.36, better than hierarchical (5,888 and 0.31).
* **Apriori (France):** 38 rules, top lift 11.6 (*Alarm Clock Bakelike* green ↔ red).
* **Churn (90-day window):** AUC ≈ 0.79 (Logistic Regression and Random Forest), F1 ≈ 0.75–0.76.
