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
| `figures/` | 16 PNG figures saved by the notebook + 4 GUI screenshots (for Section 4 of the report) |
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
   `Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country`.
2. **Analysis** – pick a page, choose the method and its parameters, press **▶ Run**:

| Page | Methods | Parameters | Output table | Plots | Evaluation |
|---|---|---|---|---|---|
| Outlier detection | Z-Score, Standard Deviation, IQR | threshold / k | flagged customers | score histogram with threshold, scatter | number and share of outliers |
| Clustering | K-means, Hierarchical | k | cluster label per customer | cluster scatter, elbow curve | **SSE** |
| Association rules | Apriori | country, min_support, min_confidence | rules | top rules by lift and by confidence | **support / confidence / lift** |
| Classification | Logistic Regression, Decision Tree, KNN | test size | predicted class + probability | confusion matrix, ROC curve | **Accuracy / Precision / Recall / F1 / AUC** |

## Key results

* **Cleaning:** 1,067,371 → 1,008,894 rows (duplicates, non-product codes, impossible values and reversed order-entry mistakes removed).
* **Outliers:** Std flags 192 customers (3.3 %), IQR 1,046 (17.9 %, over-flags because the data is so skewed), Z-score on log values 120 (2.1 %: big wholesalers and abnormally tiny accounts).
* **Clustering (k = 4, log + standard RFM):** K-means SSE 4,881, lower than hierarchical (5,888).
* **Apriori (France):** 38 rules, top lift 11.6 (*Alarm Clock Bakelike* green ↔ red).
* **Churn (90-day window):** Logistic Regression has the best AUC (0.786); KNN the best recall (0.789) and F1 (0.760).
