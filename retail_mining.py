"""
retail_mining.py
================
Core data-mining logic for the Online Retail II project.

The same functions are used by:
  * analysis.ipynb  - the step-by-step notebook
  * app.py          - the Streamlit GUI

Sections
--------
1. Loading
2. Cleaning & preprocessing (Part 2 of the assignment)
3. Feature engineering (customer-level table, daily time series)
4. Outlier detection: Standard Deviation, IQR, Z-Score
5. Clustering: K-means, Hierarchical
6. Association rules: Apriori
7. Classification: customer churn (Logistic Regression, Decision Tree, KNN)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42

RAW_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity",
               "InvoiceDate", "Price", "Customer ID", "Country"]

# Stock codes that are NOT products (postage, fees, manual adjustments, tests...)
NON_PRODUCT_CODES = {"POST", "DOT", "M", "C2", "C3", "D", "S", "B", "PADS",
                     "BANK CHARGES", "AMAZONFEE", "CRUK", "ADJUST", "ADJUST2",
                     "TEST001", "TEST002"}

# Inconsistent country spellings -> one standard name
COUNTRY_FIXES = {"EIRE": "Ireland", "RSA": "South Africa",
                 "Unspecified": "Unknown", "European Community": "Unknown"}

# Numeric customer features used for outliers / clustering / classification
CUSTOMER_NUMERIC = ["Recency", "Frequency", "Monetary", "Tenure",
                    "AvgOrderValue", "UniqueProducts",
                    "AvgDaysBetweenOrders", "ReturnRate"]
RFM = ["Recency", "Frequency", "Monetary"]
OUTLIER_FEATURES = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts"]


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_raw(source) -> pd.DataFrame:
    """Load the Online Retail II data from a CSV/XLSX path or an uploaded CSV file."""
    name = str(getattr(source, "name", source)).lower()
    dtypes = {"Invoice": str, "StockCode": str}
    if name.endswith(".xlsx"):
        sheets = pd.read_excel(source, sheet_name=None, dtype=dtypes)   # both years
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = pd.read_csv(source, dtype=dtypes, encoding_errors="replace")

    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"The file is missing required columns {missing}.")
    df = df[RAW_COLUMNS].copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    for col in ["Quantity", "Price", "Customer ID"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Customer ID"] = df["Customer ID"].astype("Int64")
    return df


def load_default(data_dir="data") -> pd.DataFrame:
    """Load the project dataset: the CSV (or its .gz copy) if present, otherwise
    the original UCI Excel file, which is converted to CSV once for faster reloads."""
    d = Path(data_dir)
    for name in ["online_retail_II.csv", "online_retail_II.csv.gz"]:
        if (d / name).exists():
            return load_raw(d / name)
    if (d / "online_retail_II.xlsx").exists():
        raw = load_raw(d / "online_retail_II.xlsx")   # 2-3 minutes, only the first time
        raw.to_csv(d / "online_retail_II.csv", index=False)
        return raw
    raise FileNotFoundError(f"Put online_retail_II.xlsx (UCI) or online_retail_II.csv in {d.resolve()}")


# ---------------------------------------------------------------------------
# 2. Cleaning & preprocessing
# ---------------------------------------------------------------------------
def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values per column: count and percentage."""
    n = df.isnull().sum()
    return pd.DataFrame({"missing": n, "percent": (100 * n / len(df)).round(2)})


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply every cleaning step of Part 2 and return (clean_df, cleaning_log).

    The result keeps purchases AND genuine returns (``IsReturn``) so that the
    return rate can be used as a customer feature. Rows without a Customer ID
    are kept: they are valid for basket analysis and the sales time series,
    and are only dropped when building the customer-level table."""
    log = []

    def step(name, before, after, note):
        """Record how many rows a cleaning step removed."""
        log.append({"step": name, "rows_before": len(before), "rows_after": len(after),
                    "rows_removed": len(before) - len(after), "note": note})
        return after

    df = raw.copy()

    # -- Rows we cannot use at all (unparseable date / quantity / price)
    df = step("Unparseable dates / numbers", df,
              df.dropna(subset=["InvoiceDate", "Quantity", "Price"]), "dropped")

    # -- Blank spaces & inconsistent entries
    for col in ["Invoice", "StockCode", "Country"]:
        df[col] = df[col].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].str.upper()
    df["Description"] = (df["Description"].astype("string").str.strip()
                         .str.replace(r"\s+", " ", regex=True).str.upper())
    df["Country"] = df["Country"].replace(COUNTRY_FIXES)
    step("Strip whitespace / unify case & country names", df, df,
         "e.g. 'EIRE' -> 'Ireland', descriptions upper-cased")

    # -- Missing Description: impute with the most frequent description of the
    #    same StockCode; drop the rest (they are price-0 stock adjustments)
    mode_desc = (df.dropna(subset=["Description"])
                   .groupby("StockCode")["Description"]
                   .agg(lambda s: s.value_counts().index[0]))
    df["Description"] = df["Description"].fillna(df["StockCode"].map(mode_desc))
    df = step("Missing Description", df, df.dropna(subset=["Description"]),
              "imputed from StockCode's most frequent description, rest dropped")

    # -- Duplicates
    df = step("Duplicate rows", df, df.drop_duplicates(), "drop_duplicates()")

    # -- Irrelevant records: non-product codes (postage, fees, adjustments...)
    is_service = df["StockCode"].isin(NON_PRODUCT_CODES) | df["StockCode"].str.startswith("GIFT")
    df = step("Non-product stock codes", df, df[~is_service],
              "POST, DOT, M, BANK CHARGES, AMAZONFEE, gift vouchers, tests...")

    # -- Clear data errors: price <= 0, or negative quantity on a normal invoice
    is_cancel = df["Invoice"].str.startswith("C")
    bad = (df["Price"] <= 0) | ((df["Quantity"] <= 0) & ~is_cancel)
    df = step("Impossible values", df, df[~bad],
              "price <= 0 or quantity <= 0 outside a cancellation invoice")

    # -- Order-entry mistakes: a purchase line exactly reversed later by a
    #    cancellation (same customer, product and quantity). Both lines are
    #    removed because the sale never really happened (e.g. 80,995 units).
    df = step("Purchase + exact reversal pairs", df, _drop_reversed_lines(df),
              "purchase line fully reversed by a later cancellation (net-zero sale)")

    df["IsReturn"] = df["Invoice"].str.startswith("C")
    df["Revenue"] = df["Quantity"] * df["Price"]
    df = df.sort_values("InvoiceDate").reset_index(drop=True)
    return df, pd.DataFrame(log)


def _drop_reversed_lines(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["Customer ID", "StockCode", "AbsQty"]
    d = df.assign(AbsQty=df["Quantity"].abs())
    d = d[d["Customer ID"].notna()]
    canc = d[d["Invoice"].str.startswith("C")].reset_index(names="c_idx")
    buys = d[~d["Invoice"].str.startswith("C")].reset_index(names="b_idx")
    m = canc[keys + ["c_idx", "InvoiceDate"]].merge(
        buys[keys + ["b_idx", "InvoiceDate"]], on=keys, suffixes=("_c", "_b"))
    m = m[m["InvoiceDate_b"] <= m["InvoiceDate_c"]]
    # each cancellation removes only the most recent matching purchase
    m = m.sort_values("InvoiceDate_b").groupby("c_idx").tail(1)
    m = m.drop_duplicates("b_idx")
    return df.drop(index=pd.Index(m["c_idx"]).union(pd.Index(m["b_idx"])))


def purchases(df: pd.DataFrame) -> pd.DataFrame:
    """Only real sales (no returns)."""
    return df[~df["IsReturn"]]


# ---------------------------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------------------------
def daily_revenue(df: pd.DataFrame, window: int = 30, k: float = 3.0) -> pd.DataFrame:
    """Daily sales with a rolling mean and +-k sigma control limits.

    Days outside the control limits are flagged as anomalies."""
    s = purchases(df).set_index("InvoiceDate")["Revenue"].resample("D").sum()
    s = s[s > 0]  # the shop does not trade every day (e.g. Saturdays)
    out = s.to_frame("Revenue")
    roll = s.rolling(window, min_periods=window // 2)
    out["RollingMean"] = roll.mean()
    sd = roll.std()
    out["UCL"] = out["RollingMean"] + k * sd
    out["LCL"] = (out["RollingMean"] - k * sd).clip(lower=0)
    out["Anomaly"] = (out["Revenue"] > out["UCL"]) | (out["Revenue"] < out["LCL"])
    return out


def customer_features(df: pd.DataFrame, end_date=None) -> pd.DataFrame:
    """Customer-level table (one row per customer, features in columns).

    Only transactions strictly before ``end_date`` are used, so the same
    function builds leakage-free features for the churn model."""
    d = df[df["Customer ID"].notna()]
    if end_date is None:
        end_date = d["InvoiceDate"].max() + pd.Timedelta(days=1)
    d = d[d["InvoiceDate"] < end_date]
    buy, ret = purchases(d), d[d["IsReturn"]]

    g = buy.groupby("Customer ID")
    f = pd.DataFrame({
        "LastPurchase": g["InvoiceDate"].max(),
        "FirstPurchase": g["InvoiceDate"].min(),
        "Frequency": g["Invoice"].nunique(),
        "Monetary": g["Revenue"].sum(),
        "UniqueProducts": g["StockCode"].nunique(),
        "Lines": g.size(),
        "Country": g["Country"].agg(lambda s: s.value_counts().index[0]),
    })
    f["Recency"] = (end_date - f["LastPurchase"]).dt.days
    f["Tenure"] = (end_date - f["FirstPurchase"]).dt.days
    f["AvgOrderValue"] = f["Monetary"] / f["Frequency"]
    span = (f["LastPurchase"] - f["FirstPurchase"]).dt.days
    # undefined for one-time customers -> NaN, imputed later with the median
    f["AvgDaysBetweenOrders"] = (span / (f["Frequency"] - 1)).where(f["Frequency"] > 1)
    returned = ret.groupby("Customer ID").size().reindex(f.index, fill_value=0)
    f["ReturnRate"] = (returned / f["Lines"]).clip(upper=1)
    f.index = f.index.astype(int)
    return f[CUSTOMER_NUMERIC + ["Country"]]


def impute_customer_features(feat: pd.DataFrame) -> pd.DataFrame:
    """Median imputation (SimpleImputer) - features are heavily right-skewed."""
    out = feat.copy()
    imp = SimpleImputer(strategy="median")
    out[CUSTOMER_NUMERIC] = imp.fit_transform(out[CUSTOMER_NUMERIC])
    return out


def scale(X: pd.DataFrame, standardize: bool = True, log: bool = False) -> pd.DataFrame:
    """Return a copy with optional log1p (for skewed values) and StandardScaler."""
    Z = np.log1p(X.clip(lower=0)) if log else X.copy()
    if standardize:
        Z = pd.DataFrame(StandardScaler().fit_transform(Z), index=X.index, columns=X.columns)
    return Z


# ---------------------------------------------------------------------------
# 4. Outlier detection
# ---------------------------------------------------------------------------
@dataclass
class OutlierResult:
    method: str
    flags: pd.Series            # True = outlier (per row)
    score: pd.Series            # larger = more anomalous
    threshold: float            # flag when score > threshold

    @property
    def n_outliers(self) -> int:
        return int(self.flags.sum())


def std_method(X: pd.DataFrame, k: float = 3.0) -> OutlierResult:
    """Standard-deviation method on the raw values: outside mean +- k*std."""
    mu, sd = X.mean(), X.std(ddof=0).replace(0, 1)
    dev = (X - mu).abs() / sd                       # distance from the mean in std units
    return OutlierResult(f"Std (mean ± {k}σ)", (dev > k).any(axis=1), dev.max(axis=1), k)


def iqr_method(X: pd.DataFrame, k: float = 1.5) -> OutlierResult:
    """Tukey fences: outside [Q1 - k*IQR, Q3 + k*IQR].

    Score = distance beyond the nearest quartile, in IQR units, so the
    threshold equals k."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = (q3 - q1).replace(0, 1)
    dist = np.maximum((q1 - X) / iqr, (X - q3) / iqr)   # below Q1 or above Q3
    return OutlierResult(f"IQR (k = {k})", (dist > k).any(axis=1), dist.max(axis=1).clip(lower=0), k)


def zscore_method(X: pd.DataFrame, threshold: float = 3.0) -> OutlierResult:
    """Z-score method: |z| > threshold, computed on log1p(x).

    Retail values are extremely right-skewed, and on the raw scale the z-score
    is identical to the std method; the log version follows the 'normal'
    assumption of the z-score much better."""
    Z = np.log1p(X.clip(lower=0))
    z = pd.DataFrame(np.abs(stats.zscore(Z, nan_policy="omit")), index=X.index, columns=X.columns).fillna(0)
    return OutlierResult(f"Z-Score (|z| > {threshold}, log)", (z > threshold).any(axis=1), z.max(axis=1), threshold)


OUTLIER_METHODS = {"Standard Deviation": std_method, "IQR": iqr_method, "Z-Score": zscore_method}


def compare_outlier_methods(results: list[OutlierResult]) -> pd.DataFrame:
    """Number and share of customers flagged by each method."""
    return pd.DataFrame({"outliers": [r.n_outliers for r in results],
                         "percent": [round(100 * r.flags.mean(), 2) for r in results]},
                        index=pd.Index([r.method for r in results], name="method"))


# ---------------------------------------------------------------------------
# 5. Clustering
# ---------------------------------------------------------------------------
def compute_sse(X: np.ndarray, labels: np.ndarray) -> float:
    """Sum of squared distances of every point to its cluster centroid."""
    X = np.asarray(X, dtype=float)
    sse = 0.0
    for c in np.unique(labels):
        pts = X[labels == c]
        sse += ((pts - pts.mean(axis=0)) ** 2).sum()
    return float(sse)


def elbow(X, k_range=range(2, 11)) -> pd.DataFrame:
    """SSE for each k (elbow method) - used to choose k."""
    sse = {k: KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X).inertia_
           for k in k_range}
    return pd.Series(sse, name="SSE").rename_axis("k").to_frame()


def run_clustering(X, method: str = "K-means", k: int = 4):
    """Return (labels, SSE). Hierarchical uses Ward linkage."""
    X = np.asarray(X, dtype=float)
    if method == "K-means":
        labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(X)
    else:
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    return labels, compute_sse(X, labels)


# ---------------------------------------------------------------------------
# 6. Association rules
# ---------------------------------------------------------------------------
def basket(df: pd.DataFrame, country: str = "France", min_item_invoices: int = 5) -> pd.DataFrame:
    """One-hot basket table: one row per invoice, one True/False column per product."""
    d = purchases(df)
    d = d[d["Country"] == country]
    counts = d.groupby("Description")["Invoice"].nunique()
    d = d[d["Description"].isin(counts[counts >= min_item_invoices].index)]   # drop very rare products
    return (d.drop_duplicates(["Invoice", "Description"])
             .assign(v=True)
             .pivot(index="Invoice", columns="Description", values="v")
             .fillna(False).astype(bool))


def run_apriori(b: pd.DataFrame, min_support: float = 0.05,
                min_confidence: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Frequent itemsets (Apriori, up to 3 items) and the rules derived from them."""
    itemsets = apriori(b, min_support=min_support, use_colnames=True, max_len=3, low_memory=True)
    if itemsets.empty:
        return itemsets, pd.DataFrame()
    rules = association_rules(itemsets, num_itemsets=len(b),
                              metric="confidence", min_threshold=min_confidence)
    rules = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
    return itemsets.sort_values("support", ascending=False).reset_index(drop=True), rules


def format_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """Readable rule table for reports and the GUI."""
    if rules.empty:
        return rules
    j = lambda s: ", ".join(sorted(s))
    return pd.DataFrame({
        "If customer buys": rules["antecedents"].apply(j),
        "They also buy": rules["consequents"].apply(j),
        "support": rules["support"].round(3),
        "confidence": rules["confidence"].round(3),
        "lift": rules["lift"].round(2),
    })


# ---------------------------------------------------------------------------
# 7. Classification - customer churn
# ---------------------------------------------------------------------------
def build_churn_dataset(df: pd.DataFrame, horizon_days: int = 90):
    """Features from the history before a cutoff; label = churned or not.

    cutoff = last date - horizon. A customer active before the cutoff
    *churns* (y = 1) if they place no order during the following
    ``horizon_days``. Features never look past the cutoff -> no leakage."""
    end = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    cutoff = end - pd.Timedelta(days=horizon_days)
    X = customer_features(df, end_date=cutoff)
    future = purchases(df)
    future = future[(future["InvoiceDate"] >= cutoff) & future["Customer ID"].notna()]
    active = set(future["Customer ID"].astype(int))
    y = pd.Series((~X.index.isin(active)).astype(int), index=X.index, name="Churn")
    return X, y, cutoff


def make_preprocessor(standardize: bool = True, log: bool = True) -> ColumnTransformer:
    """Median imputation (+log1p) (+StandardScaler) for numeric, one-hot for Country."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if log:
        steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    if standardize:
        steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(steps), CUSTOMER_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                              sparse_output=False), ["Country"]),
    ])


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20,
                                                class_weight="balanced", random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=25),
    }


@dataclass
class ModelResult:
    name: str
    y_test: pd.Series
    y_pred: np.ndarray
    y_proba: np.ndarray
    metrics: dict
    cm: np.ndarray
    roc: tuple
    pr: tuple


def split(X, y, test_size: float = 0.25):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def fit_evaluate(name, X_train, X_test, y_train, y_test,
                 standardize: bool = True, log: bool = True) -> ModelResult:
    pipe = Pipeline([("prep", make_preprocessor(standardize, log)), ("model", get_models()[name])])
    pipe.fit(X_train, y_train)                      # fitted on the training set only
    proba = pipe.predict_proba(X_test)[:, 1]        # churn probability
    pred = (proba >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_test, proba)
    prec, rec, _ = precision_recall_curve(y_test, proba)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "AUC": roc_auc_score(y_test, proba),
    }
    return ModelResult(name, y_test, pred, proba, metrics,
                       confusion_matrix(y_test, pred), (fpr, tpr), (rec, prec))


def metrics_table(results: list[ModelResult]) -> pd.DataFrame:
    return pd.DataFrame({r.name: r.metrics for r in results}).T.round(3)
