"""
retail_mining.py
================
Core data-mining logic for the Online Retail II project.

The same functions are used by:
  * analysis.ipynb  - the step-by-step notebook (report Sections 2-4)
  * app.py          - the Streamlit GUI for non-technical users

Sections
--------
1. Loading
2. Cleaning & preprocessing (Part 2 of the assignment)
3. Feature engineering (customer-level RFM table, daily time series)
4. Outlier detection: Standard-Deviation, IQR, Z-Score (+ Mahalanobis, Isolation Forest)
5. Clustering: K-means, Hierarchical (Ward)
6. Association rules: Apriori
7. Classification: customer churn (Logistic Regression, Decision Tree,
   Random Forest, KNN, Naive Bayes)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler,
                                   OneHotEncoder, StandardScaler)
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


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_raw(source) -> pd.DataFrame:
    """Load the raw Online Retail II data from a CSV/XLSX path or an uploaded file.

    Accepts both the UCI column names and the Kaggle variant
    (``InvoiceNo``, ``UnitPrice``, ``CustomerID``)."""
    name = str(getattr(source, "name", source)).lower()
    dtypes = {"Invoice": str, "InvoiceNo": str, "StockCode": str}
    if name.endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(source, sheet_name=None, dtype=dtypes)
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = pd.read_csv(source, dtype=dtypes, encoding_errors="replace")

    df = df.rename(columns={"InvoiceNo": "Invoice", "UnitPrice": "Price",
                            "CustomerID": "Customer ID"})
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"The file is missing required columns {missing}. "
                         f"Columns found: {list(df.columns)[:12]}")
    df = df[RAW_COLUMNS].copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce").astype("Int64")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    return df


def load_default(data_dir="data") -> pd.DataFrame:
    """Load the project dataset: the CSV if present, otherwise the original UCI
    Excel file (both sheets), which is converted to CSV once for faster reloads."""
    from pathlib import Path
    d = Path(data_dir)
    csv, gz, xlsx = (d / "online_retail_II.csv", d / "online_retail_II.csv.gz",
                     d / "online_retail_II.xlsx")
    if csv.exists():
        return load_raw(csv)
    if gz.exists():                   # compressed copy used in the GitHub repo
        return load_raw(gz)
    if xlsx.exists():
        raw = load_raw(xlsx)          # takes 2-3 minutes, only the first time
        raw.to_csv(csv, index=False)
        return raw
    raise FileNotFoundError(f"Put online_retail_II.xlsx (UCI) or online_retail_II.csv in {d.resolve()}")


def read_basket_rows(content: bytes) -> list[list[str]]:
    """Parse a basket file: one transaction per row, items separated by commas,
    no header (e.g. Kaggle 'Market_Basket_Optimisation.csv')."""
    import csv
    import io
    text = content.decode("utf-8-sig", errors="replace")
    rows = []
    for row in csv.reader(io.StringIO(text)):
        items = list(dict.fromkeys(c.strip() for c in row if c and c.strip()))
        if items:
            rows.append(items)
    return rows


def looks_like_baskets(rows: list[list[str]]) -> bool:
    """Mostly text items, enough transactions and items to mine."""
    cells = [c for r in rows[:2000] for c in r]
    if len(rows) < 10 or len({c for r in rows for c in r}) < 2 or not cells:
        return False
    numeric = sum(1 for c in cells if re.fullmatch(r"[-+]?[\d.,/:\s]+", c)) / len(cells)
    return numeric < 0.2


def baskets_to_onehot(rows: list[list[str]]) -> pd.DataFrame:
    """One-hot basket table (transactions x items, True/False)."""
    items = sorted({c for r in rows for c in r})
    pos = {it: j for j, it in enumerate(items)}
    m = np.zeros((len(rows), len(items)), dtype=bool)
    for i, r in enumerate(rows):
        m[i, [pos[c] for c in r]] = True
    return pd.DataFrame(m, columns=items, index=pd.RangeIndex(1, len(rows) + 1, name="Transaction"))


def load_any(content: bytes, name: str = "upload.csv"):
    """Load an uploaded file.

    Returns ``("transactions", raw_df)`` for the Online Retail schema, or
    ``("baskets", onehot_df)`` for a basket file (one transaction per row).
    Basket files only contain items, so only association rules apply to them."""
    import csv
    import gzip
    import io
    if content[:2] == b"\x1f\x8b":              # gzip-compressed CSV
        content = gzip.decompress(content)
        name = name[:-3] if name.lower().endswith(".gz") else name
    buf = io.BytesIO(content)
    buf.name = name
    try:
        return "transactions", load_raw(buf)
    except ValueError as schema_error:
        if name.lower().endswith((".xlsx", ".xls")):
            raise
        try:
            rows = read_basket_rows(content)
        except csv.Error:
            rows = []
        if looks_like_baskets(rows):
            return "baskets", baskets_to_onehot(rows)
        raise ValueError(f"{schema_error}. It is also not a basket file "
                         "(one transaction per row, items separated by commas).") from None


# ---------------------------------------------------------------------------
# 2. Cleaning & preprocessing
# ---------------------------------------------------------------------------
def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values per column: count and percentage."""
    n = df.isnull().sum()
    return pd.DataFrame({"missing": n, "percent": (100 * n / len(df)).round(2)})


def _log(log, step, before, after, note):
    log.append({"step": step, "rows_before": before, "rows_after": after,
                "rows_removed": before - after, "note": note})


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply every cleaning step of Part 2 and return (clean_df, cleaning_log).

    The result keeps purchases AND genuine returns (``IsReturn``) so that the
    return rate can be used as a customer feature. Rows without a Customer ID
    are kept: they are valid for basket analysis and the sales time series,
    and are only dropped when building the customer-level table."""
    log: list[dict] = []
    df = raw.copy()
    n0 = len(df)

    # -- Rows we cannot use at all (unparseable date / quantity / price)
    df = df.dropna(subset=["InvoiceDate", "Quantity", "Price"])
    _log(log, "Unparseable dates / numbers", n0, len(df), "dropped")

    # -- Blank spaces & inconsistent entries
    for col in ["Invoice", "StockCode", "Country"]:
        df[col] = df[col].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].str.upper()
    df["Description"] = (df["Description"].astype("string").str.strip()
                         .str.replace(r"\s+", " ", regex=True).str.upper())
    df["Country"] = df["Country"].replace(COUNTRY_FIXES)
    _log(log, "Strip whitespace / unify case & country names", len(df), len(df),
         "e.g. 'EIRE' -> 'Ireland', descriptions upper-cased")

    # -- Missing Description: impute with the most frequent description of the
    #    same StockCode; drop the rest (they are price-0 stock adjustments)
    n = len(df)
    mode_desc = (df.dropna(subset=["Description"])
                   .groupby("StockCode")["Description"]
                   .agg(lambda s: s.value_counts().index[0]))
    df["Description"] = df["Description"].fillna(df["StockCode"].map(mode_desc))
    df = df.dropna(subset=["Description"])
    _log(log, "Missing Description", n, len(df),
         "imputed from StockCode's most frequent description, rest dropped")

    # -- Duplicates
    n = len(df)
    df = df.drop_duplicates()
    _log(log, "Duplicate rows", n, len(df), "drop_duplicates()")

    # -- Irrelevant records: non-product codes (postage, fees, adjustments...)
    n = len(df)
    is_service = df["StockCode"].isin(NON_PRODUCT_CODES) | df["StockCode"].str.startswith("GIFT")
    df = df[~is_service]
    _log(log, "Non-product stock codes", n, len(df),
         "POST, DOT, M, BANK CHARGES, AMAZONFEE, gift vouchers, tests...")

    # -- Clear data errors: price <= 0, or negative quantity on a normal invoice
    n = len(df)
    is_cancel = df["Invoice"].str.startswith("C")
    bad = (df["Price"] <= 0) | ((df["Quantity"] <= 0) & ~is_cancel)
    df = df[~bad]
    _log(log, "Impossible values", n, len(df),
         "price <= 0 or quantity <= 0 outside a cancellation invoice")

    # -- Order-entry mistakes: a purchase line exactly reversed later by a
    #    cancellation (same customer, product and quantity). Both lines are
    #    removed because the sale never really happened (e.g. 80,995 units).
    n = len(df)
    df = _drop_reversed_lines(df)
    _log(log, "Purchase + exact reversal pairs", n, len(df),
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


def scale(X: pd.DataFrame, method: str = "standard", log: bool = False) -> pd.DataFrame:
    """Return a scaled copy: method in {'none', 'standard', 'minmax'}.

    ``log=True`` applies log1p first (recommended for skewed RFM values)."""
    Z = np.log1p(X.clip(lower=0)) if log else X.copy()
    if method == "standard":
        Z = pd.DataFrame(StandardScaler().fit_transform(Z), index=X.index, columns=X.columns)
    elif method == "minmax":
        Z = pd.DataFrame(MinMaxScaler().fit_transform(Z), index=X.index, columns=X.columns)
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
    per_feature: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def n_outliers(self) -> int:
        return int(self.flags.sum())


def std_method(X: pd.DataFrame, k: float = 3.0) -> OutlierResult:
    """Standard-deviation method on the raw values: outside mean +- k*std."""
    mu, sd = X.mean(), X.std(ddof=0).replace(0, 1)
    dev = (X - mu).abs() / sd
    per = dev > k
    return OutlierResult(f"Std (mean ± {k}σ)", per.any(axis=1), dev.max(axis=1), k, per)


def iqr_method(X: pd.DataFrame, k: float = 1.5) -> OutlierResult:
    """Tukey fences: outside [Q1 - k*IQR, Q3 + k*IQR].

    Score = distance beyond the nearest quartile, in IQR units, so the
    threshold equals k."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = (q3 - q1).replace(0, 1)
    dist = pd.concat([(q1 - X) / iqr, (X - q3) / iqr]).groupby(level=0).max()
    dist = dist.reindex(X.index)
    per = dist > k
    return OutlierResult(f"IQR (k = {k})", per.any(axis=1), dist.max(axis=1).clip(lower=0), k, per)


def zscore_method(X: pd.DataFrame, threshold: float = 3.0, log: bool = True) -> OutlierResult:
    """Z-score method: |z| > threshold.

    With ``log=True`` the z-score is computed on log1p(x). Retail values are
    extremely right-skewed, and on the raw scale the z-score is identical to
    the std method; the log version follows the 'normal' assumption better."""
    Z = np.log1p(X.clip(lower=0)) if log else X
    z = pd.DataFrame(np.abs(stats.zscore(Z, nan_policy="omit")), index=X.index, columns=X.columns).fillna(0)
    per = z > threshold
    name = f"Z-Score (|z| > {threshold}{', log' if log else ''})"
    return OutlierResult(name, per.any(axis=1), z.max(axis=1), threshold, per)


def mahalanobis_method(X: pd.DataFrame, alpha: float = 0.001) -> OutlierResult:
    """Multivariate distance on log1p features; threshold from chi-square(p)."""
    Z = np.log1p(X.clip(lower=0)).to_numpy()
    diff = Z - Z.mean(axis=0)
    inv = np.linalg.pinv(np.cov(Z, rowvar=False))
    d2 = np.einsum("ij,jk,ik->i", diff, inv, diff)
    thr = float(np.sqrt(stats.chi2.ppf(1 - alpha, df=X.shape[1])))
    d = pd.Series(np.sqrt(d2), index=X.index)
    return OutlierResult(f"Mahalanobis (α = {alpha})", d > thr, d, thr)


def isolation_forest_method(X: pd.DataFrame, contamination: float = 0.02) -> OutlierResult:
    model = IsolationForest(contamination=contamination, random_state=RANDOM_STATE)
    Z = np.log1p(X.clip(lower=0))
    model.fit(Z)
    score = pd.Series(-model.score_samples(Z), index=X.index)
    thr = float(-model.offset_)
    return OutlierResult(f"Isolation Forest ({contamination:.0%})", score > thr, score, thr)


def detect_outliers(X: pd.DataFrame, method: str, param: float) -> OutlierResult:
    """Dispatcher used by the GUI."""
    return {
        "Standard Deviation": lambda: std_method(X, param),
        "IQR": lambda: iqr_method(X, param),
        "Z-Score": lambda: zscore_method(X, param),
        "Mahalanobis": lambda: mahalanobis_method(X, param),
        "Isolation Forest": lambda: isolation_forest_method(X, param),
    }[method]()


def compare_outlier_methods(results: list[OutlierResult]) -> pd.DataFrame:
    """Count per method and pairwise agreement (Jaccard index of flagged sets)."""
    rows = []
    for a in results:
        row = {"method": a.method, "outliers": a.n_outliers,
               "percent": round(100 * a.flags.mean(), 2)}
        for b in results:
            inter = (a.flags & b.flags).sum()
            union = (a.flags | b.flags).sum()
            row[f"J vs {b.method.split(' ')[0]}"] = round(inter / union, 2) if union else 1.0
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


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


def elbow(X, k_range=range(2, 11), sample_silhouette: int = 3000) -> pd.DataFrame:
    """SSE (inertia) and silhouette for each k - used to choose k."""
    X = np.asarray(X, dtype=float)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        sil = silhouette_score(X, km.labels_, sample_size=min(sample_silhouette, len(X)),
                               random_state=RANDOM_STATE)
        rows.append({"k": k, "SSE": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows).set_index("k")


def run_clustering(X, method: str = "K-means", k: int = 4, linkage: str = "ward"):
    """Return (labels, SSE, silhouette)."""
    X = np.asarray(X, dtype=float)
    if method == "K-means":
        labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(X)
    else:
        labels = AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(X)
    sil = silhouette_score(X, labels, sample_size=min(3000, len(X)), random_state=RANDOM_STATE)
    return labels, compute_sse(X, labels), float(sil)


def relabel_by(feat: pd.DataFrame, labels: np.ndarray, col: str = "Monetary") -> np.ndarray:
    """Renumber clusters 0..k-1 by ascending median ``col`` so labels are stable."""
    order = pd.Series(feat[col].to_numpy()).groupby(labels).median().sort_values().index
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[l] for l in labels])


def cluster_profile(feat: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Median feature values and size of every cluster."""
    p = feat[RFM + ["AvgOrderValue", "UniqueProducts"]].groupby(labels).median().round(1)
    p.insert(0, "Customers", pd.Series(labels).value_counts().sort_index().to_numpy())
    p.insert(1, "Share %", (100 * p["Customers"] / p["Customers"].sum()).round(1))
    p.index.name = "Cluster"
    return p


# ---------------------------------------------------------------------------
# 6. Association rules
# ---------------------------------------------------------------------------
def basket(df: pd.DataFrame, country: str | None = "France",
           min_item_invoices: int = 5) -> pd.DataFrame:
    """One-hot basket table: one row per invoice, one bool column per product."""
    d = purchases(df)
    if country and country != "All":
        d = d[d["Country"] == country]
    counts = d.groupby("Description")["Invoice"].nunique()
    keep = counts[counts >= min_item_invoices].index
    d = d[d["Description"].isin(keep)]
    b = (d.drop_duplicates(["Invoice", "Description"])
          .assign(v=True)
          .pivot(index="Invoice", columns="Description", values="v")
          .fillna(False).astype(bool))
    return b


def run_apriori(b: pd.DataFrame, min_support: float = 0.05,
                min_confidence: float = 0.5, min_lift: float = 1.0,
                max_len: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Frequent itemsets (Apriori) and the association rules derived from them."""
    itemsets = apriori(b, min_support=min_support, use_colnames=True,
                       max_len=max_len, low_memory=True)
    if itemsets.empty:
        return itemsets, pd.DataFrame()
    itemsets["length"] = itemsets["itemsets"].apply(len)
    rules = association_rules(itemsets, num_itemsets=len(b),
                              metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] >= min_lift]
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


def make_preprocessor(scaling: str = "standard", log: bool = True) -> ColumnTransformer:
    """Median imputation (+log1p) + scaling for numeric, one-hot for Country."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if log:
        steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    if scaling == "standard":
        steps.append(("scale", StandardScaler()))
    elif scaling == "minmax":
        steps.append(("scale", MinMaxScaler()))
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
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=25),
        "Naive Bayes": GaussianNB(),
    }


@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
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
                 scaling: str = "standard", log: bool = True,
                 threshold: float = 0.5) -> ModelResult:
    pipe = Pipeline([("prep", make_preprocessor(scaling, log)), ("model", get_models()[name])])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_test, proba)
    prec, rec, _ = precision_recall_curve(y_test, proba)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "AUC": roc_auc_score(y_test, proba),
        "AP (PR-AUC)": average_precision_score(y_test, proba),
    }
    return ModelResult(name, pipe, y_test, pred, proba, metrics,
                       confusion_matrix(y_test, pred), (fpr, tpr), (rec, prec))


def metrics_table(results: list[ModelResult]) -> pd.DataFrame:
    return pd.DataFrame({r.name: r.metrics for r in results}).T.round(3)
