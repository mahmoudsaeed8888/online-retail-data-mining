"""
app.py - Streamlit GUI for the Online Retail II data-mining project.

Run:   streamlit run app.py

A non-technical user can load the data (default dataset or their own CSV),
pick a method and its parameters, press Run, and see the result table,
plots and evaluation metrics without opening the notebook.
"""
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import retail_mining as rm
import retail_plots as rp

DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(page_title="Online Retail II – Data Mining", page_icon="🛒", layout="wide")


# ---------------------------------------------------------------------------
# Data loading & caching (one cache entry per dataset id)
# ---------------------------------------------------------------------------
def _code_version() -> str:
    """Fingerprint of the code that builds the cached objects."""
    here = Path(__file__).parent
    h = hashlib.md5()
    for f in ("app.py", "retail_mining.py"):
        h.update((here / f).read_bytes())
    return h.hexdigest()


@st.cache_resource(max_entries=1)
def _store(version: str) -> dict:
    # One store per code version: after an update, objects cached by the old
    # code (possibly with another shape) are dropped instead of being reused.
    return {}


def memo(data_id: str, name: str, fn):
    """Compute ``fn()`` once per (dataset, name) and reuse it across reruns."""
    s = _store(_code_version())
    key = (data_id, name)
    if key not in s:
        s[key] = fn()
    return s[key]


def load_default() -> pd.DataFrame:
    return rm.load_default(DATA_DIR)


def show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def download(df: pd.DataFrame, name: str, label="⬇ Download table (CSV)"):
    st.download_button(label, df.to_csv().encode("utf-8"), file_name=name, mime="text/csv")


# ---------------------------------------------------------------------------
# Sidebar - data source and page
# ---------------------------------------------------------------------------
st.sidebar.title("🛒 Retail Data Mining")
source = st.sidebar.radio("1 · Data", ["Default dataset (Online Retail II)", "Upload my own CSV"])

data_id, loader = None, None
if source.startswith("Default"):
    data_id, loader = "default", lambda: ("transactions", load_default())
else:
    up = st.sidebar.file_uploader("CSV with columns Invoice, StockCode, Description, Quantity, "
                                  "InvoiceDate, Price, Customer ID, Country – or a basket file "
                                  "(one transaction per row, items separated by commas)", type=["csv", "gz"])
    if up is not None:
        content = up.getvalue()
        data_id = hashlib.md5(content).hexdigest()
        loader = lambda: rm.load_any(content, up.name)

page = st.sidebar.radio("2 · Analysis", ["📊 Data overview", "🚨 Outlier detection",
                                         "🧩 Clustering", "🛍️ Association rules",
                                         "🎯 Classification (churn)"])
st.sidebar.caption("Choose the method and its parameters on the page, then press **Run**.")

if data_id is None:
    st.title("Online Retail II – Data Mining")
    st.info("⬅ Upload a CSV file in the sidebar, or switch to the default dataset.")
    st.stop()

def result_slot(name):
    """Results survive reruns, but are dropped when the dataset changes."""
    return f"{data_id}:{name}"


def show_rules(res, label):
    """Shared output of the association-rules pages."""
    c = st.columns(3)
    c[0].metric("Baskets × products", f"{res['bsk'][0]:,} × {res['bsk'][1]:,}")
    c[1].metric("Frequent itemsets", f"{len(res['itemsets']):,}")
    c[2].metric("Rules", f"{len(res['rules']):,}")
    if res["rules"].empty:
        st.warning("No rules found – lower min_support or min_confidence.")
    else:
        fr = rm.format_rules(res["rules"])
        st.subheader(f"Rules for {label} (sorted by lift)")
        st.dataframe(fr, width="stretch", hide_index=True)
        download(fr, f"rules_{label.replace(' ', '_')}.csv")
        by = st.radio("Top rules by", ["lift", "confidence", "support"], horizontal=True)
        show(rp.rules_bar(fr, 10, by))
        a, _ = st.columns([3, 2])
        with a:
            show(rp.support_confidence_scatter(res["rules"]))
    with st.expander("Frequent itemsets"):
        its = res["itemsets"]
        if not its.empty:
            its = its.assign(itemsets=its["itemsets"].apply(lambda s: ", ".join(sorted(s))))
        st.dataframe(its, width="stretch", hide_index=True)


def basket_app(bsk: pd.DataFrame):
    """Pages for a basket file: items per transaction only, so Apriori is the analysis that applies."""
    st.sidebar.success(f"Basket file: {len(bsk):,} transactions × {bsk.shape[1]:,} items")
    if page.startswith("📊"):
        st.title("📊 Data overview – basket file")
        sizes = bsk.sum(axis=1)
        c = st.columns(4)
        c[0].metric("Transactions", f"{len(bsk):,}")
        c[1].metric("Different items", f"{bsk.shape[1]:,}")
        c[2].metric("Avg items per basket", f"{sizes.mean():.2f}")
        c[3].metric("Largest basket", f"{sizes.max():,}")
        st.info("This file lists only the items in each transaction (no quantity, price, customer or date), "
                "so the analysis that applies is **🛍️ Association rules**.")
        show(rp.top_items_bar(bsk.sum(), 15, total=len(bsk)))
        st.markdown("**First transactions**")
        cols = bsk.columns.to_numpy()
        st.dataframe(pd.DataFrame({"Items": [", ".join(cols[r]) for r in bsk.head(20).to_numpy()]},
                                  index=bsk.index[:20]), width="stretch")
    elif page.startswith("🛍️"):
        st.title("🛍️ Association rules – products bought together (Apriori)")
        with st.form("basket_rules_form"):
            a, b, c, d = st.columns(4)
            min_support = a.slider("min_support", 0.001, 0.30, 0.01, 0.001, format="%.3f")
            min_conf = b.slider("min_confidence", 0.05, 1.0, 0.2, 0.05)
            min_lift = c.slider("min_lift", 1.0, 20.0, 1.0, 0.5)
            max_len = d.slider("Max items per itemset", 2, 4, 3)
            run = st.form_submit_button("▶ Run", type="primary")
        if run:
            floor = 0.005 if bsk.shape[1] > 500 else 0.001
            if min_support < floor:
                st.warning(f"Many different items: min_support below {floor} can take a very long time. Using {floor}.")
                min_support = floor
            with st.spinner("Running Apriori…"):
                itemsets, rules = rm.run_apriori(bsk, min_support, min_conf, min_lift, max_len)
            st.session_state[result_slot("brules")] = dict(bsk=bsk.shape, itemsets=itemsets, rules=rules)
        res = st.session_state.get(result_slot("brules"))
        if res:
            show_rules(res, "this file")
    else:
        st.title(page)
        st.warning("This file lists only the items in each transaction – it has no quantity, price, customer "
                   "or date, so this analysis cannot run on it. Open **🛍️ Association rules** for this file, "
                   "or switch to the default dataset to use every page.")


try:
    with st.spinner("Loading the data (first time only)…"):
        kind, raw = memo(data_id, "raw", loader)
except Exception as e:  # show a friendly message instead of a stack trace
    st.error(f"Could not load this file: {e}")
    st.stop()

if kind == "baskets":
    basket_app(raw)
    st.stop()

try:
    with st.spinner("Cleaning the data (first time only)…"):
        df, clean_log = memo(data_id, "clean", lambda: rm.clean_transactions(raw))
        feat = memo(data_id, "features",
                    lambda: rm.impute_customer_features(rm.customer_features(df)))
except Exception as e:
    st.error(f"Could not process this file: {e}")
    st.stop()

if feat.empty:
    st.error("No rows with a Customer ID were found after cleaning - customer analyses are not possible.")
    st.stop()


# ---------------------------------------------------------------------------
# Page: overview
# ---------------------------------------------------------------------------
if page.startswith("📊"):
    st.title("📊 Data overview")
    buy = rm.purchases(df)
    c = st.columns(5)
    c[0].metric("Raw rows", f"{len(raw):,}")
    c[1].metric("Clean rows", f"{len(df):,}")
    c[2].metric("Customers", f"{df['Customer ID'].nunique():,}")
    c[3].metric("Invoices", f"{buy['Invoice'].nunique():,}")
    c[4].metric("Revenue", f"£{buy['Revenue'].sum() / 1e6:,.2f} M")
    st.caption(f"Period: {df['InvoiceDate'].min():%d %b %Y} – {df['InvoiceDate'].max():%d %b %Y}")

    t1, t2, t3 = st.tabs(["Cleaning steps", "Sales over time", "Products & countries"])
    with t1:
        st.subheader("What the cleaning did")
        st.dataframe(clean_log, hide_index=True, width="stretch")
        a, b = st.columns(2)
        with a:
            st.markdown("**Missing values in the raw file**")
            st.dataframe(rm.missing_report(raw), width="stretch")
        with b:
            st.markdown("**Clean data (first rows)**")
            st.dataframe(df.head(20), width="stretch")
        show(rp.box_before_after(raw, df))
    with t2:
        show(rp.daily_revenue_plot(rm.daily_revenue(df)))
        show(rp.monthly_revenue_bar(df))
    with t3:
        a, b = st.columns([3, 2])
        with a:
            by = st.radio("Top products by", ["Quantity", "Revenue"], horizontal=True)
            show(rp.top_products_bar(df, 10, by))
        with b:
            show(rp.country_pie(df))

# ---------------------------------------------------------------------------
# Page: outliers
# ---------------------------------------------------------------------------
elif page.startswith("🚨"):
    st.title("🚨 Outlier detection – unusual customers")
    st.caption("Each customer is described by their purchase behaviour; methods flag customers that are far from the rest.")
    PARAMS = {
        "Z-Score": ("|z| threshold (on log values)", 1.5, 5.0, 3.0, 0.1),
        "Standard Deviation": ("k (mean ± k·σ)", 1.0, 5.0, 3.0, 0.1),
        "IQR": ("k (Q1 − k·IQR, Q3 + k·IQR)", 0.5, 5.0, 1.5, 0.1),
        "Mahalanobis": ("α (chi-square tail probability)", 0.0001, 0.05, 0.001, 0.0001),
        "Isolation Forest": ("contamination (share of outliers)", 0.005, 0.2, 0.02, 0.005),
    }
    method = st.selectbox("Method", list(PARAMS))
    with st.form("outlier_form"):
        cols = st.multiselect("Features", rm.CUSTOMER_NUMERIC,
                              default=["Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts"])
        label, lo, hi, default, step = PARAMS[method]
        param = st.slider(label, lo, hi, default, step, format="%.4f" if method == "Mahalanobis" else "%.3f")
        run = st.form_submit_button("▶ Run", type="primary")

    if run:
        if len(cols) < (2 if method == "Mahalanobis" else 1):
            st.warning("Select at least one feature (two for Mahalanobis).")
        else:
            with st.spinner("Detecting outliers…"):
                st.session_state[result_slot("out")] = (rm.detect_outliers(feat[cols], method, param), cols)

    res = st.session_state.get(result_slot("out"))
    if res:
        r, cols = res
        c = st.columns(3)
        c[0].metric("Customers", f"{len(r.flags):,}")
        c[1].metric("Outliers", f"{r.n_outliers:,}")
        c[2].metric("Share", f"{r.flags.mean():.2%}")
        a, b = st.columns(2)
        with a:
            show(rp.score_plot(r))
        with b:
            x, y = ("Frequency", "Monetary") if {"Frequency", "Monetary"} <= set(cols) or len(cols) < 2 else cols[:2]
            show(rp.outlier_scatter(feat, r.flags, x=x, y=y, title=f"{y} vs {x} – {r.method}"))
        st.subheader("Flagged customers (highest score first)")
        table = feat.assign(score=r.score.round(3), outlier=r.flags)[lambda d: d["outlier"]] \
                    .sort_values("score", ascending=False)
        st.dataframe(table, width="stretch")
        download(table, "outliers.csv")
        with st.expander("Compare with all methods (default parameters)"):
            X = feat[cols]
            results = [rm.std_method(X), rm.iqr_method(X), rm.zscore_method(X)]
            if len(cols) >= 2:
                results += [rm.mahalanobis_method(X), rm.isolation_forest_method(X)]
            comp = rm.compare_outlier_methods(results)
            st.caption("J = Jaccard agreement between the sets of flagged customers (1 = identical).")
            st.dataframe(comp, width="stretch")
            show(rp.outlier_counts_bar(comp))

# ---------------------------------------------------------------------------
# Page: clustering
# ---------------------------------------------------------------------------
elif page.startswith("🧩"):
    st.title("🧩 Clustering – customer segments")
    SCALING = {"log + StandardScaler (recommended)": ("standard", True),
               "StandardScaler": ("standard", False),
               "MinMaxScaler": ("minmax", False), "No scaling": ("none", False)}
    with st.form("cluster_form"):
        a, b, c = st.columns(3)
        method = a.selectbox("Method", ["K-means", "Hierarchical"])
        k = b.slider("Number of clusters k", 2, 10, 4)
        scaling = c.selectbox("Scaling", list(SCALING))
        cols = st.multiselect("Features", rm.CUSTOMER_NUMERIC, default=rm.RFM)
        linkage = st.selectbox("Linkage (hierarchical only)", ["ward", "average", "complete"])
        show_elbow = st.checkbox("Also compute the elbow curve (SSE for k = 2…10)", value=True)
        run = st.form_submit_button("▶ Run", type="primary")

    if run:
        if len(cols) < 2:
            st.warning("Select at least two features.")
        else:
            sc, log = SCALING[scaling]
            with st.spinner("Clustering…"):
                Z = rm.scale(feat[cols], sc, log=log)
                labels, sse, sil = rm.run_clustering(Z, method, k, linkage)
                labels = rm.relabel_by(feat, labels)
                el = rm.elbow(Z) if show_elbow else None
            st.session_state[result_slot("clu")] = dict(Z=Z, labels=labels, sse=sse, sil=sil, el=el,
                                                        method=method, k=k, cols=cols)

    res = st.session_state.get(result_slot("clu"))
    if res:
        c = st.columns(3)
        c[0].metric("Sum of Squared Error (SSE)", f"{res['sse']:,.1f}")
        c[1].metric("Silhouette (−1…1, higher is better)", f"{res['sil']:.3f}")
        c[2].metric("Clusters", res["k"])
        st.subheader("Cluster profile (medians)")
        st.dataframe(rm.cluster_profile(feat, res["labels"]), width="stretch")
        a, b = st.columns(2)
        with a:
            show(rp.cluster_scatter(feat, res["labels"], title=f"{res['method']} segments (k = {res['k']})"))
        with b:
            if res["el"] is not None:
                show(rp.elbow_plot(res["el"], res["k"]))
        if res["method"] == "Hierarchical":
            show(rp.dendrogram_plot(res["Z"].to_numpy(), k=res["k"]))
        st.subheader("Cluster label per customer")
        table = feat.assign(Cluster=res["labels"])
        st.dataframe(table, width="stretch")
        download(table, "clusters.csv")

# ---------------------------------------------------------------------------
# Page: association rules
# ---------------------------------------------------------------------------
elif page.startswith("🛍️"):
    st.title("🛍️ Association rules – products bought together (Apriori)")
    inv = rm.purchases(df).groupby("Country")["Invoice"].nunique().sort_values(ascending=False)
    countries = [c for c in inv.index if inv[c] >= 30]
    with st.form("rules_form"):
        a, b = st.columns(2)
        country = a.selectbox("Country (one basket = one invoice)", countries,
                              index=countries.index("France") if "France" in countries else 0,
                              format_func=lambda c: f"{c}  ({inv[c]:,} invoices)")
        max_len = b.slider("Max items per itemset", 2, 4, 3)
        a, b, c = st.columns(3)
        min_support = a.slider("min_support", 0.005, 0.30, 0.05, 0.005, format="%.3f")
        min_conf = b.slider("min_confidence", 0.05, 1.0, 0.5, 0.05)
        min_lift = c.slider("min_lift", 1.0, 20.0, 1.0, 0.5)
        run = st.form_submit_button("▶ Run", type="primary")

    if run:
        if inv[country] > 5000 and min_support < 0.015:
            st.warning("Large country: min_support below 0.015 can take a very long time. Using 0.015.")
            min_support = 0.015
        with st.spinner("Building baskets and running Apriori…"):
            bsk = rm.basket(df, country)
            itemsets, rules = rm.run_apriori(bsk, min_support, min_conf, min_lift, max_len)
        st.session_state[result_slot("rules")] = dict(bsk=bsk.shape, itemsets=itemsets, rules=rules, country=country)

    res = st.session_state.get(result_slot("rules"))
    if res:
        show_rules(res, res["country"])

# ---------------------------------------------------------------------------
# Page: classification
# ---------------------------------------------------------------------------
else:
    st.title("🎯 Classification – which customers will churn?")
    st.caption("Features are built from the purchase history before a cutoff date. "
               "A customer is **churned (1)** if they place no order in the following N days.")
    with st.form("cls_form"):
        models = st.multiselect("Models", list(rm.get_models()), default=list(rm.get_models()))
        a, b, c, d = st.columns(4)
        horizon = a.slider("Churn window N (days)", 30, 180, 90, 15)
        test_size = b.slider("Test size", 0.1, 0.5, 0.25, 0.05)
        scaling = c.selectbox("Scaling", ["standard", "minmax", "none"])
        threshold = d.slider("Decision threshold", 0.1, 0.9, 0.5, 0.05)
        run = st.form_submit_button("▶ Run", type="primary")

    if run:
        if not models:
            st.warning("Select at least one model.")
        else:
            with st.spinner("Building the dataset and training models…"):
                X, y, cutoff = memo(data_id, f"churn{horizon}", lambda: rm.build_churn_dataset(df, horizon))
                if y.nunique() < 2 or y.value_counts().min() < 10:
                    st.error("Not enough customers in both classes for this window.")
                    st.stop()
                Xtr, Xte, ytr, yte = rm.split(X, y, test_size)
                results = [rm.fit_evaluate(m, Xtr, Xte, ytr, yte, scaling=scaling, threshold=threshold)
                           for m in models]
            st.session_state[result_slot("cls")] = dict(results=results, y=y, cutoff=cutoff, yte=yte)

    res = st.session_state.get(result_slot("cls"))
    if res:
        results, y = res["results"], res["y"]
        c = st.columns(3)
        c[0].metric("Cutoff date", f"{res['cutoff']:%d %b %Y}")
        c[1].metric("Customers", f"{len(y):,}")
        c[2].metric("Churn rate", f"{y.mean():.1%}")
        st.subheader("Evaluation on the test set")
        table = rm.metrics_table(results)
        st.dataframe(table.style.format("{:.3f}").highlight_max(axis=0, color="#cce3fd"), width="stretch")
        show(rp.confusion_grid(results))
        a, b = st.columns(2)
        with a:
            show(rp.roc_curves(results))
        with b:
            show(rp.pr_curves(results, base_rate=res["yte"].mean()))
        show(rp.metrics_bar(table))
        st.subheader("Predictions")
        pick = st.selectbox("Model", [r.name for r in results])
        r = next(r for r in results if r.name == pick)
        pred = pd.DataFrame({"Actual": r.y_test, "Predicted": r.y_pred,
                             "Churn probability": r.y_proba.round(3)}, index=r.y_test.index) \
                 .sort_values("Churn probability", ascending=False)
        st.dataframe(pred, width="stretch")
        download(pred, f"predictions_{pick.replace(' ', '_')}.csv")
