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


def show(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Sidebar - data source and page
# ---------------------------------------------------------------------------
st.sidebar.title("🛒 Retail Data Mining")
source = st.sidebar.radio("1 · Data", ["Default dataset (Online Retail II)", "Upload my own CSV"])

data_id, loader = None, None
if source.startswith("Default"):
    data_id, loader = "default", lambda: rm.load_default(DATA_DIR)
else:
    up = st.sidebar.file_uploader("CSV with columns Invoice, StockCode, Description, Quantity, "
                                  "InvoiceDate, Price, Customer ID, Country", type=["csv"])
    if up is not None:
        data_id = hashlib.md5(up.getvalue()).hexdigest()
        loader = lambda: rm.load_raw(up)

page = st.sidebar.radio("2 · Analysis", ["🚨 Outlier detection", "🧩 Clustering",
                                         "🛍️ Association rules", "🎯 Classification (churn)"])
st.sidebar.caption("Choose the method and its parameters on the page, then press **Run**.")

if data_id is None:
    st.title("Online Retail II – Data Mining")
    st.info("⬅ Upload a CSV file in the sidebar, or switch to the default dataset.")
    st.stop()

try:
    with st.spinner("Loading and cleaning the data (first time only)…"):
        raw = memo(data_id, "raw", loader)
        df, clean_log = memo(data_id, "clean", lambda: rm.clean_transactions(raw))
        feat = memo(data_id, "features",
                    lambda: rm.impute_customer_features(rm.customer_features(df)))
except Exception as e:  # show a friendly message instead of a stack trace
    st.error(f"Could not load this file: {e}")
    st.stop()

if feat.empty:
    st.error("No rows with a Customer ID were found after cleaning - customer analyses are not possible.")
    st.stop()


def result_slot(name):
    """Results survive reruns, but are dropped when the dataset changes."""
    return f"{data_id}:{name}"


# ---------------------------------------------------------------------------
# Page: outliers
# ---------------------------------------------------------------------------
if page.startswith("🚨"):
    st.title("🚨 Outlier detection – unusual customers")
    st.caption(f"Features: {', '.join(rm.OUTLIER_FEATURES)}")
    PARAMS = {  # method: (slider label, min, max, default, step)
        "Z-Score": ("|z| threshold (on log values)", 1.5, 5.0, 3.0, 0.1),
        "Standard Deviation": ("k (mean ± k·σ)", 1.0, 5.0, 3.0, 0.1),
        "IQR": ("k (Q1 − k·IQR, Q3 + k·IQR)", 0.5, 5.0, 1.5, 0.1),
    }
    method = st.selectbox("Method", list(PARAMS))
    with st.form("outlier_form"):
        label, lo, hi, default, step = PARAMS[method]
        param = st.slider(label, lo, hi, default, step)
        run = st.form_submit_button("▶ Run", type="primary")

    if run:
        st.session_state[result_slot("out")] = rm.OUTLIER_METHODS[method](feat[rm.OUTLIER_FEATURES], param)

    r = st.session_state.get(result_slot("out"))
    if r:
        c = st.columns(3)
        c[0].metric("Customers", f"{len(r.flags):,}")
        c[1].metric("Outliers", f"{r.n_outliers:,}")
        c[2].metric("Share", f"{r.flags.mean():.2%}")
        a, b = st.columns(2)
        with a:
            show(rp.score_plot(r))
        with b:
            show(rp.outlier_scatter(feat, r.flags, title=f"Monetary vs Frequency – {r.method}"))
        st.subheader("Flagged customers (highest score first)")
        table = feat.assign(score=r.score.round(3))[r.flags].sort_values("score", ascending=False)
        st.dataframe(table, width="stretch")

# ---------------------------------------------------------------------------
# Page: clustering
# ---------------------------------------------------------------------------
elif page.startswith("🧩"):
    st.title("🧩 Clustering – customer segments")
    st.caption("Features: Recency, Frequency, Monetary (log + StandardScaler)")
    with st.form("cluster_form"):
        a, b = st.columns(2)
        method = a.selectbox("Method", ["K-means", "Hierarchical"])
        k = b.slider("Number of clusters k", 2, 10, 4)
        run = st.form_submit_button("▶ Run", type="primary")

    if run:
        with st.spinner("Clustering…"):
            Z = rm.scale(feat[rm.RFM], log=True)
            labels, sse = rm.run_clustering(Z, method, k)
            el = memo(data_id, "elbow", lambda: rm.elbow(Z))
        st.session_state[result_slot("clu")] = dict(labels=labels, sse=sse, el=el, method=method, k=k)

    res = st.session_state.get(result_slot("clu"))
    if res:
        c = st.columns(2)
        c[0].metric("Sum of Squared Error (SSE)", f"{res['sse']:,.1f}")
        c[1].metric("Clusters", res["k"])
        a, b = st.columns(2)
        with a:
            show(rp.cluster_scatter(feat, res["labels"], title=f"{res['method']} segments (k = {res['k']})"))
        with b:
            show(rp.elbow_plot(res["el"], res["k"]))
        st.subheader("Cluster label per customer")
        st.dataframe(feat.assign(Cluster=res["labels"]), width="stretch")

# ---------------------------------------------------------------------------
# Page: association rules
# ---------------------------------------------------------------------------
elif page.startswith("🛍️"):
    st.title("🛍️ Association rules – products bought together (Apriori)")
    inv = rm.purchases(df).groupby("Country")["Invoice"].nunique().sort_values(ascending=False)
    countries = [c for c in inv.index if inv[c] >= 30]
    with st.form("rules_form"):
        a, b, c = st.columns(3)
        country = a.selectbox("Country (one basket = one invoice)", countries,
                              index=countries.index("France") if "France" in countries else 0,
                              format_func=lambda c: f"{c}  ({inv[c]:,} invoices)")
        min_support = b.slider("min_support", 0.005, 0.30, 0.05, 0.005, format="%.3f")
        min_conf = c.slider("min_confidence", 0.05, 1.0, 0.5, 0.05)
        run = st.form_submit_button("▶ Run", type="primary")

    if run:
        if inv[country] > 5000 and min_support < 0.015:
            st.warning("Large country: min_support below 0.015 can take a very long time. Using 0.015.")
            min_support = 0.015
        with st.spinner("Building baskets and running Apriori…"):
            bsk = rm.basket(df, country)
            itemsets, rules = rm.run_apriori(bsk, min_support, min_conf)
        st.session_state[result_slot("rules")] = dict(shape=bsk.shape, itemsets=itemsets,
                                                      rules=rules, country=country)

    res = st.session_state.get(result_slot("rules"))
    if res:
        c = st.columns(3)
        c[0].metric("Baskets × products", f"{res['shape'][0]:,} × {res['shape'][1]:,}")
        c[1].metric("Frequent itemsets", f"{len(res['itemsets']):,}")
        c[2].metric("Rules", f"{len(res['rules']):,}")
        if res["rules"].empty:
            st.warning("No rules found – lower min_support or min_confidence.")
        else:
            fr = rm.format_rules(res["rules"])
            st.subheader(f"Rules for {res['country']} with support, confidence and lift")
            st.dataframe(fr, width="stretch", hide_index=True)
            a, b = st.columns(2)
            with a:
                show(rp.rules_bar(fr, 10, "lift"))
            with b:
                show(rp.rules_bar(fr, 10, "confidence"))

# ---------------------------------------------------------------------------
# Page: classification
# ---------------------------------------------------------------------------
else:
    st.title("🎯 Classification – which customers will churn?")
    st.caption("Features are built from the purchase history before a cutoff date. "
               "A customer is **churned (1)** if they place no order in the following 90 days.")
    with st.form("cls_form"):
        a, b = st.columns(2)
        model = a.selectbox("Classifier", list(rm.get_models()))
        test_size = b.slider("Test size", 0.1, 0.5, 0.25, 0.05)
        run = st.form_submit_button("▶ Run", type="primary")

    if run:
        with st.spinner("Building the dataset and training the model…"):
            X, y, cutoff = memo(data_id, "churn", lambda: rm.build_churn_dataset(df))
            if y.nunique() < 2 or y.value_counts().min() < 10:
                st.error("Not enough customers in both classes.")
                st.stop()
            r = rm.fit_evaluate(model, *rm.split(X, y, test_size))
        st.session_state[result_slot("cls")] = r

    r = st.session_state.get(result_slot("cls"))
    if r:
        st.subheader(f"{r.name} – evaluation on the test set")
        c = st.columns(5)
        for col, (name, value) in zip(c, r.metrics.items()):
            col.metric(name, f"{value:.3f}")
        a, b = st.columns(2)
        with a:
            show(rp.confusion_plot(r.cm, f"Confusion matrix – {r.name}"))
        with b:
            show(rp.roc_curves([r]))
        st.subheader("Predicted class and churn probability")
        pred = pd.DataFrame({"Actual": r.y_test, "Predicted": r.y_pred,
                             "Churn probability": r.y_proba.round(3)}, index=r.y_test.index) \
                 .sort_values("Churn probability", ascending=False)
        st.dataframe(pred, width="stretch")
