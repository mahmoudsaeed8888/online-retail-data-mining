"""
retail_plots.py
===============
All figures for the notebook and the GUI. Every function returns a
matplotlib Figure so it can be shown in Jupyter, in Streamlit
(st.pyplot) or saved to the figures/ folder for the report.
"""
from __future__ import annotations

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import dendrogram as _dendrogram, linkage as _linkage

# ---- Palette (validated categorical order, light surface) -----------------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NORMAL, ANOMALY = SERIES[0], SERIES[1]
TEXT, TEXT_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2, "font.size": 10,
    })


apply_style()


def _fig(w=8, h=4.2, ncols=1, nrows=1):
    fig, ax = plt.subplots(nrows, ncols, figsize=(w, h), constrained_layout=True)
    return fig, ax


def _no_grid_x(ax):
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------------------
# Part 2 - data quality
# ---------------------------------------------------------------------------
def missing_bar(report: pd.DataFrame):
    r = report[report["missing"] > 0].sort_values("percent")
    fig, ax = _fig(7, 2.6)
    ax.barh(r.index, r["percent"], color=SERIES[0], height=0.5)
    for i, (p, n) in enumerate(zip(r["percent"], r["missing"])):
        ax.text(p + 0.3, i, f"{p:.1f}%  ({n:,})", va="center", color=TEXT, fontsize=9)
    ax.set_xlabel("% of rows missing")
    ax.set_title("Missing values per column (raw data)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(r["percent"].max() * 1.35, 1))
    return fig


def box_before_after(raw: pd.DataFrame, clean: pd.DataFrame, cols=("Quantity", "Price")):
    fig, axes = _fig(9, 3.8, ncols=len(cols))
    for ax, col in zip(np.atleast_1d(axes), cols):
        data = [raw[col].dropna(), clean[col]]
        ax.boxplot(data, tick_labels=["Before cleaning", "After cleaning"], widths=0.45,
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=ANOMALY,
                                   markeredgecolor="none", alpha=0.5),
                   medianprops=dict(color=TEXT, linewidth=2),
                   boxprops=dict(color=SERIES[0]), whiskerprops=dict(color=SERIES[0]),
                   capprops=dict(color=SERIES[0]))
        ax.set_yscale("symlog", linthresh=10)
        ax.set_title(f"{col} (symlog scale)")
        _no_grid_x(ax)
    return fig


def box_features(feat: pd.DataFrame, cols):
    fig, axes = _fig(3 * len(cols), 3.6, ncols=len(cols))
    for ax, col in zip(np.atleast_1d(axes), cols):
        ax.boxplot(feat[col].dropna(), widths=0.5,
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=ANOMALY,
                                   markeredgecolor="none", alpha=0.5),
                   medianprops=dict(color=TEXT, linewidth=2),
                   boxprops=dict(color=SERIES[0]), whiskerprops=dict(color=SERIES[0]),
                   capprops=dict(color=SERIES[0]))
        ax.set_yscale("log")
        ax.set_xticks([])
        ax.set_title(col, fontsize=10)
    fig.suptitle("Customer features - box plots (log scale)", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    return fig


# ---------------------------------------------------------------------------
# Part 3 - exploratory visualisation
# ---------------------------------------------------------------------------
def daily_revenue_plot(ts: pd.DataFrame):
    fig, ax = _fig(10, 4.2)
    ax.fill_between(ts.index, ts["LCL"], ts["UCL"], color=SERIES[0], alpha=0.10,
                    linewidth=0, label="Control limits (±3σ)")
    ax.plot(ts.index, ts["Revenue"], color=MUTED, linewidth=1, label="Daily revenue")
    ax.plot(ts.index, ts["RollingMean"], color=SERIES[0], linewidth=2, label="30-day rolling mean")
    a = ts[ts["Anomaly"]]
    ax.scatter(a.index, a["Revenue"], s=36, color=ANOMALY, edgecolor="white",
               linewidth=1.5, zorder=3, label=f"Out of control ({len(a)} days)")
    ax.set_ylabel("Revenue (£)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    ax.set_title("Daily revenue with rolling mean and control limits")
    ax.legend(loc="upper left", ncols=4)
    return fig


def monthly_revenue_bar(df: pd.DataFrame):
    m = df[~df["IsReturn"]].set_index("InvoiceDate")["Revenue"].resample("MS").sum()
    fig, ax = _fig(10, 3.6)
    ax.bar(m.index, m.values, width=20, color=SERIES[0])
    ax.set_title("Monthly revenue")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"£{v/1e6:.1f}M"))
    _no_grid_x(ax)
    return fig


def top_products_bar(df: pd.DataFrame, n: int = 10, by: str = "Quantity"):
    t = df[~df["IsReturn"]].groupby("Description")[by].sum().nlargest(n).sort_values()
    fig, ax = _fig(9, 0.38 * n + 1)
    ax.barh(t.index, t.values, color=SERIES[0], height=0.6)
    for i, v in enumerate(t.values):
        ax.text(v, i, f" {v:,.0f}", va="center", fontsize=8, color=TEXT)
    ax.set_title(f"Top {n} products by {by.lower()}")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, t.max() * 1.15)
    return fig


def top_items_bar(counts: pd.Series, n: int = 15, total: int | None = None):
    """Most frequent items of a basket file (counts = transactions per item)."""
    t = counts.nlargest(n).sort_values()
    fig, ax = _fig(9, 0.36 * len(t) + 1)
    ax.barh(t.index, t.values, color=SERIES[0], height=0.6)
    for i, v in enumerate(t.values):
        share = f"  ({v / total:.1%})" if total else ""
        ax.text(v, i, f" {v:,}{share}", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, t.max() * 1.2)
    ax.set_title(f"Top {len(t)} items by number of transactions")
    ax.grid(axis="y", visible=False)
    return fig


def class_counts_bar(y: pd.Series, labels=("Active (0)", "Churned (1)"), title="Class counts"):
    c = y.astype(int).value_counts().sort_index()
    fig, ax = _fig(4.5, 3.4)
    ax.bar([labels[i] for i in c.index], c.values, color=[NORMAL, ANOMALY], width=0.55)
    for i, v in enumerate(c.values):
        ax.text(i, v, f"{v:,}\n({v / c.sum():.0%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, c.max() * 1.2)
    ax.set_title(title)
    _no_grid_x(ax)
    return fig


def country_pie(df: pd.DataFrame, top: int = 4):
    s = df[~df["IsReturn"]].groupby("Country")["Revenue"].sum().sort_values(ascending=False)
    s = pd.concat([s.iloc[:top], pd.Series({"Other": s.iloc[top:].sum()})])
    fig, ax = _fig(6.5, 3.6)
    colors = SERIES[:top] + [MUTED]
    pct = 100 * s / s.sum()
    wedges, _ = ax.pie(s.values, colors=colors, startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2))
    ax.legend(wedges, [f"{c}  {p:.1f}%" for c, p in zip(s.index, pct)],
              loc="center left", bbox_to_anchor=(1, 0.5), fontsize=10)
    ax.set_title("Revenue share by country")
    return fig


def pie_classes(y: pd.Series, labels=("Active", "Churned")):
    c = y.value_counts().sort_index()
    fig, ax = _fig(4.5, 4)
    ax.pie(c.values, labels=[labels[i] for i in c.index], colors=[NORMAL, ANOMALY],
           startangle=90, counterclock=False, autopct="%1.1f%%",
           wedgeprops=dict(edgecolor="white", linewidth=2), textprops=dict(color=TEXT))
    ax.set_title("Share of classes")
    return fig


def hist_qq(x: pd.Series, name: str):
    """Histogram on raw and log scale + Q-Q plot of the log values."""
    x = x.dropna()
    fig, axes = _fig(12, 3.6, ncols=3)
    axes[0].hist(x, bins=60, color=SERIES[0], edgecolor="white", linewidth=0.5)
    axes[0].set_title(f"{name} - raw")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("count (log)")
    lx = np.log1p(x)
    axes[1].hist(lx, bins=60, color=SERIES[0], edgecolor="white", linewidth=0.5)
    axes[1].set_title(f"log1p({name})")
    (osm, osr), (slope, inter, _) = stats.probplot(lx, dist="norm")
    axes[2].scatter(osm, osr, s=8, color=SERIES[0], alpha=0.5, edgecolor="none")
    axes[2].plot(osm, slope * np.asarray(osm) + inter, color=TEXT, linewidth=1.5)
    axes[2].set_title(f"Q-Q plot of log1p({name})")
    axes[2].set_xlabel("theoretical quantiles")
    axes[2].set_ylabel("sample quantiles")
    for ax in axes[:2]:
        _no_grid_x(ax)
    return fig


def correlation_heatmap(feat: pd.DataFrame, cols):
    c = np.log1p(feat[cols].clip(lower=0)).corr(method="spearman")
    fig, ax = _fig(6.5, 5.2)
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = c.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else TEXT)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
    ax.set_title("Feature correlation (Spearman)")
    return fig


# ---------------------------------------------------------------------------
# Outliers
# ---------------------------------------------------------------------------
def outlier_scatter(feat: pd.DataFrame, flags: pd.Series, x="Frequency", y="Monetary",
                    size="AvgOrderValue", title=None):
    fig, ax = _fig(7.5, 5)
    s = feat[size]
    sizes = 8 + 120 * (s.rank(pct=True) ** 3)
    n = ~flags
    ax.scatter(feat.loc[n, x], feat.loc[n, y], s=sizes[n], color=NORMAL, alpha=0.35,
               edgecolor="white", linewidth=0.5, label=f"Normal ({n.sum():,})")
    ax.scatter(feat.loc[flags, x], feat.loc[flags, y], s=sizes[flags], color=ANOMALY,
               alpha=0.85, edgecolor="white", linewidth=0.8, label=f"Outlier ({flags.sum():,})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"{x} (log)")
    ax.set_ylabel(f"{y} (log)")
    ax.set_title(title or f"{y} vs {x} - bubble size = {size}")
    ax.legend(loc="upper left")
    return fig


def score_plot(result, bins: int = 80):
    """Histogram of the anomaly score with the threshold as a vertical line."""
    fig, ax = _fig(8, 3.8)
    sc = result.score
    edges = np.histogram_bin_edges(sc, bins=bins)
    ax.hist(sc[sc <= result.threshold], bins=edges, color=NORMAL, edgecolor="white",
            linewidth=0.4, label="Normal")
    ax.hist(sc[sc > result.threshold], bins=edges, color=ANOMALY, edgecolor="white",
            linewidth=0.4, label=f"Outlier ({result.n_outliers:,})")
    ax.axvline(result.threshold, color=TEXT, linestyle="--", linewidth=1.5)
    ax.text(result.threshold, ax.get_ylim()[1] * 0.95, f"  threshold = {result.threshold:.2f}",
            va="top", fontsize=9, color=TEXT)
    ax.set_yscale("log")
    ax.set_xlabel("anomaly score")
    ax.set_ylabel("customers (log)")
    ax.set_title(f"Score plot - {result.method}")
    ax.legend(loc="upper right")
    _no_grid_x(ax)
    return fig


def outlier_counts_bar(table: pd.DataFrame):
    fig, ax = _fig(7, 3)
    t = table["outliers"].sort_values()
    ax.barh(t.index, t.values, color=SERIES[0], height=0.55)
    for i, v in enumerate(t.values):
        ax.text(v, i, f" {v:,}", va="center", fontsize=9)
    ax.set_xlim(0, t.max() * 1.15)
    ax.set_title("Customers flagged per method")
    ax.grid(axis="y", visible=False)
    return fig


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
def elbow_plot(el: pd.DataFrame, chosen_k: int | None = None):
    fig, axes = _fig(10, 3.6, ncols=2)
    axes[0].plot(el.index, el["SSE"], marker="o", markersize=7, color=SERIES[0])
    axes[0].set_title("Elbow method - SSE")
    axes[0].set_xlabel("k")
    axes[1].plot(el.index, el["silhouette"], marker="o", markersize=7, color=SERIES[0])
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("k")
    if chosen_k:
        for ax in axes:
            ax.axvline(chosen_k, color=TEXT_2, linestyle="--", linewidth=1)
    return fig


def dendrogram_plot(Z: np.ndarray, sample: int = 1500, k: int | None = None, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(sample, len(Z)), replace=False)
    L = _linkage(np.asarray(Z)[idx], method="ward")
    fig, ax = _fig(10, 4)
    _dendrogram(L, truncate_mode="lastp", p=30, ax=ax, color_threshold=None,
                above_threshold_color=SERIES[0], show_leaf_counts=True)
    if k:
        cut = (L[-k, 2] + L[-k + 1, 2]) / 2
        ax.axhline(cut, color=ANOMALY, linestyle="--", linewidth=1.5)
        ax.text(ax.get_xlim()[1], cut, f" cut → {k} clusters", va="bottom", ha="right", fontsize=9)
    ax.set_title(f"Hierarchical clustering dendrogram (Ward, sample of {len(idx):,})")
    ax.set_ylabel("merge distance")
    _no_grid_x(ax)
    return fig


def cluster_scatter(feat: pd.DataFrame, labels: np.ndarray, x="Recency", y="Monetary", title=None):
    fig, ax = _fig(7.5, 5)
    for c in np.unique(labels):
        m = labels == c
        ax.scatter(feat.loc[m, x] + 1, feat.loc[m, y], s=12, alpha=0.55,
                   color=SERIES[c % len(SERIES)], edgecolor="none",
                   label=f"Cluster {c} ({m.sum():,})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"{x} (days, log)")
    ax.set_ylabel(f"{y} (log)")
    ax.set_title(title or "Customer segments")
    ax.legend(loc="lower left", markerscale=2)
    return fig


def sse_compare_bar(table: pd.DataFrame, value="silhouette", title=None):
    """Grouped bars: rows = scaling, columns = method."""
    fig, ax = _fig(8, 3.8)
    n = len(table.columns)
    w = 0.8 / n
    x = np.arange(len(table.index))
    for i, col in enumerate(table.columns):
        ax.bar(x + i * w - 0.4 + w / 2, table[col], width=w - 0.02, color=SERIES[i], label=col)
        for xi, v in zip(x, table[col]):
            ax.text(xi + i * w - 0.4 + w / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, table.index)
    ax.set_ylabel(value)
    ax.set_title(title or f"Effect of scaling on clustering ({value})")
    ax.set_ylim(0, table.to_numpy().max() * 1.15)
    ax.legend(ncols=min(n, 5), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    _no_grid_x(ax)
    return fig


# ---------------------------------------------------------------------------
# Association rules
# ---------------------------------------------------------------------------
def _short(s: str, n=38):
    return s if len(s) <= n else s[: n - 1] + "…"


def rules_bar(rules_fmt: pd.DataFrame, n: int = 10, by: str = "lift"):
    r = rules_fmt.nlargest(n, by).iloc[::-1]
    labels = [f"{_short(a)}  →  {_short(c)}" for a, c in zip(r.iloc[:, 0], r.iloc[:, 1])]
    fig, ax = _fig(10, 0.42 * len(r) + 1.2)
    ax.barh(labels, r[by], color=SERIES[0], height=0.6)
    for i, (v, conf) in enumerate(zip(r[by], r["confidence"])):
        ax.text(v, i, f" {v:.2f}  (conf {conf:.0%})", va="center", fontsize=8)
    ax.set_xlim(0, r[by].max() * 1.25)
    ax.set_title(f"Top {len(r)} association rules by {by}")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    return fig


def support_confidence_scatter(rules: pd.DataFrame):
    fig, ax = _fig(7, 4.5)
    sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="Blues",
                    s=40, edgecolor=SERIES[0], linewidth=0.6)
    fig.colorbar(sc, ax=ax, label="lift")
    ax.set_xlabel("support")
    ax.set_ylabel("confidence")
    ax.set_title("Rules: support vs confidence (colour = lift)")
    return fig


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def confusion_plot(cm: np.ndarray, title: str, labels=("Active", "Churned"), ax=None):
    own = ax is None
    if own:
        fig, ax = _fig(3.8, 3.4)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() * 0.6 else TEXT)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    ax.grid(False)
    return ax.figure


def confusion_grid(results):
    n = len(results)
    fig, axes = _fig(3.4 * n, 3.4, ncols=n)
    for ax, r in zip(np.atleast_1d(axes), results):
        confusion_plot(r.cm, r.name, ax=ax)
    return fig


def roc_curves(results):
    fig, ax = _fig(6, 5)
    for i, r in enumerate(results):
        ax.plot(*r.roc, color=SERIES[i], label=f"{r.name} (AUC {r.metrics['AUC']:.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right")
    return fig


def pr_curves(results, base_rate: float | None = None):
    fig, ax = _fig(6, 5)
    for i, r in enumerate(results):
        ax.plot(*r.pr, color=SERIES[i], label=f"{r.name} (AP {r.metrics['AP (PR-AUC)']:.3f})")
    if base_rate is not None:
        ax.axhline(base_rate, color=MUTED, linestyle="--", linewidth=1, label=f"Baseline ({base_rate:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves")
    ax.legend(loc="lower left")
    return fig


def metrics_bar(table: pd.DataFrame, metrics=("Precision", "Recall", "F1", "AUC")):
    fig, ax = _fig(10, 4)
    n = len(table.index)
    w = 0.8 / n
    x = np.arange(len(metrics))
    for i, model in enumerate(table.index):
        vals = table.loc[model, list(metrics)]
        ax.bar(x + i * w - 0.4 + w / 2, vals, width=w - 0.02, color=SERIES[i], label=model)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison")
    ax.legend(ncols=min(n, 5), loc="upper center", bbox_to_anchor=(0.5, -0.08))
    _no_grid_x(ax)
    return fig


def feature_importance_bar(pipe, top: int = 12):
    model = pipe.named_steps["model"]
    names = pipe.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    imp = pd.Series(model.feature_importances_, index=names).nlargest(top).iloc[::-1]
    fig, ax = _fig(7, 0.35 * len(imp) + 1)
    ax.barh(imp.index, imp.values, color=SERIES[0], height=0.6)
    ax.set_title("Random Forest - feature importance")
    ax.grid(axis="y", visible=False)
    return fig
