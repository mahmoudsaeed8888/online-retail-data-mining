"""
make_report.py - builds Data_Mining_Report.pdf (report Sections 1-4).

Fill in the cover details below, then run:   python make_report.py
Requires: reportlab, fonttools (pip install reportlab fonttools)
Run analysis.ipynb first: the report reads figures/ and results/.
"""
import json
import re
from html import escape
from pathlib import Path

import pandas as pd
from fontTools.ttLib import TTFont as FTFont
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Preformatted, Spacer, Table,
                                TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

# ---- Cover details (edit these) ---------------------------------------------
STUDENT_NAME = "________________________"
STUDENT_ID = "________________________"
INSTRUCTOR = "________________________"
COURSE = "Data Mining"
DATE = "December 2026"

ROOT = Path(__file__).parent
FIG, RES = ROOT / "figures", ROOT / "results"
OUT = ROOT / "Data_Mining_Report.pdf"

# ---- Fonts --------------------------------------------------------------------
FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Arial", FONTS / "arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", FONTS / "arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Italic", FONTS / "ariali.ttf"))
pdfmetrics.registerFont(TTFont("Arial-BoldItalic", FONTS / "arialbi.ttf"))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold",
                              italic="Arial-Italic", boldItalic="Arial-BoldItalic")
pdfmetrics.registerFont(TTFont("Consolas", FONTS / "consola.ttf"))
CODE_GLYPHS = set(FTFont(FONTS / "consola.ttf").getBestCmap())

BLUE, DARK, GREY, LIGHT = "#1757ac", "#191919", "#666666", "#eef4fc"

# ---- Styles -------------------------------------------------------------------
S = {
    "title": ParagraphStyle("title", fontName="Arial-Bold", fontSize=26, leading=32,
                            textColor=DARK, alignment=TA_CENTER, spaceAfter=10),
    "subtitle": ParagraphStyle("subtitle", fontName="Arial", fontSize=14, leading=18,
                               textColor=GREY, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", keepWithNext=1, fontName="Arial-Bold", fontSize=18, leading=22,
                         textColor=BLUE, spaceBefore=4, spaceAfter=10),
    "h2": ParagraphStyle("h2", keepWithNext=1, fontName="Arial-Bold", fontSize=13, leading=17,
                         textColor=DARK, spaceBefore=12, spaceAfter=6),
    "h3": ParagraphStyle("h3", keepWithNext=1, fontName="Arial-Bold", fontSize=10.5, leading=14,
                         textColor=DARK, spaceBefore=8, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="Arial", fontSize=10, leading=14.5,
                           textColor=DARK, spaceAfter=6),
    "bullet": ParagraphStyle("bullet", fontName="Arial", fontSize=10, leading=14,
                             textColor=DARK, leftIndent=14, bulletIndent=4, spaceAfter=3),
    "caption": ParagraphStyle("caption", fontName="Arial-Italic", fontSize=8.5, leading=11,
                              textColor=GREY, spaceBefore=3, spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="Arial", fontSize=8, leading=10, textColor=DARK),
    "cellh": ParagraphStyle("cellh", fontName="Arial-Bold", fontSize=8, leading=10, textColor=DARK),
    "code": ParagraphStyle("code", fontName="Consolas", fontSize=7, leading=8.6,
                           textColor=DARK, backColor="#f6f8fa", borderPadding=4,
                           spaceBefore=2, spaceAfter=8),
    "toc1": ParagraphStyle("toc1", fontName="Arial-Bold", fontSize=11, leading=18),
    "toc2": ParagraphStyle("toc2", fontName="Arial", fontSize=10, leading=15, leftIndent=16),
}
CONTENT_W = A4[0] - 4 * cm


# ---- Document with table of contents -------------------------------------------
class ReportDoc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                         topMargin=2.2 * cm, bottomMargin=2 * cm,
                         title="Online Retail II - Data Mining Project Report",
                         author=STUDENT_NAME.strip("_ ") or "Student")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("cover", [frame]),
                               PageTemplate("normal", [frame], onPage=self._decorate)])

    def _decorate(self, canv, doc):
        canv.saveState()
        canv.setFont("Arial", 8)
        canv.setFillColor(colors.HexColor(GREY))
        canv.drawString(2 * cm, A4[1] - 1.3 * cm, "Online Retail II – Data Mining Project")
        canv.drawRightString(A4[0] - 2 * cm, A4[1] - 1.3 * cm, COURSE)
        canv.setStrokeColor(colors.HexColor("#e6e6e6"))
        canv.line(2 * cm, A4[1] - 1.45 * cm, A4[0] - 2 * cm, A4[1] - 1.45 * cm)
        canv.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canv.restoreState()

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            level = 0 if f.style.name == "h1" else 1
            key = f"h{self.seq.nextf('heading')}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(f.getPlainText(), key, level=level, closed=level > 0)
            self.notify("TOCEntry", (level, f.getPlainText(), self.page, key))


# ---- Helpers ----------------------------------------------------------------------
story = []
P = lambda text, style="body": story.append(Paragraph(text, S[style]))
H1 = lambda t: P(t, "h1")
def H2(t):
    story.append(CondPageBreak(7 * cm))  # never leave a heading alone at the bottom of a page
    P(t, "h2")


def H3(t):
    story.append(CondPageBreak(3.5 * cm))
    P(t, "h3")


def keep(flowables):
    """Append flowables as one block; pull a heading just before them into the block."""
    lead = []
    while story and isinstance(story[-1], Paragraph) and story[-1].style.name in ("h2", "h3"):
        lead.insert(0, story.pop())
    story.append(KeepTogether(lead + list(flowables)))


def bullets(items):
    for it in items:
        story.append(Paragraph(it, S["bullet"], bulletText="•"))
    story.append(Spacer(1, 4))


def table(rows, widths=None, header=True, zebra=True, font=8):
    """rows: list of lists of str (first row = header)."""
    cell = ParagraphStyle("c", parent=S["cell"], fontSize=font, leading=font + 2)
    cellh = ParagraphStyle("ch", parent=S["cellh"], fontSize=font, leading=font + 2)
    data = [[Paragraph(str(v), cellh if (header and i == 0) else cell) for v in r]
            for i, r in enumerate(rows)]
    if widths:
        widths = [w * CONTENT_W for w in widths]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#e6e6e6")),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#cce3fd")),
               ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#84b9f3"))]
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f9fc")))
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 8))


def df_rows(df, index=True, fmt="{:,.3f}", index_name=""):
    cols = ([index_name or (df.index.name or "")] if index else []) + [str(c) for c in df.columns]
    rows = [cols]
    for idx, r in df.iterrows():
        vals = [f"{int(v):,}" if isinstance(v, float) and float(v).is_integer() and abs(v) >= 2 else
                fmt.format(v) if isinstance(v, float) else (f"{v:,}" if isinstance(v, int) else escape(str(v)))
                for v in r.tolist()]
        rows.append(([escape(str(idx))] if index else []) + vals)
    return rows


_fig_no = [0]


def figure(name, caption, width=1.0, max_h=11.5 * cm):
    path = next(p for p in [FIG / f"{name}.png", FIG / f"{name}.jpg"] if p.exists())
    w_px, h_px = PILImage.open(path).size
    w = CONTENT_W * width
    h = w * h_px / w_px
    if h > max_h:
        w, h = w * max_h / h, max_h
    _fig_no[0] += 1
    img = Image(str(path), width=w, height=h)
    keep([img, Paragraph(f"<b>Figure {_fig_no[0]}.</b> {caption}", S["caption"])])


def figure_pair(a, b, caption):
    imgs = []
    for name in (a, b):
        path = FIG / f"{name}.png"
        w_px, h_px = PILImage.open(path).size
        w = CONTENT_W * 0.49
        imgs.append(Image(str(path), width=w, height=w * h_px / w_px))
    _fig_no[0] += 1
    t = Table([imgs], colWidths=[CONTENT_W * 0.5] * 2)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    keep([t, Paragraph(f"<b>Figure {_fig_no[0]}.</b> {caption}", S["caption"])])


def code_block(text):
    # Replace characters Consolas cannot draw (emoji used as GUI icons) with a blank
    text = "".join(ch if ord(ch) in CODE_GLYPHS or ch in "\n\t" else "" for ch in text)
    text = text.replace("\t", "    ")
    story.append(Preformatted(text.rstrip() + "\n", S["code"], maxLineLength=118, newLineChars="      "))


# =====================================================================================
# COVER
# =====================================================================================
story.append(Spacer(1, 4.5 * cm))
P("Online Retail II", "title")
P("Customer &amp; Basket Analytics with Data Mining", "subtitle")
story.append(Spacer(1, 0.6 * cm))
P("Outlier Detection · Clustering · Association Rules · Classification", "subtitle")
story.append(Spacer(1, 3 * cm))
cover = [["Course", COURSE], ["Student name", STUDENT_NAME], ["Student ID", STUDENT_ID],
         ["Instructor", INSTRUCTOR], ["Date", DATE]]
ct = Table([[Paragraph(f"<b>{a}</b>", S["body"]), Paragraph(b, S["body"])] for a, b in cover],
           colWidths=[4 * cm, 9 * cm], hAlign="CENTER")
ct.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#e6e6e6")),
                        ("TOPPADDING", (0, 0), (-1, -1), 6)]))
story.append(ct)
story.append(Spacer(1, 3 * cm))
P("Dataset: Online Retail II, UCI Machine Learning Repository (id 502), CC BY 4.0", "caption")
story.append(NextPageTemplate("normal"))
story.append(PageBreak())

story.append(Paragraph("Contents", ParagraphStyle("tochead", parent=S["h2"])))
toc = TableOfContents()
toc.levelStyles = [S["toc1"], S["toc2"]]
story.append(toc)
story.append(PageBreak())

# =====================================================================================
# SECTION 1
# =====================================================================================
H1("Section 1 – Problem Domain and Objectives")
H2("1.1 Problem domain")
P("The project is in <b>retail and customer analytics</b> for an e-commerce business. The data comes from a "
  "UK-based online store that sells unique all-occasion gift-ware. Many of its customers are wholesalers. "
  "The dataset contains every transaction between <b>01 Dec 2009 and 09 Dec 2011</b>.")
table([["Property", "Value"],
       ["Source", "UCI Machine Learning Repository – Online Retail II (id 502)"],
       ["Size", "1,067,371 invoice lines × 8 columns (two Excel sheets: 2009-2010 and 2010-2011)"],
       ["Columns", "Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country"],
       ["Entities", "53,628 invoices · 5,942 customers · 43 countries · ≈ 5,000 products"],
       ["Special codes", "Invoice starting with <b>C</b> = cancellation; non-product codes such as POST, M, BANK CHARGES"]],
      widths=[0.2, 0.8])

H2("1.2 Business objective")
P("The analysis supports four decisions of the marketing and sales team:")
bullets([
    "<b>Who are our unusual customers?</b> Find extreme customers (very large wholesalers, abnormal accounts) "
    "and unusual sales days. These can become key accounts, or they may need to be checked.",
    "<b>Which customer segments exist?</b> Group customers by behaviour so that each segment gets a different campaign.",
    "<b>Which products are bought together?</b> Cross-selling, \"frequently bought together\" recommendations and bundles.",
    "<b>Which customers are about to leave?</b> Predict churn so that a retention offer reaches the right customers "
    "before they are lost.",
])

H2("1.3 Techniques chosen and why they fit the data")
table([["Topic", "Methods", "Why it fits this data"],
       ["Outlier detection", "Standard-Deviation (mean ± kσ), IQR (Tukey fences), Z-Score; extras: "
        "Mahalanobis distance, Isolation Forest; ±3σ control limits on daily sales",
        "Spending is extremely right-skewed (a few wholesalers spend 100× the median). Detecting and "
        "understanding these customers is a business question, not only a cleaning step."],
       ["Clustering", "K-means, Hierarchical (Ward)",
        "RFM (Recency, Frequency, Monetary) is the standard retail segmentation framework, and every customer "
        "can be described by these numeric features."],
       ["Association rules", "Apriori",
        "The data is naturally transactional: one invoice = one basket of products."],
       ["Classification", "Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes",
        "A churn label (no purchase in the next 90 days) can be derived from the data with a time cutoff, "
        "which gives a realistic, leakage-free supervised problem."]],
      widths=[0.17, 0.36, 0.47])
story.append(PageBreak())

# =====================================================================================
# SECTION 2
# =====================================================================================
H1("Section 2 – Project Steps Summary")
P("All logic lives in <font name='Consolas'>retail_mining.py</font> and all figures in "
  "<font name='Consolas'>retail_plots.py</font>. The notebook <font name='Consolas'>analysis.ipynb</font> "
  "runs the full analysis, and the Streamlit GUI <font name='Consolas'>app.py</font> calls the same functions.")

H2("2.1 Data cleaning and preprocessing")
H3("Missing values")
bullets([
    "Inspected with <font name='Consolas'>isnull().sum()</font> and the percentage per column: "
    "<b>Customer ID 22.8 %</b> (243,007 rows) and <b>Description 0.4 %</b> (4,382 rows); no other column has missing values.",
    "<b>Customer ID</b> cannot be imputed (it is an identifier). The rows are valid sales, so they are kept for the "
    "time series and the baskets and are dropped only from the customer-level table.",
    "<b>Description</b> is imputed with the most frequent description of the same StockCode. The 361 rows that are still "
    "empty are price-0 stock adjustments and are dropped.",
    "<b>AvgDaysBetweenOrders</b> (customer table) is undefined for 1,613 one-time buyers and is imputed with "
    "<font name='Consolas'>SimpleImputer(strategy='median')</font>; the median is used because the feature is skewed.",
])
H3("Irrelevant variables, duplicates, inconsistent entries, data errors")
bullets([
    "No column is constant. ID-like columns (Invoice, StockCode, Customer ID) are kept only as keys and are never "
    "used as model features.",
    "Non-product records (postage, carriage, bank charges, Amazon fees, manual adjustments, gift vouchers, tests) are removed.",
    "<b>34,335 duplicate rows</b> are detected with <font name='Consolas'>duplicated()</font> and dropped.",
    "Whitespace is stripped, descriptions are upper-cased and repeated spaces collapsed. Country names are unified: "
    "EIRE → Ireland, RSA → South Africa, Unspecified / European Community → Unknown.",
    "<b>Clear data errors only:</b> price ≤ 0, negative quantity on a normal (non-C) invoice, and purchase lines "
    "that were exactly reversed by a later cancellation, e.g. the 80,995-unit order cancelled minutes later.",
    "<b>Unusual but valid records (big wholesale orders) are kept</b>, because they are what the outlier detection looks for.",
])

# Cleaning log (recomputed so the numbers are always correct)
import retail_mining as rm  # noqa: E402
_raw = rm.load_default(ROOT / "data")
_df, _log = rm.clean_transactions(_raw)
table([["Step", "Rows before", "Rows after", "Removed"]] +
      [[escape(r.step), f"{r.rows_before:,}", f"{r.rows_after:,}", f"{r.rows_removed:,}"]
       for r in _log.itertuples()],
      widths=[0.5, 0.17, 0.17, 0.16])
P(f"Result: <b>{len(_df):,} clean rows</b> ({len(_df) / len(_raw):.1%} of the raw data), including "
  f"{int(_df['IsReturn'].sum()):,} genuine return lines that are kept for the return-rate feature.")

H3("Logical arrangement – customer-level table")
P("Outlier detection, clustering and classification need one row per customer (samples in rows, features in "
  "columns, <font name='Consolas'>Customer ID</font> as the index). The table has 5,839 customers:")
table([["Feature", "Definition"],
       ["Recency", "days since the last purchase"], ["Frequency", "number of distinct invoices"],
       ["Monetary", "total spend (£)"], ["Tenure", "days since the first purchase"],
       ["AvgOrderValue", "Monetary / Frequency"], ["UniqueProducts", "number of different products bought"],
       ["AvgDaysBetweenOrders", "average gap between orders (median-imputed for one-time buyers)"],
       ["ReturnRate", "returned lines / purchased lines"], ["Country", "most frequent country (categorical)"]],
      widths=[0.28, 0.72])
H3("Scaling, normalisation and encoding")
bullets([
    "Two versions of the data are kept: <b>unscaled</b> and <b>scaled</b> (StandardScaler and MinMaxScaler; "
    "for skewed features also log1p + StandardScaler). The effect of scaling is compared in Section 4.7.",
    "<b>Country</b> is one-hot encoded inside a <font name='Consolas'>ColumnTransformer</font> (rare countries are "
    "grouped as \"infrequent\"). LabelEncoder is shown as an alternative.",
    "For association rules, each country's invoices are turned into a <b>one-hot basket table</b> "
    "(invoice × product, True/False).",
])

H2("2.2 Methods used")
table([["Task", "Input X", "Method(s) and parameters", "Output / evaluation"],
       ["Outliers", "Recency, Frequency, Monetary, AvgOrderValue, UniqueProducts",
        "Std: |x − μ| > 3σ (raw); IQR: outside Q1 − 1.5·IQR … Q3 + 1.5·IQR; Z-Score: |z| > 3 on log1p values; "
        "Mahalanobis (χ², α = 0.001); Isolation Forest (2 %)",
        "flag + anomaly score per customer, score histogram with threshold, agreement (Jaccard) between methods"],
       ["Time series", "daily revenue", "30-day rolling mean ± 3 rolling σ (control chart)", "out-of-control days"],
       ["Clustering", "log1p + standardised RFM", "K-means (k = 4, n_init = 10); Agglomerative, Ward linkage",
        "cluster label, SSE, silhouette, elbow curve, dendrogram"],
       ["Association rules", "one-hot basket per country", "Apriori (min_support 0.05, min_confidence 0.5, max_len 3)",
        "frequent itemsets, rules with support / confidence / lift"],
       ["Classification", "8 numeric features + Country before the cutoff (2011-09-11)",
        "Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes; stratified 75/25 split + 5-fold CV",
        "class + probability; confusion matrix, Precision, Recall, F1, Accuracy, ROC-AUC, PR-AUC"]],
      widths=[0.14, 0.22, 0.36, 0.28])
P("<b>Churn label without leakage.</b> The cutoff is the last date in the data minus 90 days. Features are "
  "computed only from transactions <i>before</i> the cutoff. A customer is labelled <b>churned (1)</b> if they "
  "place no order in the 90 days <i>after</i> it. The result is 5,248 customers with a churn rate of 56.5 %, so the "
  "classes are reasonably balanced, and the models also use <font name='Consolas'>class_weight='balanced'</font>.")

H2("2.3 GUI application")
P("<font name='Consolas'>streamlit run app.py</font> opens a web app with five pages. On each page the user picks "
  "the method and parameters, presses <b>Run</b>, and gets the result table (with CSV download), at least two "
  "plots and the evaluation metrics. The user can load the default dataset with one click or upload a CSV.")
table([["Page", "Methods", "Controls", "Evaluation shown"],
       ["Data overview", "cleaning pipeline", "–", "cleaning log, missing values, box plots, control chart"],
       ["Outlier detection", "Z-Score, Std, IQR, Mahalanobis, Isolation Forest", "threshold / k / α, features",
        "score histogram + threshold, scatter, method comparison"],
       ["Clustering", "K-means, Hierarchical", "k, scaling, features, linkage", "SSE, silhouette, elbow, dendrogram"],
       ["Association rules", "Apriori", "country, min_support, min_confidence, min_lift, max length",
        "support, confidence, lift; top-rules chart"],
       ["Classification", "5 classifiers", "churn window, test size, scaling, threshold",
        "confusion matrices, Precision/Recall/F1/AUC, ROC and PR curves"]],
      widths=[0.17, 0.25, 0.28, 0.30])
story.append(PageBreak())

# =====================================================================================
# SECTION 3 - SOURCE CODE
# =====================================================================================
H1("Section 3 – Source Code")
P("The code is shown below in the order it runs. The executed notebook with all outputs is also provided as "
  "<font name='Consolas'>analysis.html</font> / <font name='Consolas'>analysis.ipynb</font>. Emoji icons in the GUI "
  "labels are omitted in this listing.")

H2("3.1 Notebook – analysis.ipynb (code cells)")
nb = json.loads((ROOT / "analysis.ipynb").read_text(encoding="utf-8"))
for c in nb["cells"]:
    src = "".join(c["source"])
    if c["cell_type"] == "markdown":
        m = re.search(r"^#+\s*(.+)$", src, re.M)
        if m and (src.lstrip().startswith("#")):
            H3(escape(m.group(1).strip()))
    else:
        code_block(src)

for fname, title in [("retail_mining.py", "3.2 Core module – retail_mining.py"),
                     ("retail_plots.py", "3.3 Figures module – retail_plots.py"),
                     ("app.py", "3.4 GUI – app.py")]:
    story.append(PageBreak())
    H2(title)
    code_block((ROOT / fname).read_text(encoding="utf-8"))
story.append(PageBreak())

# =====================================================================================
# SECTION 4 - VISUALISATIONS AND COMPARISON TABLES
# =====================================================================================
H1("Section 4 – Visualisations and Comparison Tables")

H2("4.1 Data quality")
figure("01_missing_values", "Missing values per column in the raw data.", 0.8)
figure("02_boxplots_before_after", "Box plots of Quantity and Price before and after cleaning (symlog scale). "
       "Negative prices and stock write-offs are removed. Large valid orders remain.")

H2("4.2 Exploratory visualisation")
figure("03_daily_revenue_control_chart", "Line plot: daily revenue with a 30-day rolling mean and ±3σ control "
       "limits. Seven days are out of control, all of them large wholesale days in the pre-Christmas season.")
figure("04_monthly_revenue", "Monthly revenue: strong seasonality with a peak in September–November.")
figure("05_top10_products_quantity", "Bar chart: top 10 products by quantity sold.", 0.9)
figure("06_top10_products_revenue", "Bar chart: top 10 products by revenue.", 0.9)
figure("07_hist_qq_monetary", "Histograms of customer Monetary value (raw and log1p) and a Q-Q plot of the log values. "
       "The raw values are extremely right-skewed; after the log transform the distribution is close to normal.")
figure("08_hist_qq_line_revenue", "Histograms and Q-Q plot of the revenue per invoice line.")
figure("09_country_pie", "Pie (donut) chart: revenue share by country. The UK accounts for 85 % of revenue.", 0.7)
figure("10_boxplots_customer_features", "Box plots of the customer features (log scale); orange points are potential outliers.")
figure("11_correlation_heatmap", "Spearman correlation of the customer features. Frequency, Monetary and "
       "UniqueProducts are strongly correlated.", 0.65)

H2("4.3 Outlier detection")
out = pd.read_csv(RES / "outlier_comparison.csv", index_col=0)
P("<b>Table 1.</b> Customers flagged per method and pairwise agreement (Jaccard index of the flagged sets; 1 = identical).")
table(df_rows(out.rename(columns=lambda c: c.replace("J vs ", "J: ")), fmt="{:.2f}", index_name="Method"),
      widths=[0.25, 0.1, 0.09] + [0.112] * 5, font=7.5)
figure("12_outliers_per_method", "Number of customers flagged by each method.", 0.75)
figure_pair("13_score_plot_zscore", "14_score_plot_std",
            "Score plots: histogram of the anomaly score with the threshold as a vertical line – Z-Score on log "
            "values (left) and the Standard-Deviation method (right).")
figure_pair("15_score_plot_iqr", "16_score_plot_mahalanobis",
            "Score plots for the IQR method (left) and the Mahalanobis distance (right).")
figure_pair("17_scatter_zscore_outliers", "18_scatter_iqr_outliers",
            "Bubble plots of Monetary vs Frequency coloured by normal / outlier; bubble size = average order value. "
            "Z-Score (left) flags both tails, while IQR (right) flags a large part of the upper range.")
figure("19_class_counts_outliers", "Class counts: normal vs outlier customers (Z-Score).", 0.45)
P("<b>Discussion.</b> The IQR rule over-flags (≈ 18 %) because the upper fence is low for such skewed data. "
  "The raw ±3σ rule (≈ 3 %) is itself inflated by the extreme customers. The <b>Z-Score on log values</b> (≈ 2 %) "
  "agrees best with the multivariate methods (Jaccard ≈ 0.5) and flags both huge wholesalers and abnormally tiny "
  "accounts. 83 customers are flagged by all three required methods. They are genuine high-value wholesalers "
  "(e.g. £579 k from 145 orders), so they were kept and handled with log scaling rather than deleted.")

H2("4.4 Clustering")
figure("20_elbow_silhouette", "Elbow method (SSE) and silhouette for k = 2…10. The elbow is at k ≈ 4, and k = 4 "
       "has the best silhouette after the trivial k = 2.")
clu = pd.read_csv(RES / "clustering_comparison.csv", index_col=0)
P("<b>Table 2.</b> K-means vs Hierarchical clustering (k = 4, log + standardised RFM).")
table(df_rows(clu, index_name="Method"), widths=[0.4, 0.3, 0.3])
prof = pd.read_csv(RES / "kmeans_profile.csv", index_col=0)
names = ["Lost / one-time buyers", "New / recent small buyers", "Lapsing regulars", "Champions"]
P("<b>Table 3.</b> K-means segment profile (medians) and the business action for each segment.")
rows = [["Cluster", "Segment", "Customers", "Share %", "Recency", "Frequency", "Monetary £", "Action"]]
actions = ["low-cost win-back e-mail", "onboarding, 2nd-order coupon", "targeted retention offer",
           "loyalty programme, early access"]
for i, r in prof.iterrows():
    rows.append([str(i), names[i], f"{int(r.Customers):,}", f"{r['Share %']:.1f}", f"{r.Recency:.0f}",
                 f"{r.Frequency:.0f}", f"{r.Monetary:,.0f}", actions[i]])
table(rows, widths=[0.08, 0.2, 0.1, 0.08, 0.09, 0.1, 0.11, 0.24])
figure_pair("21_kmeans_scatter", "22_hierarchical_scatter",
            "Customer segments in the Recency–Monetary plane: K-means (left) and Hierarchical Ward (right).")
figure("23_dendrogram", "Hierarchical clustering dendrogram (Ward linkage, random sample of 1,500 customers) "
       "with the cut that gives 4 clusters.")
P("<b>Discussion.</b> K-means has a lower SSE (4,881 vs 5,888) and a higher silhouette (0.36 vs 0.31). "
  "Ward clustering isolates a small VIP group of 276 customers (median £11.5 k), which matches the outlier analysis.")

H2("4.5 Association rules (Apriori)")
fr = pd.read_csv(RES / "rules_france.csv")
P(f"<b>Table 4.</b> Top 10 rules for France (583 baskets; min_support 0.05, min_confidence 0.5): "
  f"101 frequent itemsets and {len(fr)} rules, sorted by lift.")
table(df_rows(fr.head(10), index=False, fmt="{:.3f}"), widths=[0.33, 0.33, 0.11, 0.12, 0.11], font=7.5)
figure("24_rules_france_lift", "Top 10 rules ordered by lift (France).")
figure("25_rules_france_confidence", "Top 10 rules ordered by confidence (France).")
figure("26_rules_support_confidence", "All rules: support vs confidence, coloured by lift.", 0.7)
de = pd.read_csv(RES / "rules_germany.csv")
P(f"<b>Table 5.</b> Top 5 rules for Germany (742 baskets; min_support 0.04): {len(de)} rules.")
table(df_rows(de.head(5), index=False, fmt="{:.3f}"), widths=[0.33, 0.33, 0.11, 0.12, 0.11], font=7.5)
P("<b>Discussion.</b> The rules show colour variants and matching party sets: customers who buy one colour "
  "of the <i>Alarm Clock Bakelike</i> buy another colour 73–83 % of the time (lift 10–12), and the red-spotty "
  "paper plates, cups and napkins are bought as a set (confidence up to 98 %). These are direct inputs for "
  "\"frequently bought together\" recommendations and bundle pricing.")

H2("4.6 Classification – churn prediction")
figure_pair("27_churn_class_counts", "28_churn_pie",
            "Class counts and class shares: 43.5 % active vs 56.5 % churned customers.")
cls = pd.read_csv(RES / "classification_metrics.csv", index_col=0)
P("<b>Table 6.</b> Test-set results (1,312 customers, threshold 0.5). Best value per column in bold.")
rows = [["Model"] + list(cls.columns)]
for m, r in cls.iterrows():
    rows.append([m] + [f"<b>{v:.3f}</b>" if v == cls[c].max() else f"{v:.3f}" for c, v in r.items()])
table(rows, widths=[0.25] + [0.125] * 6)
cv = pd.read_csv(RES / "classification_cv.csv", index_col=0)
P("<b>Table 7.</b> 5-fold stratified cross-validation (mean over folds).")
table(df_rows(cv, index_name="Model"), widths=[0.28, 0.18, 0.18, 0.18, 0.18])
figure("29_confusion_matrices", "Confusion matrices of the five classifiers on the test set.")
figure_pair("31_roc_curves", "32_pr_curves",
            "ROC curves (left) and Precision–Recall curves (right) of all methods on the same axes.")
figure("33_metrics_bar", "Precision, Recall, F1 and AUC for each method.")
figure("30_rf_feature_importance", "Random Forest feature importance: Recency, Frequency / UniqueProducts and "
       "Tenure are the strongest churn signals.", 0.7)
P("<b>Discussion.</b> All models reach AUC ≈ 0.77–0.79, and the low cross-validation standard deviation shows "
  "that the results are stable. Logistic Regression and Random Forest have the best AUC and PR-AUC, while "
  "KNN and Naive Bayes have the best recall and F1: they catch more churners but raise more false alarms. "
  "Logistic Regression is recommended for the campaign because it has the best AUC and is easy to explain. "
  "The decision threshold can be tuned to the campaign budget.")

H2("4.7 Effect of scaling")
sc = pd.read_csv(RES / "scaling_effect_classification.csv", index_col=0)
P("<b>Table 8.</b> Test AUC with no scaling, StandardScaler and MinMaxScaler (log transform off).")
table(df_rows(sc, index_name="Model"), widths=[0.31, 0.23, 0.23, 0.23])
figure("34_scaling_effect_classification", "Effect of scaling on classification AUC.", 0.8)
scl = pd.read_csv(RES / "scaling_effect_clustering.csv")
P("<b>Table 9.</b> Clustering (k = 4, RFM) under each scaling. SSE is in the units of each version, so only "
  "the silhouette is comparable.")
rows = [["Scaling", "Method", "SSE", "Silhouette"]] + [
    [r.scaling, r.method, f"{r.SSE:,.1f}", f"{r.silhouette:.3f}"] for r in scl.itertuples()]
table(rows, widths=[0.25, 0.25, 0.3, 0.2])
figure("35_scaling_effect_clustering", "Silhouette by scaling method.", 0.8)
P("<b>Discussion.</b> Tree models are scale-invariant (identical AUC). KNN, which is distance-based, gains the "
  "most from scaling (0.772 → 0.786). For clustering, the <b>unscaled data gives a misleadingly high silhouette "
  "(0.93)</b>: Monetary dominates the distance and 5,764 of 5,839 customers fall into a single cluster. "
  "Only log + StandardScaler produces four balanced, meaningful segments.")

H2("4.8 GUI application")
figure("gui_1_overview", "GUI – data overview page: key figures and the cleaning steps.", 0.95)
figure("gui_2_outliers", "GUI – outlier detection: method, features and threshold, score histogram with the "
       "threshold, scatter and the flagged-customer table.", 0.95)
figure("gui_3_rules", "GUI – association rules: country, min_support, min_confidence, min_lift and the rule table.", 0.95)
figure("gui_4_classification", "GUI – classification: metrics table, confusion matrices, ROC and PR curves.", 0.95)

H2("4.9 Conclusions")
bullets([
    "<b>Cleaning</b> removed 5.5 % of the rows. Valid extreme customers were kept for the outlier analysis.",
    "<b>Outliers:</b> for skewed retail data, the Z-Score on log values is the most sensible of the three required "
    "methods. The flagged customers are mostly genuine wholesalers (key accounts), not errors.",
    "<b>Clustering:</b> four RFM segments (Lost, New, Lapsing, Champions). K-means beats hierarchical clustering on "
    "SSE and silhouette, and the log transform is essential.",
    "<b>Association rules:</b> strong cross-selling bundles with lift 6–14 support recommendations and bundle pricing.",
    "<b>Churn:</b> AUC ≈ 0.79 from purchase history alone. Recency is the main driver, and the model ranks customers "
    "so that the retention budget goes to the likely churners.",
])

doc = ReportDoc(OUT)
doc.multiBuild(story)
print("written", OUT)
