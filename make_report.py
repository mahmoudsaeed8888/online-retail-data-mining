"""
make_report.py - builds Data_Mining_Report.pdf (report Sections 1-4).

Edit the student names below, then run:   python make_report.py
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
STUDENTS = ["محمود سعيد العزب", "ياسين عادل محمد", "مريم اسامه محمد"]
COURSE = "Data Mining"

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
                         author=", ".join(STUDENTS))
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


def strip_arabic_comments(text):
    """Drop Arabic comments (Consolas has no Arabic glyphs); the code itself is kept."""
    import io, re, tokenize
    lines = text.splitlines(keepends=True)
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError):
        return text
    for t in reversed(toks):
        if t.type == tokenize.COMMENT and re.search("[\u0600-\u06FF]", t.string):
            r, c = t.start[0] - 1, t.start[1]
            lines[r] = lines[r][:c].rstrip() + "\n"
    out = [l for l, orig in zip(lines, text.splitlines(keepends=True))
           if l.strip() or not orig.strip()]
    return "".join(out)


def code_block(text):
    text = strip_arabic_comments(text)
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
def ar(text):
    """Shape Arabic letters and order them right-to-left for ReportLab."""
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(text))


cover = [["Course", COURSE]] + [[f"Student {i}", ar(n)] for i, n in enumerate(STUDENTS, 1)]
ct = Table([[Paragraph(f"<b>{a}</b>", S["body"]), Paragraph(b, S["body"])] for a, b in cover],
           colWidths=[4 * cm, 9 * cm], hAlign="CENTER")
ct.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#e6e6e6")),
                        ("TOPPADDING", (0, 0), (-1, -1), 6)]))
story.append(ct)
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
       ["Outlier detection", "Standard-Deviation (mean ± kσ), IQR (Tukey fences), Z-Score; "
        "±3σ control limits on daily sales",
        "Spending is extremely right-skewed (a few wholesalers spend 100× the median). Detecting and "
        "understanding these customers is a business question, not only a cleaning step."],
       ["Clustering", "K-means, Hierarchical (Ward)",
        "RFM (Recency, Frequency, Monetary) is the standard retail segmentation framework, and every customer "
        "can be described by these numeric features."],
       ["Association rules", "Apriori",
        "The data is naturally transactional: one invoice = one basket of products."],
       ["Classification", "Logistic Regression, Decision Tree, KNN",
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
    "Two versions of the data are kept: <b>unscaled</b> and <b>scaled</b> with StandardScaler "
    "(for the skewed RFM features: log1p + StandardScaler). The effect of scaling is compared in Section 4.6.",
    "<b>Country</b> is one-hot encoded inside a <font name='Consolas'>ColumnTransformer</font> (rare countries are "
    "grouped as \"infrequent\").",
    "For association rules, each country's invoices are turned into a <b>one-hot basket table</b> "
    "(invoice × product, True/False).",
])

H2("2.2 Methods used")
table([["Task", "Input X", "Method(s) and parameters", "Output / evaluation"],
       ["Outliers", "Recency, Frequency, Monetary, AvgOrderValue, UniqueProducts",
        "Std: |x − μ| > 3σ (raw); IQR: outside Q1 − 1.5·IQR … Q3 + 1.5·IQR; Z-Score: |z| > 3 on log1p values",
        "flag + anomaly score per customer, score histogram with threshold, number flagged per method"],
       ["Time series", "daily revenue", "30-day rolling mean ± 3 rolling σ (control chart)", "out-of-control days"],
       ["Clustering", "log1p + standardised RFM", "K-means (k = 4, n_init = 10); Agglomerative, Ward linkage",
        "cluster label, SSE, elbow curve"],
       ["Association rules", "one-hot basket per country", "Apriori (min_support 0.05, min_confidence 0.5, up to 3 items)",
        "frequent itemsets, rules with support / confidence / lift"],
       ["Classification", "8 numeric features + Country before the cutoff (2011-09-11)",
        "Logistic Regression, Decision Tree, KNN; stratified 75/25 train/test split",
        "class + probability; confusion matrix, Precision, Recall, F1, Accuracy, ROC curve + AUC, PR curve"]],
      widths=[0.14, 0.22, 0.36, 0.28])
P("<b>Churn label without leakage.</b> The cutoff is the last date in the data minus 90 days. Features are "
  "computed only from transactions <i>before</i> the cutoff. A customer is labelled <b>churned (1)</b> if they "
  "place no order in the 90 days <i>after</i> it. The result is 5,248 customers with a churn rate of 56.5 %, so the "
  "classes are reasonably balanced, and the models also use <font name='Consolas'>class_weight='balanced'</font>.")

H2("2.3 GUI application")
P("<font name='Consolas'>streamlit run app.py</font> opens a web app with four pages. On each page the user picks "
  "the method from a dropdown, sets its key parameters, presses <b>Run</b>, and gets the output table, two plots "
  "and the evaluation. The user can load the default dataset with one click or upload a CSV.")
table([["Page", "Methods (dropdown)", "Parameters", "Output table", "Plots", "Evaluation"],
       ["Outlier detection", "Z-Score, Std, IQR", "threshold / k", "flagged customers",
        "score histogram + threshold, scatter", "number and share of outliers"],
       ["Clustering", "K-means, Hierarchical", "k", "cluster label per customer", "cluster scatter, elbow curve", "SSE"],
       ["Association rules", "Apriori", "country, min_support, min_confidence", "rules",
        "top rules by lift and by confidence", "support, confidence, lift"],
       ["Classification", "Logistic Regression, Decision Tree, KNN", "test size", "predicted class + probability",
        "confusion matrix, ROC curve", "Accuracy, Precision, Recall, F1, AUC"]],
      widths=[0.14, 0.18, 0.15, 0.16, 0.2, 0.17], font=7.5)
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

H2("4.1 Data cleaning")
figure("01_boxplots_before_after", "Box plots of Quantity and Price before and after cleaning (symlog scale). "
       "Negative prices and stock write-offs are removed. Large valid orders remain.")

H2("4.2 Exploratory visualisation")
figure("02_daily_revenue_control_chart", "Line plot: daily revenue with a 30-day rolling mean and ±3σ control "
       "limits. Seven days are out of control, all of them large wholesale days in the pre-Christmas season.")
figure("03_top10_products", "Bar chart: top 10 products by quantity sold.", 0.9)
figure("04_hist_qq_monetary", "Histograms of customer Monetary value (raw and log1p) and a Q-Q plot of the log values. "
       "The raw values are extremely right-skewed; after the log transform the distribution is close to normal.")

H2("4.3 Outlier detection")
out = pd.read_csv(RES / "outlier_comparison.csv", index_col=0)
P("<b>Table 1.</b> Customers flagged by each method (5,839 customers).")
table(df_rows(out, fmt="{:.2f}", index_name="Method"), widths=[0.5, 0.25, 0.25])
figure("05_score_plot_zscore", "Score plot: histogram of the |z| score (log values) with the threshold as a vertical line.", 0.85)
figure("06_scatter_zscore_outliers", "Bubble plot of Monetary vs Frequency coloured by normal / outlier (Z-Score); "
       "bubble size = average order value.", 0.75)
P("<b>Discussion.</b> The IQR rule over-flags (≈ 18 %) because the upper fence is low for such skewed data. "
  "The raw ±3σ rule (≈ 3 %) is itself inflated by the extreme customers. The <b>Z-Score on log values</b> (≈ 2 %) "
  "flags both huge wholesalers and abnormally tiny accounts. The wholesalers are genuine high-value customers "
  "(e.g. £579 k from 145 orders), so they were kept and handled with log scaling rather than deleted.")

H2("4.4 Clustering")
figure("07_elbow_sse", "Elbow method: SSE for k = 2…10. The curve bends at k ≈ 4.", 0.7)
clu = pd.read_csv(RES / "clustering_comparison.csv", index_col=0)
P("<b>Table 2.</b> K-means vs Hierarchical clustering (k = 4, log + standardised RFM).")
table(df_rows(clu, index_name="Method"), widths=[0.5, 0.5])
figure_pair("08_kmeans_scatter", "09_hierarchical_scatter",
            "Customer segments in the Recency–Monetary plane: K-means (left) and Hierarchical Ward (right).")
P("<b>Discussion.</b> K-means has a lower SSE (4,881 vs 5,888), so its clusters are tighter. Both methods separate "
  "recent, frequent, high-spending customers from customers who bought once a long time ago.")

H2("4.5 Association rules (Apriori)")
fr = pd.read_csv(RES / "rules_france.csv")
P(f"<b>Table 3.</b> Top 10 rules for France (583 baskets; min_support 0.05, min_confidence 0.5): "
  f"101 frequent itemsets and {len(fr)} rules, sorted by lift.")
table(df_rows(fr.head(10), index=False, fmt="{:.3f}"), widths=[0.33, 0.33, 0.11, 0.12, 0.11], font=7.5)
figure("10_rules_lift", "Bar chart: top 10 rules ordered by lift (France).")
P("<b>Discussion.</b> The rules show colour variants and matching party sets: customers who buy one colour "
  "of the <i>Alarm Clock Bakelike</i> buy another colour 73–83 % of the time (lift 10–12), and the red-spotty "
  "paper plates, cups and napkins are bought as a set (confidence up to 98 %). These are direct inputs for "
  "\"frequently bought together\" recommendations and bundle pricing.")

H2("4.6 Classification – churn prediction")
figure("11_churn_pie", "Pie chart of the classes: 43.5 % active vs 56.5 % churned customers.", 0.45)
cls = pd.read_csv(RES / "classification_metrics.csv", index_col=0)
P("<b>Table 4.</b> Test-set results (1,312 customers, threshold 0.5). Best value per column in bold.")
rows = [["Model"] + list(cls.columns)]
for m, r in cls.iterrows():
    rows.append([m] + [f"<b>{v:.3f}</b>" if v == cls[c].max() else f"{v:.3f}" for c, v in r.items()])
table(rows, widths=[0.25] + [0.15] * 5)
figure("12_confusion_matrices", "Confusion matrices of the three classifiers on the test set.")
figure_pair("13_roc_curves", "14_pr_curves",
            "ROC curves (left) and Precision–Recall curves (right) of all methods on the same axes.")
figure("15_metrics_bar", "Precision, Recall, F1 and AUC for each method.")
P("<b>Discussion.</b> All three models reach AUC ≈ 0.77–0.79. Logistic Regression has the best AUC, accuracy and "
  "precision, while KNN has the best recall and F1: it catches more churners but raises more false alarms. "
  "Logistic Regression is recommended for the campaign because it has the best AUC and is easy to explain.")
sc = pd.read_csv(RES / "scaling_effect_classification.csv", index_col=0)
P("<b>Table 5.</b> Effect of scaling: test AUC without scaling and with StandardScaler (log transform off).")
table(df_rows(sc, index_name="Model"), widths=[0.4, 0.3, 0.3])
figure("16_scaling_effect_classification", "Effect of scaling on classification AUC.", 0.75)
scl = pd.read_csv(RES / "scaling_effect_clustering.csv")
P("<b>Table 6.</b> Effect of scaling on clustering (k = 4, RFM). SSE is in the units of each version, so the "
  "cluster sizes show the effect.")
rows = [["Scaling", "Method", "SSE", "Cluster sizes"]] + [
    [r.scaling, r.method, f"{r.SSE:,.1f}", r._4.strip("[]")] for r in scl.itertuples()]
table(rows, widths=[0.2, 0.2, 0.25, 0.35])
P("<b>Discussion.</b> The Decision Tree is scale-invariant (practically the same AUC). KNN, which is "
  "distance-based, gains the most from scaling (0.772 → 0.786). For clustering, without scaling Monetary dominates "
  "the distance and 5,764 of 5,839 customers fall into a single cluster. Only log + StandardScaler gives four "
  "balanced segments.")

H2("4.7 GUI application")
figure("gui_1_outliers", "GUI – outlier detection: method, threshold, score histogram with the threshold, scatter "
       "and the flagged-customer table.", 0.95)
figure("gui_2_clustering", "GUI – clustering: method, k, SSE, cluster scatter and elbow curve.", 0.95)
figure("gui_3_rules", "GUI – association rules: country, min_support, min_confidence, rules with support, "
       "confidence and lift.", 0.95)
figure("gui_4_classification", "GUI – classification: classifier, test size, metrics, confusion matrix and ROC curve.", 0.95)

H2("4.8 Conclusions")
bullets([
    "<b>Cleaning</b> removed 5.5 % of the rows. Valid extreme customers were kept for the outlier analysis.",
    "<b>Outliers:</b> for skewed retail data, the Z-Score on log values is the most sensible of the three "
    "methods. The flagged customers are mostly genuine wholesalers (key accounts), not errors.",
    "<b>Clustering:</b> four RFM segments chosen with the elbow method. K-means has a lower SSE than hierarchical "
    "clustering, and the log transform is essential.",
    "<b>Association rules:</b> strong cross-selling bundles with lift 6–12 support recommendations and bundle pricing.",
    "<b>Churn:</b> AUC ≈ 0.79 from purchase history alone; the model ranks customers so that the retention budget "
    "goes to the likely churners.",
])

doc = ReportDoc(OUT)
doc.multiBuild(story)
print("written", OUT)
