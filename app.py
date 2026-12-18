"""
AI-Powered Data Analysis Dashboard
Sqrock IT Solutions - Data Science Internship, Phase 2 (Task 2)

Run with:  streamlit run app.py

Sections
  1. Config & constants
  2. Generic helpers (types, formatting, plotting wrappers)
  3. Data loading & validation
  4. Data cleaning
  5. Insights engine (rule-based + optional LLM)
  6. Report generation
  7. Pages (Upload & Clean, Overview, Visualizations, Analytics,
            AI Insights, Filter & Search, Report)
  8. Main / navigation
"""

import html
import json
import os
import re
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------------
# 1. CONFIG & CONSTANTS
# ----------------------------------------------------------------------------
st.set_page_config(page_title="AI Data Analysis Dashboard", page_icon="📊", layout="wide")

MAX_FILE_MB = 50
LLM_MODEL = "claude-sonnet-5-5"  # change here if you use a different model
PAGES = [
    "Upload & Clean",
    "Overview",
    "Visualizations",
    "Analytics",
    "AI Insights",
    "Filter & Search",
    "Report",
]
AGGS = ["sum", "mean", "median", "count", "min", "max"]
METRIC_KEYWORDS = ("sales", "revenue", "amount", "profit", "price", "total",
                   "income", "cost", "score", "value")
FREQ_MAP = {"Day": "D", "Week": "W", "Month": "M", "Quarter": "Q", "Year": "Y"}
ROW_COUNT = "(row count)"

TEAL = "#0f9d8a"
TEAL_SCALE = ["#e3f6f3", "#7fd1c5", "#0f9d8a", "#0a5f55"]
PALETTE = [TEAL, "#2563eb", "#f59e0b", "#ef4444", "#8b5cf6", "#14b8a6", "#64748b", "#ec4899"]
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = PALETTE
px.defaults.color_continuous_scale = TEAL_SCALE

PAGE_ICONS = {
    "Upload & Clean": "📁", "Overview": "📋", "Visualizations": "📈", "Analytics": "🏆",
    "AI Insights": "🤖", "Filter & Search": "🔎", "Report": "📝",
}

st.markdown(
    """
    <style>
    :root {--navy:#0b1f2e; --teal:#0f9d8a; --bg:#f4f7fa; --ink:#12263a;
           --muted:#64748b; --line:#e2e8f0;}
    .stApp {background: var(--bg);}
    [data-testid="stHeader"] {background: transparent;}
    .block-container {padding-top: 2.2rem; max-width: 1250px;}
    h1, h2, h3 {letter-spacing: -0.3px; color: var(--ink);}

    /* ---------- sidebar ---------- */
    [data-testid="stSidebar"] {background: linear-gradient(180deg,#0b1f2e 0%,#0d2c3d 100%); border-right: none;}
    [data-testid="stSidebar"] * {color: #cfe0e8;}
    [data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.12);}
    .brand {display:flex; align-items:center; gap:.7rem; margin:.4rem 0 1.4rem 0;}
    .brand .logo {width:38px; height:38px; border-radius:10px; background:var(--teal);
                  display:flex; align-items:center; justify-content:center; font-size:1.3rem; color:#fff;}
    .brand .name {font-weight:700; font-size:1.15rem; color:#fff !important; line-height:1.1;}
    .brand .sub {font-size:.72rem; color:#8fb0c0 !important;}
    [data-testid="stSidebar"] div[role="radiogroup"] {gap: .2rem;}
    [data-testid="stSidebar"] label[data-testid="stRadioOption"],
    [data-testid="stSidebar"] label[data-baseweb="radio"] {
        width:100%; padding:.55rem .8rem; border-radius:10px; margin:0; cursor:pointer;
        transition: background .15s;}
    [data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child,
    [data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {display:none;}
    [data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover,
    [data-testid="stSidebar"] label[data-baseweb="radio"]:hover {background: rgba(255,255,255,.08);}
    [data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"],
    [data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {background: var(--teal);}
    [data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] *,
    [data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) * {color:#fff !important; font-weight:600;}
    .ds-card {background: rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.1);
              border-radius:12px; padding:.8rem .9rem; margin-top:.5rem;}
    .ds-card .lbl {font-size:.68rem; text-transform:uppercase; letter-spacing:.08em; color:#8fb0c0 !important;}
    .ds-card .val {font-weight:600; color:#fff !important; word-break:break-all;}
    .ds-card .meta {font-size:.8rem; color:#a9c3d0 !important;}

    /* ---------- page header ---------- */
    [data-testid="stMarkdownContainer"] p.pg-title, .pg-title {font-size:1.9rem; font-weight:700; color:var(--ink); margin:0; line-height:1.2;}
    [data-testid="stMarkdownContainer"] p.pg-sub, .pg-sub {color:var(--muted); margin:.15rem 0 1.2rem 0;}

    /* ---------- cards ---------- */
    [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stMetric"]) {
        background:#fff; border:1px solid var(--line); border-radius:14px;
        box-shadow: 0 1px 3px rgba(16,42,67,.06);}
    [data-testid="stMetricLabel"] p {color: var(--muted); font-size:.85rem;}
    [data-testid="stMetricValue"] {color: var(--ink); font-weight:700;}
    [data-testid="stPlotlyChart"] {background:#fff; border:1px solid var(--line); border-radius:14px;
        padding:.6rem; box-shadow: 0 1px 3px rgba(16,42,67,.06);}
    [data-testid="stExpander"] {background:#fff; border:1px solid var(--line); border-radius:12px;}
    [data-testid="stDataFrame"] {border:1px solid var(--line); border-radius:12px; overflow:hidden;}
    [data-testid="stFileUploaderDropzone"] {background:#fff; border:2px dashed #9bd4cb; border-radius:14px;}
    [data-testid="stAlert"] {border-radius:12px;}
    .stButton > button, .stDownloadButton > button {border-radius:10px; font-weight:600;}
    .stTabs [data-baseweb="tab-list"] {gap: .4rem; border-bottom: 1px solid var(--line);}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# 2. GENERIC HELPERS
# ----------------------------------------------------------------------------
def show_plot(fig, key=None):
    """Display a plotly figure (works across Streamlit versions)."""
    try:
        st.plotly_chart(fig, width="stretch", key=key, theme=None)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key, theme=None)


def _pretty_dates(df):
    """Show midnight-only datetime columns as plain dates (display only)."""
    cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if not cols:
        return df
    d = df.copy()
    for c in cols:
        s = d[c].dropna()
        if s.empty or (s.dt.normalize() == s).all():
            d[c] = d[c].dt.strftime("%Y-%m-%d")
    return d


def show_df(df, **kwargs):
    """Display a dataframe (works across Streamlit versions)."""
    df = _pretty_dates(df) if isinstance(df, pd.DataFrame) else df
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kwargs)


def fmt(x):
    """Human-friendly number formatting."""
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return "–"
    a = abs(x)
    if a >= 1e9:
        return f"{x / 1e9:.2f}B"
    if a >= 1e6:
        return f"{x / 1e6:.2f}M"
    if a >= 1e4:
        return f"{x / 1e3:.1f}K"
    if float(x).is_integer():
        return f"{int(x):,}"
    return f"{x:,.2f}"


def page_header(icon, title, subtitle):
    st.markdown(f"<p class='pg-title'>{icon} {title}</p><p class='pg-sub'>{subtitle}</p>",
                unsafe_allow_html=True)


def preview_html(html_str, height=700):
    """Embed the generated report (newer Streamlit: st.iframe, older: components)."""
    if hasattr(st, "iframe"):
        st.iframe(html_str, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(html_str, height=height, scrolling=True)


def kpi(col, label, value, help_text=None):
    with col:
        with st.container(border=True):
            st.metric(label, value, help=help_text)


def column_types(df):
    """Return (numeric, categorical, datetime) column lists."""
    num, cat, dt = [], [], []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            cat.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            num.append(c)
        elif pd.api.types.is_datetime64_any_dtype(s):
            dt.append(c)
        else:
            cat.append(c)
    return num, cat, dt


def looks_like_id(s):
    """Heuristic: identifier columns are not useful for analysis."""
    name = str(s.name).lower().strip()
    id_name = name == "id" or re.search(r"(^|[_\s])id$", name) is not None
    unique_int = (
        pd.api.types.is_integer_dtype(s) and len(s) > 20 and s.nunique() == len(s)
    )
    return id_name or unique_int


def analysis_numeric(df):
    num, _, _ = column_types(df)
    return [c for c in num if not looks_like_id(df[c])]


def pick_metric(nums):
    """Choose the most likely 'primary metric' column."""
    for kw in METRIC_KEYWORDS:
        for c in nums:
            if kw in c.lower():
                return c
    return nums[0] if nums else None


def default_index(options, preferred):
    return options.index(preferred) if preferred in options else 0


def period_series(df, dcol, col, freq, agg="sum"):
    """Aggregate `col` by time period of `dcol`; returns a Series on timestamps."""
    d = df.dropna(subset=[dcol])
    s = d.groupby(d[dcol].dt.to_period(freq))[col].agg(agg)
    s.index = s.index.to_timestamp()
    return s


def init_state():
    defaults = {
        "raw_df": None,
        "clean_df": None,
        "filtered_df": None,
        "cleaning_log": [],
        "source_name": None,
        "upload_sig": None,
        "conditions": [],
        "ai_text": None,
        "ai_source": None,
        "report_html": None,
        "use_filtered": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_dataset(df, name, sig):
    st.session_state.update(
        raw_df=df,
        clean_df=None,
        filtered_df=None,
        cleaning_log=[],
        source_name=name,
        upload_sig=sig,
        conditions=[],
        ai_text=None,
        report_html=None,
        use_filtered=False,
    )


def get_active_df():
    """Cleaned data, or the filtered subset if the user switched it on."""
    f = st.session_state.filtered_df
    if st.session_state.get("use_filtered") and f is not None and len(f) > 0:
        return f
    return st.session_state.clean_df


def data_banner(df):
    if df is not st.session_state.clean_df:
        st.info(f"🔎 Using filtered data: {len(df):,} of "
                f"{len(st.session_state.clean_df):,} rows.")


# ----------------------------------------------------------------------------
# 3. DATA LOADING & VALIDATION
# ----------------------------------------------------------------------------
def load_file(uploaded):
    """Read CSV / XLSX / JSON into a DataFrame with validation."""
    name = uploaded.name.lower()
    if uploaded.size / 1024**2 > MAX_FILE_MB:
        raise ValueError(f"File is larger than {MAX_FILE_MB} MB.")

    if name.endswith(".csv"):
        try:
            df = pd.read_csv(uploaded)
        except UnicodeDecodeError:
            uploaded.seek(0)
            df = pd.read_csv(uploaded, encoding="latin-1")
    elif name.endswith(".xlsx"):
        df = pd.read_excel(uploaded, engine="openpyxl")
    elif name.endswith(".json"):
        try:
            df = pd.read_json(uploaded)
        except ValueError:
            uploaded.seek(0)
            df = pd.json_normalize(json.load(uploaded))
    else:
        raise ValueError("Unsupported file type. Please upload CSV, XLSX or JSON.")

    if df.empty:
        raise ValueError("The file has no data rows.")

    # tidy column names and make them unique
    seen, new_cols = {}, []
    for c in df.columns:
        c = str(c).strip()
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    df.columns = new_cols
    return df


def make_sample_data(n=1200, seed=42):
    """Synthetic retail data (with deliberate dirt) so reviewers can try the app."""
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    category = rng.choice(["Electronics", "Furniture", "Clothing", "Groceries", "Sports"],
                          n, p=[0.28, 0.18, 0.24, 0.20, 0.10])
    base = {"Electronics": 600, "Furniture": 450, "Clothing": 120, "Groceries": 60, "Sports": 150}
    qty = rng.integers(1, 10, n)
    unit = np.array([base[c] for c in category]) * rng.uniform(0.7, 1.3, n)
    growth = 1 + (dates - dates.min()).days.to_numpy() / 730 * 0.4
    sales = (unit * qty * growth).round(2)
    discount = rng.choice([0, 0.05, 0.1, 0.15, 0.2, 0.3], n, p=[0.35, 0.2, 0.2, 0.1, 0.1, 0.05])
    profit = (sales * (0.25 - discount * 0.8) + rng.normal(0, sales * 0.03)).round(2)

    df = pd.DataFrame({
        "Order ID": np.arange(1001, 1001 + n),
        "Order Date": dates.strftime("%Y-%m-%d"),
        "Region": rng.choice(["North", "South", "East", "West"], n, p=[0.3, 0.25, 0.25, 0.2]),
        "Category": category,
        "Segment": rng.choice(["Consumer", "Corporate", "Home Office"], n, p=[0.5, 0.3, 0.2]),
        "Quantity": qty,
        "Sales": sales,
        "Discount": discount,
        "Profit": profit,
        "Rating": rng.normal(4, 0.6, n).clip(1, 5).round(1),
    })
    # inject realistic problems: missing values, outliers, duplicates
    df.loc[rng.choice(n, 60, replace=False), "Rating"] = np.nan
    df.loc[rng.choice(n, 25, replace=False), "Region"] = np.nan
    df.loc[rng.choice(n, 8, replace=False), "Sales"] *= 6
    df = pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)
    return df


# ----------------------------------------------------------------------------
# 4. DATA CLEANING
# ----------------------------------------------------------------------------
def _is_text(s):
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def clean_data(df, o):
    """Apply cleaning options `o`; return (clean_df, log_messages)."""
    df = df.copy()
    log = []

    # 1) whitespace + empty strings
    if o["strip"]:
        n_changed = 0
        for c in df.columns:
            if _is_text(df[c]):
                s = df[c]
                stripped = s.where(s.isna(), s.astype(str).str.strip())
                stripped = stripped.replace(r"^\s*$", np.nan, regex=True)
                n_changed += int((stripped.fillna("") != s.fillna("")).sum())
                df[c] = stripped
        log.append(f"Trimmed whitespace / blanked empty strings ({n_changed} cells changed).")

    # 2) parse date-like text columns
    if o["dates"]:
        for c in df.columns:
            if not _is_text(df[c]):
                continue
            sample = df[c].dropna().astype(str).head(200)
            if sample.empty or pd.to_numeric(sample, errors="coerce").notna().mean() > 0.5:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ok = pd.to_datetime(sample, errors="coerce").notna().mean()
            if ok >= 0.9:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    df[c] = pd.to_datetime(df[c], errors="coerce")
                log.append(f"Converted '{c}' to date/time format.")

    # 3) duplicates
    if o["drop_dup"]:
        n = int(df.duplicated().sum())
        df = df.drop_duplicates().reset_index(drop=True)
        log.append(f"Removed {n} duplicate row(s).")

    # 4) drop columns with too many missing values
    if o["col_thresh"] < 100:
        miss = df.isna().mean() * 100
        drop_cols = miss[miss > o["col_thresh"]].index.tolist()
        if drop_cols:
            df = df.drop(columns=drop_cols)
            log.append(f"Dropped column(s) with >{o['col_thresh']}% missing: {', '.join(drop_cols)}.")

    # 5) missing values
    num, cat, _ = column_types(df)
    na_num = [c for c in num if df[c].isna().any()]
    if na_num:
        if o["num_strategy"] == "Drop rows":
            before = len(df)
            df = df.dropna(subset=na_num).reset_index(drop=True)
            log.append(f"Dropped {before - len(df)} row(s) with missing numeric values.")
        else:
            for c in na_num:
                n = int(df[c].isna().sum())
                val = {"Median": df[c].median(), "Mean": df[c].mean(), "Zero": 0}[o["num_strategy"]]
                if pd.isna(val):
                    continue
                df[c] = df[c].fillna(val)
                log.append(f"Filled {n} missing value(s) in '{c}' with {o['num_strategy'].lower()} ({fmt(val)}).")

    na_cat = [c for c in cat if df[c].isna().any()]
    if na_cat:
        if o["cat_strategy"] == "Drop rows":
            before = len(df)
            df = df.dropna(subset=na_cat).reset_index(drop=True)
            log.append(f"Dropped {before - len(df)} row(s) with missing categorical values.")
        else:
            for c in na_cat:
                n = int(df[c].isna().sum())
                if o["cat_strategy"] == "Mode":
                    mode = df[c].mode()
                    if mode.empty:
                        continue
                    fill = mode.iloc[0]
                else:
                    fill = "Unknown"
                df[c] = df[c].fillna(fill)
                log.append(f"Filled {n} missing value(s) in '{c}' with '{fill}'.")

    # 6) normalisation (optional)
    for c in o["norm_cols"]:
        if c in df.columns:
            lo, hi = df[c].min(), df[c].max()
            if hi > lo:
                df[c] = (df[c] - lo) / (hi - lo)
                log.append(f"Min-max normalised '{c}' to the 0-1 range.")

    if not log:
        log.append("No changes were required.")
    return df, log


# ----------------------------------------------------------------------------
# 5. INSIGHTS ENGINE
# ----------------------------------------------------------------------------
def generate_insights(df):
    """Rule-based insight generation. Returns (insights_dict, recommendations)."""
    num_all, cat_all, dt = column_types(df)
    num = [c for c in num_all if not looks_like_id(df[c])]
    cat = [c for c in cat_all if 2 <= df[c].nunique() <= 50]
    metric = pick_metric(num)

    ins = {k: [] for k in ["Overview", "Trends", "Correlations", "Outliers",
                           "Categories", "Distribution", "Data quality"]}
    recs = []

    # --- overview
    ins["Overview"].append(
        f"The dataset has **{len(df):,} rows** and **{df.shape[1]} columns** "
        f"({len(num_all)} numeric, {len(cat_all)} categorical, {len(dt)} date/time)."
    )
    if metric:
        ins["Overview"].append(
            f"**{metric}** was treated as the primary metric: total {fmt(df[metric].sum())}, "
            f"average {fmt(df[metric].mean())}, maximum {fmt(df[metric].max())}."
        )

    # --- data quality
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    if len(miss):
        top = ", ".join(f"{c} ({v / len(df) * 100:.1f}%)" for c, v in miss.head(4).items())
        ins["Data quality"].append(f"Columns still containing missing values: {top}.")
        recs.append("Investigate why values are missing in " + ", ".join(miss.head(3).index)
                    + " and fix the data source if possible.")
    else:
        ins["Data quality"].append("No missing values remain in the dataset. ✅")
    dups = int(df.duplicated().sum())
    if dups:
        ins["Data quality"].append(f"{dups} duplicate rows are still present.")
    const = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    if const:
        ins["Data quality"].append("Constant columns (no information): " + ", ".join(const) + ".")
        recs.append("Consider removing constant columns: " + ", ".join(const) + ".")

    # --- trends
    if dt and metric:
        d = max(dt, key=lambda c: df[c].nunique())
        if df[d].notna().sum() >= 2:
            span = (df[d].max() - df[d].min()).days
            freq, label, dfmt = ("M", "month", "%b %Y") if span >= 120 else ("D", "day", "%d %b %Y")
            for col in [metric] + [c for c in num if c != metric][:2]:
                s = period_series(df, d, col, freq, "sum" if col == metric else "mean")
                if len(s) < 4:
                    continue
                h = len(s) // 2
                first, second = s.iloc[:h].mean(), s.iloc[h:].mean()
                if not first or np.isnan(first):
                    continue
                change = (second - first) / abs(first) * 100
                if change > 5:
                    direction = f"📈 growing ({change:+.1f}% second half vs first half)"
                    if col == metric:
                        recs.append(f"{metric} is trending up - identify the drivers and scale what works.")
                elif change < -5:
                    direction = f"📉 declining ({change:+.1f}% second half vs first half)"
                    if col == metric:
                        recs.append(f"{metric} is declining - investigate the recent drop and its causes.")
                else:
                    direction = f"➡️ stable ({change:+.1f}%)"
                ins["Trends"].append(
                    f"**{col}** per {label} is {direction}. Peak: {s.idxmax().strftime(dfmt)} "
                    f"({fmt(s.max())}); lowest: {s.idxmin().strftime(dfmt)} ({fmt(s.min())})."
                )
    elif not dt:
        recs.append("Add a date/time column to enable trend and growth analysis.")

    # --- correlations
    if len(num) >= 2:
        corr = df[num].corr()
        pairs = []
        for i, a in enumerate(num):
            for b in num[i + 1:]:
                r = corr.loc[a, b]
                if pd.notna(r) and abs(r) >= 0.5:
                    pairs.append((a, b, r))
        pairs.sort(key=lambda t: -abs(t[2]))
        for a, b, r in pairs[:5]:
            strength = "strong" if abs(r) >= 0.7 else "moderate"
            sign = "positive" if r > 0 else "negative"
            ins["Correlations"].append(f"**{a}** and **{b}** have a {strength} {sign} correlation (r = {r:.2f}).")
        if pairs:
            a, b, r = pairs[0]
            recs.append(f"Explore the relationship between {a} and {b} (r = {r:.2f}); "
                        "remember correlation does not imply causation.")

    # --- outliers (IQR rule)
    out_rows = []
    for c in num:
        s = df[c].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if n_out:
            out_rows.append((c, n_out, n_out / len(s) * 100))
    out_rows.sort(key=lambda t: -t[2])
    for c, n_out, pct in out_rows[:5]:
        ins["Outliers"].append(f"**{c}** has {n_out} outlier(s) ({pct:.1f}% of values) outside the IQR fences.")
    if out_rows and out_rows[0][2] > 3:
        recs.append(f"Review the outliers in {out_rows[0][0]} - they may be errors or special cases.")

    # --- categories
    for c in cat[:4]:
        vc = df[c].value_counts(normalize=True)
        msg = f"**{c}**: most frequent value is '{vc.index[0]}' ({vc.iloc[0] * 100:.1f}% of rows)."
        if metric:
            g = df.groupby(c)[metric].sum().sort_values(ascending=False)
            if (g >= 0).all() and g.sum() > 0 and len(g) > 1:
                top_share = g.iloc[0] / g.sum() * 100
                low_share = g.iloc[-1] / g.sum() * 100
                msg += (f" '{g.index[0]}' contributes most of {metric} ({top_share:.1f}%), "
                        f"'{g.index[-1]}' the least ({low_share:.1f}%).")
                if top_share > 40 and len(g) > 2:
                    recs.append(f"{metric} depends heavily on {c} = '{g.index[0]}' ({top_share:.0f}%) - "
                                "consider diversifying to reduce risk.")
        ins["Categories"].append(msg)

    # --- distribution / skew
    for c in num:
        s = df[c].dropna()
        if len(s) > 10 and s.std() > 0:
            sk = s.skew()
            if abs(sk) > 1:
                side = "right" if sk > 0 else "left"
                ins["Distribution"].append(
                    f"**{c}** is strongly {side}-skewed (skew = {sk:.2f}); the median "
                    f"({fmt(s.median())}) describes it better than the mean ({fmt(s.mean())})."
                )
    if ins["Distribution"]:
        recs.append("Use median instead of mean (or log-transform) for the skewed columns.")

    if not recs:
        recs.append("The data looks healthy - next step: define a business question and drill into segments.")
    return ins, recs


def rule_based_summary(df, insights, recs):
    """Readable executive summary built only from the rule-based findings (no API needed)."""
    def plain(t):
        return t.replace("**", "")

    paras = []
    intro = [plain(t) for t in insights["Overview"]]
    if intro:
        paras.append(" ".join(intro))
    key_points = []
    for section in ["Trends", "Correlations", "Categories", "Outliers", "Data quality"]:
        if insights[section]:
            key_points.append(plain(insights[section][0]))
    if key_points:
        paras.append("Key observations: " + " ".join(key_points))
    if recs:
        actions = " ".join(f"{i}) {plain(r)}" for i, r in enumerate(recs[:3], 1))
        paras.append("Recommended actions: " + actions)
    return "\n\n".join(paras)


def get_api_key():
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        return None


def llm_summary(df, insights, recs):
    """Optional LLM summary. Sends only summary statistics, never raw rows."""
    key = get_api_key()
    if not key:
        return None, ("No API key found. Add ANTHROPIC_API_KEY to .streamlit/secrets.toml "
                      "(or Streamlit Cloud secrets) to enable this.")
    try:
        import anthropic
    except ImportError:
        return None, "The 'anthropic' package is not installed (pip install anthropic)."

    stats = df.iloc[:, :30].describe(include="all").T.head(30).to_string()
    bullets = "\n".join(f"- {t}" for items in insights.values() for t in items)
    prompt = (
        "You are a senior data analyst. Based ONLY on the statistics and findings below, write a "
        "concise executive summary (max 180 words) followed by 3 specific, actionable business "
        "recommendations. Plain text, no markdown headers.\n\n"
        f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns\n\n"
        f"Column statistics:\n{stats}\n\nAutomatic findings:\n{bullets}"
    )
    try:
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(
            model=LLM_MODEL, max_tokens=800,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text"), None
    except Exception as e:  # network, auth, model errors
        return None, f"LLM request failed: {e}"


# ----------------------------------------------------------------------------
# 6. REPORT GENERATION
# ----------------------------------------------------------------------------
def auto_figures(df):
    """A few automatic charts for the report."""
    num = analysis_numeric(df)
    _, cat_all, dt = column_types(df)
    cat = [c for c in cat_all if 2 <= df[c].nunique() <= 50]
    metric = pick_metric(num)
    figs = []
    if metric and cat:
        g = df.groupby(cat[0])[metric].sum().sort_values(ascending=False).head(10).reset_index()
        figs.append((f"Top {cat[0]} by {metric}",
                     px.bar(g, x=cat[0], y=metric, color=metric, color_continuous_scale=TEAL_SCALE)))
    if metric and dt:
        s = period_series(df, dt[0], metric, "M", "sum").reset_index()
        s.columns = [dt[0], metric]
        figs.append((f"{metric} over time (monthly)", px.line(s, x=dt[0], y=metric, markers=True)))
    if metric:
        figs.append((f"Distribution of {metric}", px.histogram(df, x=metric, nbins=30, marginal="box")))
    if len(num) >= 2:
        figs.append(("Correlation heatmap",
                     px.imshow(df[num[:12]].corr(), text_auto=".2f", zmin=-1, zmax=1,
                               color_continuous_scale="RdBu_r")))
    return figs


def _md(text):
    """Escape HTML, keep **bold**."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text))


def build_report_html(title, source, df, log, insights, recs, figs, ai_text, sections):
    parts = [f"<h1>{html.escape(title)}</h1>",
             f"<p class='meta'>Source: {html.escape(str(source))} &middot; "
             f"Generated {datetime.now():%d %b %Y, %H:%M}</p>"]

    if sections["overview"]:
        info = pd.DataFrame({
            "Column": df.columns, "Type": [str(t) for t in df.dtypes],
            "Missing": df.isna().sum().values, "Unique": df.nunique().values,
        })
        parts.append(f"<h2>1. Dataset overview</h2><p><b>{len(df):,}</b> rows &times; "
                     f"<b>{df.shape[1]}</b> columns.</p>")
        parts.append(info.to_html(index=False, border=0, classes="tbl"))
        num = analysis_numeric(df)
        if num:
            parts.append("<h3>Statistical summary</h3>" +
                         df[num].describe().T.round(2).to_html(border=0, classes="tbl"))
        parts.append("<h3>Preprocessing steps</h3><ul>" +
                     "".join(f"<li>{html.escape(m)}</li>" for m in log) + "</ul>")

    if sections["visuals"] and figs:
        parts.append("<h2>2. Key visualizations</h2>")
        for i, (t, fig) in enumerate(figs):
            fig.update_layout(height=420, margin=dict(l=20, r=20, t=50, b=20), title=t)
            parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))

    if sections["insights"]:
        parts.append("<h2>3. Insights</h2>")
        for k, items in insights.items():
            if items:
                parts.append(f"<h3>{k}</h3><ul>" + "".join(f"<li>{_md(t)}</li>" for t in items) + "</ul>")
        if ai_text:
            parts.append("<h3>Executive summary</h3><p>" + html.escape(ai_text).replace("\n", "<br>") + "</p>")

    if sections["recs"]:
        parts.append("<h2>4. Key findings &amp; recommendations</h2><ol>" +
                     "".join(f"<li>{_md(r)}</li>" for r in recs) + "</ol>")

    css = """
    body{font-family:Segoe UI,Arial,sans-serif;max-width:980px;margin:30px auto;padding:0 20px;color:#222}
    h1{border-bottom:3px solid #4F46E5;padding-bottom:8px} h2{margin-top:36px;color:#4F46E5}
    .meta{color:#777} .tbl{border-collapse:collapse;width:100%;font-size:13px}
    .tbl th{background:#4F46E5;color:#fff;padding:6px;text-align:left}
    .tbl td{padding:5px 6px;border-bottom:1px solid #eee}
    """
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{css}</style></head><body>{''.join(parts)}</body></html>"


# ----------------------------------------------------------------------------
# 7. PAGES
# ----------------------------------------------------------------------------
# ---- 7.1 Upload & Clean ------------------------------------------------------
def page_upload():
    page_header("📁", "Upload & Clean Data", "Load a dataset, then clean and prepare it for analysis")
    c1, c2 = st.columns([4, 1])
    with c1:
        uploaded = st.file_uploader("Upload a dataset (CSV, Excel .xlsx or JSON)",
                                    type=["csv", "xlsx", "json"])
    with c2:
        st.write("")
        st.write("")
        use_sample = st.button("Use sample dataset")

    loaded = False
    if uploaded is not None:
        sig = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.upload_sig != sig:
            try:
                reset_dataset(load_file(uploaded), uploaded.name, sig)
                loaded = True
            except Exception as e:
                st.error(f"❌ Could not read the file: {e}")
                return
    if use_sample:
        sig = f"{uploaded.name}:{uploaded.size}" if uploaded is not None else None
        reset_dataset(make_sample_data(), "Sample retail data", sig)
        loaded = True
    if loaded:
        st.rerun()  # refresh the sidebar's dataset card

    raw = st.session_state.raw_df
    if raw is None:
        st.info("Upload a file or click **Use sample dataset** to begin.")
        return

    st.subheader(f"Raw data - {st.session_state.source_name}")
    n_num, n_cat, n_dt = (len(x) for x in column_types(raw))
    cols = st.columns(4)
    kpi(cols[0], "Rows", f"{len(raw):,}")
    kpi(cols[1], "Columns", raw.shape[1])
    kpi(cols[2], "Missing cells", f"{int(raw.isna().sum().sum()):,}")
    kpi(cols[3], "Duplicate rows", f"{int(raw.duplicated().sum()):,}")
    show_df(raw.head(100), height=250)

    st.subheader("🧹 Cleaning options")
    num_cols, _, _ = column_types(raw)
    a, b, c = st.columns(3)
    with a:
        strip = st.checkbox("Trim whitespace / blank strings → missing", True)
        dates = st.checkbox("Auto-detect & convert date columns", True)
        drop_dup = st.checkbox("Remove duplicate rows", True)
    with b:
        num_strategy = st.selectbox("Missing numeric values", ["Median", "Mean", "Zero", "Drop rows"])
        cat_strategy = st.selectbox("Missing categorical values", ["Mode", "Fill with 'Unknown'", "Drop rows"])
    with c:
        col_thresh = st.slider("Drop columns with more than X% missing (100 = never)", 10, 100, 100)
        norm_cols = st.multiselect("Min-max normalise columns (optional)", num_cols)

    if st.button("✅ Apply cleaning", type="primary"):
        options = dict(strip=strip, dates=dates, drop_dup=drop_dup, num_strategy=num_strategy,
                       cat_strategy="Unknown" if cat_strategy.startswith("Fill") else cat_strategy,
                       col_thresh=col_thresh, norm_cols=norm_cols)
        clean, log = clean_data(raw, options)
        st.session_state.update(clean_df=clean, cleaning_log=log, filtered_df=None,
                                conditions=[], ai_text=None, report_html=None, use_filtered=False)
        st.rerun()  # refresh the sidebar's dataset card

    if st.session_state.clean_df is not None:
        clean = st.session_state.clean_df
        st.success("Data cleaned. Use the sidebar to explore it.")
        st.subheader("Preprocessing summary")
        for m in st.session_state.cleaning_log:
            st.markdown(f"- {m}")
        cols = st.columns(3)
        kpi(cols[0], "Rows after", f"{len(clean):,}", f"{len(clean) - len(raw):+,} vs raw")
        kpi(cols[1], "Columns after", clean.shape[1], f"{clean.shape[1] - raw.shape[1]:+} vs raw")
        kpi(cols[2], "Missing cells after", f"{int(clean.isna().sum().sum()):,}")
        show_df(clean.head(100), height=250)
        st.download_button("⬇️ Download cleaned CSV", clean.to_csv(index=False).encode("utf-8"),
                           "cleaned_data.csv", "text/csv")


# ---- 7.2 Overview ------------------------------------------------------------
def page_overview():
    df = get_active_df()
    page_header("📋", "Dataset Overview", "Structure, data types, missing values and statistics at a glance")
    data_banner(df)
    num, cat, dt = column_types(df)
    cols = st.columns(6)
    kpi(cols[0], "Rows", f"{len(df):,}")
    kpi(cols[1], "Columns", df.shape[1])
    kpi(cols[2], "Numeric", len(num))
    kpi(cols[3], "Categorical", len(cat))
    kpi(cols[4], "Date/time", len(dt))
    kpi(cols[5], "Missing cells", f"{int(df.isna().sum().sum()):,}")

    t1, t2, t3, t4 = st.tabs(["Columns & types", "Statistical summary", "Missing values", "Data preview"])
    with t1:
        info = pd.DataFrame({
            "Column": df.columns,
            "Data type": [str(t) for t in df.dtypes],
            "Non-null": df.notna().sum().values,
            "Missing": df.isna().sum().values,
            "Missing %": (df.isna().mean() * 100).round(2).values,
            "Unique values": df.nunique().values,
        })
        show_df(info)
    with t2:
        if num:
            st.markdown("**Numeric columns**")
            show_df(df[num].describe().T.round(3))
        if cat:
            st.markdown("**Categorical columns**")
            show_df(df[cat].describe().T)
    with t3:
        miss = df.isna().sum()
        miss = miss[miss > 0].reset_index()
        miss.columns = ["Column", "Missing"]
        if miss.empty:
            st.success("No missing values 🎉")
        else:
            show_plot(px.bar(miss, x="Column", y="Missing", title="Missing values per column"))
    with t4:
        n = st.slider("Rows to show", 5, min(500, len(df)), min(50, len(df)))
        show_df(df.head(n))


# ---- 7.3 Visualizations ------------------------------------------------------
def page_visuals():
    df = get_active_df()
    page_header("📈", "Visual Analytics", "Build interactive charts by choosing columns and chart types")
    data_banner(df)
    num, cat, dt = column_types(df)
    num_a = analysis_numeric(df) or num
    all_cols = list(df.columns)
    metric = pick_metric(num_a)
    cat_small = [c for c in cat if 2 <= df[c].nunique() <= 30]

    kind = st.selectbox("Chart type", ["Bar", "Line", "Pie", "Histogram", "Scatter", "Box", "Correlation heatmap"])
    st.divider()

    if kind == "Bar":
        c1, c2, c3, c4 = st.columns(4)
        x = c1.selectbox("X (group by)", all_cols, index=default_index(all_cols, (cat_small or all_cols)[0]))
        y = c2.selectbox("Y (value)", [ROW_COUNT] + num_a, index=1 if num_a else 0)
        agg = c3.selectbox("Aggregation", AGGS, disabled=(y == ROW_COUNT))
        top_n = c4.slider("Show top N", 5, 50, 15)
        if y == ROW_COUNT:
            g = df[x].value_counts().rename_axis(x).reset_index(name="Count")
            ycol = "Count"
        else:
            g = df.groupby(x)[y].agg(agg).reset_index()
            ycol = y
        g = g.sort_values(ycol, ascending=False).head(top_n)
        horizontal = st.checkbox("Horizontal bars")
        fig = (px.bar(g, x=ycol, y=x, orientation="h", color=ycol, color_continuous_scale=TEAL_SCALE)
               if horizontal else px.bar(g, x=x, y=ycol, color=ycol, color_continuous_scale=TEAL_SCALE))
        fig.update_layout(title=f"{ycol} by {x}")
        show_plot(fig)

    elif kind == "Line":
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X axis", dt + [c for c in all_cols if c not in dt])
        ys = c2.multiselect("Y (one or more numeric)", num_a, default=[metric] if metric else [])
        agg = c3.selectbox("Aggregation", AGGS)
        if not ys:
            st.warning("Select at least one numeric column for Y.")
        else:
            if x in dt:
                freq_name = st.radio("Time grouping", list(FREQ_MAP), index=2, horizontal=True)
                d = df.dropna(subset=[x])
                g = d.groupby(d[x].dt.to_period(FREQ_MAP[freq_name]))[ys].agg(agg)
                g.index = g.index.to_timestamp()
                g = g.reset_index()
                g = g.rename(columns={g.columns[0]: x})
            else:
                g = df.groupby(x)[ys].agg(agg).reset_index().sort_values(x)
            show_plot(px.line(g, x=x, y=ys, markers=True, title=f"{', '.join(ys)} by {x}"))

    elif kind == "Pie":
        c1, c2, c3 = st.columns(3)
        names = c1.selectbox("Categories", cat + [c for c in all_cols if c not in cat])
        val = c2.selectbox("Values (summed)", [ROW_COUNT] + num_a)
        top_n = c3.slider("Slices before grouping into 'Other'", 3, 15, 8)
        if val == ROW_COUNT:
            g = df[names].value_counts()
        else:
            g = df.groupby(names)[val].sum().sort_values(ascending=False)
        if (g < 0).any():
            st.warning("Pie charts cannot show negative totals - try another column.")
        else:
            if len(g) > top_n:
                other = g.iloc[top_n:].sum()
                g = g.iloc[:top_n]
                g.loc["Other"] = other
            donut = st.checkbox("Donut style", True)
            show_plot(px.pie(names=g.index.astype(str), values=g.values, hole=0.45 if donut else 0,
                             title=f"{val if val != ROW_COUNT else 'Rows'} by {names}"))

    elif kind == "Histogram":
        if not num_a:
            st.warning("No numeric columns available.")
        else:
            c1, c2, c3 = st.columns(3)
            col = c1.selectbox("Column", num_a, index=default_index(num_a, metric))
            bins = c2.slider("Bins", 5, 100, 30)
            color = c3.selectbox("Colour by (optional)", [None] + cat_small)
            box = st.checkbox("Show box plot on top", True)
            show_plot(px.histogram(df, x=col, nbins=bins, color=color,
                                   marginal="box" if box else None, title=f"Distribution of {col}"))

    elif kind == "Scatter":
        if len(num_a) < 2:
            st.warning("Need at least two numeric columns.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            x = c1.selectbox("X", num_a, index=0)
            y = c2.selectbox("Y", num_a, index=1)
            color = c3.selectbox("Colour by (optional)", [None] + cat_small)
            size = c4.selectbox("Size by (optional)", [None] + num_a)
            d = df.dropna(subset=[x, y] + ([size] if size else []))
            if len(d) > 5000:
                st.caption("Showing a random sample of 5,000 points for speed.")
                d = d.sample(5000, random_state=1)
            show_plot(px.scatter(d, x=x, y=y, color=color, size=size, opacity=0.7, title=f"{y} vs {x}"))

    elif kind == "Box":
        if not num_a:
            st.warning("No numeric columns available.")
        else:
            c1, c2 = st.columns(2)
            y = c1.selectbox("Numeric column", num_a, index=default_index(num_a, metric))
            x = c2.selectbox("Group by (optional)", [None] + cat_small)
            show_plot(px.box(df, x=x, y=y, color=x, title=f"{y}" + (f" by {x}" if x else "")))

    else:  # heatmap
        if len(num_a) < 2:
            st.warning("Need at least two numeric columns.")
        else:
            c1, c2 = st.columns([4, 1])
            cols = c1.multiselect("Columns", num_a, default=num_a[:12])
            method = c2.selectbox("Method", ["pearson", "spearman"])
            if len(cols) >= 2:
                show_plot(px.imshow(df[cols].corr(method=method), text_auto=".2f", zmin=-1, zmax=1,
                                    color_continuous_scale="RdBu_r", title="Correlation heatmap"))
            else:
                st.warning("Select at least two columns.")


# ---- 7.4 Analytics -----------------------------------------------------------
def page_analytics():
    df = get_active_df()
    page_header("🏆", "Dashboard Analytics", "KPIs, top performers, growth, comparisons and distributions")
    data_banner(df)
    num, cat, dt = column_types(df)
    num_a = analysis_numeric(df)
    cat_s = [c for c in cat if 2 <= df[c].nunique() <= 100]
    metric = pick_metric(num_a)

    # KPI cards
    cols = st.columns(5)
    kpi(cols[0], "Records", f"{len(df):,}")
    if metric:
        kpi(cols[1], f"Total {metric}", fmt(df[metric].sum()))
        kpi(cols[2], f"Average {metric}", fmt(df[metric].mean()))
        kpi(cols[3], f"Max {metric}", fmt(df[metric].max()))
    kpi(cols[4], "Data completeness", f"{(1 - df.isna().mean().mean()) * 100:.1f}%")

    t1, t2, t3, t4 = st.tabs(["Top performers", "Growth trends", "Comparative analysis", "Distribution"])

    with t1:
        if not (num_a and cat_s):
            st.info("Needs at least one categorical and one numeric column.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            cc = c1.selectbox("Category column", cat_s, key="top_cat")
            mm = c2.selectbox("Metric", num_a, index=default_index(num_a, metric), key="top_metric")
            agg = c3.selectbox("Aggregation", AGGS, key="top_agg")
            n = c4.slider("Top N", 3, 20, 10, key="top_n")
            g = df.groupby(cc)[mm].agg(agg).sort_values(ascending=False)
            top = g.head(n)
            if agg == "sum" and (g >= 0).all() and g.sum() > 0:
                st.metric(f"Top {len(top)} share of total {mm}", f"{top.sum() / g.sum() * 100:.1f}%")
            fig = px.bar(top.reset_index(), x=mm, y=cc, orientation="h", color=mm,
                         color_continuous_scale=TEAL_SCALE, title=f"Top {cc} by {agg} of {mm}")
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            show_plot(fig)

    with t2:
        if not (dt and num_a):
            st.info("Needs a date/time column and a numeric column. "
                    "(Enable 'Auto-detect date columns' in the cleaning step.)")
        else:
            c1, c2, c3, c4 = st.columns(4)
            d = c1.selectbox("Date column", dt, key="gr_date")
            mm = c2.selectbox("Metric", num_a, index=default_index(num_a, metric), key="gr_metric")
            agg = c3.selectbox("Aggregation", ["sum", "mean", "count"], key="gr_agg")
            freq = c4.selectbox("Period", list(FREQ_MAP), index=2, key="gr_freq")
            s = period_series(df, d, mm, FREQ_MAP[freq], agg)
            if len(s) < 2:
                st.warning("Not enough periods to calculate growth.")
            else:
                pct = s.pct_change().replace([np.inf, -np.inf], np.nan) * 100
                c1, c2, c3 = st.columns(3)
                kpi(c1, f"Latest {freq.lower()}", fmt(s.iloc[-1]))
                last_change = pct.iloc[-1]
                kpi(c2, "Change vs previous", "–" if pd.isna(last_change) else f"{last_change:+.1f}%")
                kpi(c3, "Average period growth", "–" if pct.dropna().empty else f"{pct.mean():+.1f}%")
                show_plot(px.line(s.reset_index(), x=s.index.name or d, y=mm, markers=True,
                                  title=f"{agg.title()} of {mm} per {freq.lower()}"), key="gr_line")
                gdf = pct.dropna().reset_index()
                gdf.columns = ["Period", "Growth %"]
                gdf["Direction"] = np.where(gdf["Growth %"] >= 0, "Growth", "Decline")
                show_plot(px.bar(gdf, x="Period", y="Growth %", color="Direction",
                                 color_discrete_map={"Growth": "#16a34a", "Decline": "#dc2626"},
                                 title="Period-over-period growth (%)"), key="gr_bar")

    with t3:
        if not (num_a and cat_s):
            st.info("Needs at least one categorical and one numeric column.")
        else:
            c1, c2 = st.columns(2)
            cc = c1.selectbox("Compare groups of", cat_s, key="cmp_cat")
            order = df[cc].value_counts().index.tolist()
            groups = c2.multiselect("Groups", order, default=order[:3], key="cmp_groups")
            mets = st.multiselect("Metrics (average per group)", num_a, default=num_a[:3], key="cmp_mets")
            if groups and mets:
                g = df[df[cc].isin(groups)].groupby(cc)[mets].mean().reset_index()
                long = g.melt(id_vars=cc, var_name="Metric", value_name="Average")
                show_plot(px.bar(long, x="Metric", y="Average", color=cc, barmode="group",
                                 title=f"Average metrics by {cc}"))
                show_df(g.round(3))
            else:
                st.info("Pick at least one group and one metric.")

    with t4:
        if not num_a:
            st.info("No numeric columns available.")
        else:
            col = st.selectbox("Column", num_a, index=default_index(num_a, metric), key="dist_col")
            s = df[col].dropna()
            c = st.columns(5)
            kpi(c[0], "Mean", fmt(s.mean()))
            kpi(c[1], "Median", fmt(s.median()))
            kpi(c[2], "Std dev", fmt(s.std()))
            kpi(c[3], "Skewness", f"{s.skew():.2f}")
            kpi(c[4], "Kurtosis", f"{s.kurt():.2f}")
            show_plot(px.histogram(df, x=col, nbins=40, marginal="box", title=f"Distribution of {col}"),
                      key="dist_hist")


# ---- 7.5 AI Insights ---------------------------------------------------------
def page_insights():
    df = get_active_df()
    page_header("🤖", "AI Insights", "Automatic findings and business recommendations from your data")
    data_banner(df)
    with st.spinner("Analysing your data..."):
        insights, recs = generate_insights(df)

    total = sum(len(v) for v in insights.values())
    cols = st.columns(3)
    kpi(cols[0], "Findings", total)
    kpi(cols[1], "Outlier columns", len(insights["Outliers"]))
    kpi(cols[2], "Recommendations", len(recs))

    st.subheader("Automatic findings")
    tabs = st.tabs(list(insights.keys()))
    for tab, (name, items) in zip(tabs, insights.items()):
        with tab:
            if items:
                for t in items:
                    st.markdown(f"- {t}")
            else:
                st.caption("Nothing notable detected in this category.")

    st.subheader("💡 Business recommendations")
    for i, r in enumerate(recs, 1):
        st.markdown(f"**{i}.** {r}")

    st.subheader("✨ Executive summary")
    st.caption("Builds a written summary of the findings above. If an LLM API key is configured, "
               "it uses the LLM (only summary statistics are sent, never raw rows); "
               "otherwise it uses the built-in rule-based summary.")
    if st.button("Generate summary"):
        text, source = None, "rule"
        if get_api_key():
            with st.spinner("Asking the model..."):
                text, err = llm_summary(df, insights, recs)
            if err:
                st.warning(f"{err} Showing the rule-based summary instead.")
            else:
                source = "llm"
        if not text:
            text = rule_based_summary(df, insights, recs)
        st.session_state.ai_text = text
        st.session_state.ai_source = source
    if st.session_state.ai_text:
        st.info(st.session_state.ai_text)
        st.caption("Written by an LLM." if st.session_state.ai_source == "llm"
                   else "Generated from the rule-based analysis (add ANTHROPIC_API_KEY to use an LLM).")


# ---- 7.6 Filter & Search -----------------------------------------------------
OPS = ["==", "!=", ">", ">=", "<", "<=", "contains", "starts with", "ends with", "is null", "is not null"]


def condition_mask(df, col, op, val):
    s = df[col]
    if op == "is null":
        return s.isna()
    if op == "is not null":
        return s.notna()
    if op in ("contains", "starts with", "ends with"):
        t = s.astype(str).str.lower()
        v = str(val).lower()
        if op == "contains":
            return t.str.contains(v, regex=False, na=False)
        return t.str.startswith(v) if op == "starts with" else t.str.endswith(v)
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        v = float(val)
    elif pd.api.types.is_datetime64_any_dtype(s):
        v = pd.Timestamp(val)
    else:
        s, v = s.astype(str), str(val)
    return {"==": s == v, "!=": s != v, ">": s > v, ">=": s >= v, "<": s < v, "<=": s <= v}[op]


def page_filter():
    df = st.session_state.clean_df
    page_header("🔎", "Search & Filter", "Explore subsets of your data with search, filters and custom conditions")
    num, cat, dt = column_types(df)

    q = st.text_input("Search all columns", placeholder="Type any text or number...")
    mask = pd.Series(True, index=df.index)
    if q:
        mask &= df.astype(str).apply(
            lambda s: s.str.contains(q, case=False, na=False, regex=False)).any(axis=1)

    with st.expander("Column filters", expanded=True):
        chosen = st.multiselect("Columns to filter", list(df.columns))
        for c in chosen:
            s = df[c]
            if c in num:
                if s.notna().sum() == 0:
                    continue
                is_int = pd.api.types.is_integer_dtype(s)
                lo, hi = (int(s.min()), int(s.max())) if is_int else (float(s.min()), float(s.max()))
                if lo == hi:
                    st.caption(f"{c}: only one value ({lo}).")
                    continue
                a, b = st.slider(c, lo, hi, (lo, hi))
                if (a, b) != (lo, hi):
                    mask &= s.between(a, b)
            elif c in dt:
                if s.notna().sum() == 0:
                    continue
                mn, mx = s.min().date(), s.max().date()
                rng = st.date_input(c, value=(mn, mx), min_value=mn, max_value=mx)
                if isinstance(rng, (tuple, list)) and len(rng) == 2:
                    mask &= s.between(pd.Timestamp(rng[0]),
                                      pd.Timestamp(rng[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
            else:
                opts = sorted(s.dropna().unique().tolist(), key=str)
                if len(opts) <= 300:
                    sel = st.multiselect(c, opts)
                    if sel:
                        mask &= s.isin(sel)
                else:
                    txt = st.text_input(f"{c} contains")
                    if txt:
                        mask &= s.astype(str).str.contains(txt, case=False, na=False, regex=False)

    with st.expander("Custom conditions"):
        c1, c2, c3, c4 = st.columns([3, 2, 3, 1])
        col = c1.selectbox("Column", list(df.columns), key="cond_col")
        op = c2.selectbox("Operator", OPS, key="cond_op")
        val = c3.text_input("Value", key="cond_val", disabled=op in ("is null", "is not null"))
        c4.write("")
        c4.write("")
        if c4.button("Add"):
            st.session_state.conditions.append((col, op, val))
        for i, (cc, oo, vv) in enumerate(st.session_state.conditions):
            st.caption(f"{i + 1}. {cc} {oo} {vv}")
        if st.session_state.conditions and st.button("Clear conditions"):
            st.session_state.conditions = []
            st.rerun()
        for cc, oo, vv in st.session_state.conditions:
            try:
                mask &= condition_mask(df, cc, oo, vv)
            except Exception as e:
                st.warning(f"Skipped condition `{cc} {oo} {vv}`: {e}")

    result = df[mask]
    c1, c2 = st.columns([1, 2])
    sort_col = c1.selectbox("Sort by", [None] + list(df.columns))
    asc = c2.radio("Order", ["Ascending", "Descending"], horizontal=True) == "Ascending"
    if sort_col:
        result = result.sort_values(sort_col, ascending=asc)

    st.metric("Matching rows", f"{len(result):,} of {len(df):,}")
    show_df(result, height=420)
    st.download_button("⬇️ Download filtered CSV", result.to_csv(index=False).encode("utf-8"),
                       "filtered_data.csv", "text/csv")

    # share the filtered subset with the rest of the dashboard
    prev = st.session_state.filtered_df
    new = result if 0 < len(result) < len(df) else None
    st.session_state.filtered_df = new
    if (prev is None) != (new is None) or (prev is not None and new is not None and len(prev) != len(new)):
        st.rerun()
    if new is not None:
        st.success("Tick **Use filtered data in analysis** in the sidebar to apply this subset everywhere.")


# ---- 7.7 Report --------------------------------------------------------------
def page_report():
    df = get_active_df()
    page_header("📝", "Report Generation", "Create a downloadable summary report with charts and insights")
    data_banner(df)
    title = st.text_input("Report title", "Data Analysis Report")
    c = st.columns(4)
    sections = {
        "overview": c[0].checkbox("Dataset overview", True),
        "visuals": c[1].checkbox("Visualizations", True),
        "insights": c[2].checkbox("AI insights", True),
        "recs": c[3].checkbox("Recommendations", True),
    }
    if st.button("Generate report", type="primary"):
        with st.spinner("Building report..."):
            insights, recs = generate_insights(df)
            figs = auto_figures(df) if sections["visuals"] else []
            st.session_state.report_html = build_report_html(
                title, st.session_state.source_name, df, st.session_state.cleaning_log,
                insights, recs, figs, st.session_state.ai_text, sections)
    if st.session_state.report_html:
        st.download_button("⬇️ Download report (HTML)", st.session_state.report_html.encode("utf-8"),
                           "data_analysis_report.html", "text/html")
        st.caption("Tip: open the file in a browser and use Print → Save as PDF for a PDF copy.")
        preview_html(st.session_state.report_html)


# ----------------------------------------------------------------------------
# 8. MAIN
# ----------------------------------------------------------------------------
def sidebar():
    st.sidebar.markdown(
        "<div class='brand'><div class='logo'>◉</div><div><div class='name'>DataSense</div>"
        "<div class='sub'>AI Analytics Dashboard</div></div></div>",
        unsafe_allow_html=True)
    page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed",
                            format_func=lambda p: f"{PAGE_ICONS[p]}  {p}")
    clean = st.session_state.clean_df
    raw = st.session_state.raw_df
    st.sidebar.divider()
    shown = clean if clean is not None else raw
    if shown is not None:
        status = "" if clean is not None else " · not cleaned yet"
        st.sidebar.markdown(
            f"<div class='ds-card'><div class='lbl'>Active dataset</div>"
            f"<div class='val'>{html.escape(str(st.session_state.source_name))}</div>"
            f"<div class='meta'>{len(shown):,} rows × {shown.shape[1]} columns{status}</div></div>",
            unsafe_allow_html=True)
    else:
        st.sidebar.caption("No dataset loaded yet.")
    if clean is not None:
        f = st.session_state.filtered_df
        if f is not None and len(f) < len(clean):
            st.sidebar.write("")
            st.sidebar.checkbox("Use filtered data in analysis", key="use_filtered")
            st.sidebar.caption(f"Filter active: {len(f):,} of {len(clean):,} rows")
    return page


def main():
    init_state()
    page = sidebar()
    if page == "Upload & Clean":
        page_upload()
        return
    if st.session_state.clean_df is None:
        st.info("👈 Start on **Upload & Clean**: load a dataset and click **Apply cleaning**.")
        return
    {
        "Overview": page_overview,
        "Visualizations": page_visuals,
        "Analytics": page_analytics,
        "AI Insights": page_insights,
        "Filter & Search": page_filter,
        "Report": page_report,
    }[page]()


main()
