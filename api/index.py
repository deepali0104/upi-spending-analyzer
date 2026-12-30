"""
FastAPI backend for the UPI Spending Analyzer & Anomaly Alert Web App (Vercel serverless).

Endpoints
    GET  /api/analyze         KPIs, top-50 alerts, rule evaluation, 4 charts
    POST /api/upload          Same analysis for an uploaded CSV
    GET  /api/export-alerts   Download every flagged alert (bundled dataset) as CSV
    POST /api/export-alerts   Same download for an uploaded CSV

Data rules followed everywhere
    * Spending totals, averages and spending charts use status == "SUCCESS" only.
    * The first calendar month is a warm-up period: behavioral baselines are
      still forming, so it is excluded from alerts and from evaluation.
    * `transaction_id`, `is_anomaly` and `anomaly_type` are never used to
      decide an alert. The labels are only used afterwards to grade the rules.
"""

import base64
import io
import os
import tempfile
from functools import lru_cache
from pathlib import Path

# Matplotlib needs a writable cache folder; on Vercel only /tmp is writable.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import matplotlib

matplotlib.use("Agg")  # no display on a server

import numpy as np
import pandas as pd
import seaborn as sns
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from matplotlib.figure import Figure

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "upi_transactions.csv"
PUBLIC_DIR = BASE_DIR / "public"

REQUIRED_COLUMNS = [
    "user_id", "timestamp", "amount", "category", "merchant_name", "payee_vpa",
    "txn_type", "upi_app", "bank", "city", "device_id", "status",
]
LABEL_COLUMNS = ["is_anomaly", "anomaly_type"]  # optional; used for evaluation only
ANOMALY_TYPES = ["high_amount", "odd_hour", "rapid_burst", "duplicate", "new_device_city"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ALERT_COLUMNS = ["timestamp", "user_id", "merchant_name", "category", "amount", "status", "severity", "alert_reason"]

sns.set_theme(style="whitegrid")
app = FastAPI(title="UPI Spending Analyzer & Anomaly Alert Web App")


# ---------------------------------------------------------------------------
# Feature engineering (also imported by model_comparison.py)
# ---------------------------------------------------------------------------
def add_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time and behavioral columns when the CSV doesn't already have them.

    Every value only looks at the same user's *earlier* payments, so no
    future information leaks in.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["timestamp", "amount"])
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    by_user = df.groupby("user_id")

    if "hour" not in df:
        df["hour"] = df["timestamp"].dt.hour
    if "day_of_week" not in df:
        df["day_of_week"] = df["timestamp"].dt.day_name()
    if "is_weekend" not in df:
        df["is_weekend"] = (df["timestamp"].dt.dayofweek >= 5).astype(int)

    if "amount_vs_median" not in df:
        # amount / median of this user's earlier payments (blank until 3 exist)
        prior_median = by_user["amount"].transform(lambda s: s.shift().expanding(min_periods=3).median())
        df["amount_vs_median"] = df["amount"] / prior_median
    if "mins_since_prev" not in df:
        df["mins_since_prev"] = by_user["timestamp"].diff().dt.total_seconds() / 60
    if "txns_last_5min" not in df:
        # payments by this user in the 5 minutes up to and including this one
        counts = df.set_index("timestamp").groupby("user_id")["amount"].rolling("5min").count()
        df["txns_last_5min"] = counts.to_numpy().astype(int)

    # 1 the first time a user pays a payee / uses a device / pays from a city
    for flag, column in [("new_payee", "payee_vpa"), ("new_device", "device_id"), ("new_city", "city")]:
        if flag not in df:
            df[flag] = (~df.duplicated(["user_id", column])).astype(int)

    # Helper for the duplicate rule: same amount and payee as the previous payment
    df["same_as_prev"] = (
        (df["amount"] == by_user["amount"].shift()) & (df["payee_vpa"] == by_user["payee_vpa"].shift())
    ).astype(int)

    return df.sort_values("timestamp").reset_index(drop=True)


def warmup_end(df: pd.DataFrame) -> pd.Timestamp:
    """First day of the month after the earliest transaction (e.g. 2026-02-01)."""
    first = df["timestamp"].min()
    return (first + pd.offsets.MonthBegin(1)).normalize()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def prepare(raw: pd.DataFrame) -> dict:
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise HTTPException(400, f"CSV is missing required columns: {', '.join(missing)}")

    df = add_behavioral_features(raw)
    if df.empty:
        raise HTTPException(400, "CSV has no valid rows (check the timestamp and amount columns).")

    has_labels = all(c in df.columns for c in LABEL_COLUMNS)
    if has_labels:
        df["is_anomaly"] = pd.to_numeric(df["is_anomaly"], errors="coerce").fillna(0).astype(int)
    return {"df": df, "warmup_end": warmup_end(df), "has_labels": has_labels}


@lru_cache(maxsize=1)
def sample_data() -> dict:
    """Load and prepare the bundled dataset once per warm serverless instance."""
    return prepare(pd.read_csv(DATA_PATH))


def read_upload(file: UploadFile) -> dict:
    try:
        raw = pd.read_csv(file.file)
    except Exception:
        raise HTTPException(400, "Could not read the file. Please upload a valid CSV.")
    return prepare(raw)


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Keep rows matching each selected filter ('All' or empty means no filter)."""
    for column, value in filters.items():
        if value and value != "All" and column in df.columns:
            df = df[df[column].astype(str) == value]
    return df


# ---------------------------------------------------------------------------
# Explainable rule-based alert engine
# ---------------------------------------------------------------------------
def run_rules(df: pd.DataFrame, sensitivity: float) -> pd.DataFrame:
    """Return a True/False column per rule. NaN comparisons are False, so users
    without enough history are never flagged by the amount rules."""
    amv = df["amount_vs_median"]
    return pd.DataFrame({
        "high_amount": amv >= sensitivity,
        "odd_hour": (df["hour"] <= 4) & (amv >= 1.5),
        "rapid_burst": df["txns_last_5min"] >= 3,
        "duplicate": (df["mins_since_prev"] <= 5) & (df["same_as_prev"] == 1),
        "new_device_city": (df["new_device"] == 1) & (df["new_city"] == 1),
    }, index=df.index)


def describe(row, hits: dict) -> str:
    """Plain-English explanation of every rule a payment triggered."""
    amount = f"₹{row.amount:,.2f}"
    parts = []
    if hits["high_amount"]:
        usual = row.amount / row.amount_vs_median
        parts.append(f"{amount} is {row.amount_vs_median:.1f}x this user's usual payment (median ₹{usual:,.0f})")
    if hits["odd_hour"]:
        parts.append(f"Paid at {row.hour:02d}:00-{row.hour:02d}:59, an unusual hour, at {row.amount_vs_median:.1f}x the usual amount")
    if hits["rapid_burst"]:
        parts.append(f"{row.txns_last_5min} payments by this user within 5 minutes")
    if hits["duplicate"]:
        gap = "under a minute" if row.mins_since_prev < 1 else f"{row.mins_since_prev:.0f} min"
        parts.append(f"Same {amount} to {row.payee_vpa} repeated {gap} after the previous payment")
    if hits["new_device_city"]:
        parts.append(f"First payment from a new device ({row.device_id}) in a new city ({row.city})")
    return "; ".join(parts)


def flag_alerts(df: pd.DataFrame, sensitivity: float) -> pd.DataFrame:
    """Return only the flagged rows, with alert_reason and severity, most severe first."""
    rules = run_rules(df, sensitivity)
    flagged = df[rules.any(axis=1)].copy()
    hits = rules.loc[flagged.index]

    flagged["rules_triggered"] = hits.sum(axis=1)
    flagged["rules_hit"] = [", ".join(hits.columns[row]) for row in hits.to_numpy()]
    flagged["alert_reason"] = [describe(row, hits.loc[i]) for i, row in zip(flagged.index, flagged.itertuples())]

    # High: several rules at once, or a pattern that rarely has an innocent explanation
    high = (flagged["rules_triggered"] >= 2) | hits["duplicate"] | hits["new_device_city"]
    flagged["severity"] = np.where(high, "High", "Medium")

    return flagged.sort_values(
        ["severity", "rules_triggered", "amount_vs_median"], ascending=[True, False, False], na_position="last"
    )


def evaluate_rules(scored: pd.DataFrame, flagged: pd.DataFrame) -> dict:
    """Grade rule alerts against is_anomaly on the post-warm-up rows."""
    predicted = scored.index.isin(flagged.index)
    actual = scored["is_anomaly"].to_numpy() == 1

    tp = int(np.sum(predicted & actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    tn = int(np.sum(~predicted & ~actual))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    by_type = {}
    for kind in ANOMALY_TYPES:
        rows = scored["anomaly_type"] == kind
        total = int(rows.sum())
        caught = int((rows & predicted).sum())
        by_type[kind] = {"total": total, "caught": caught,
                         "recall_pct": round(100 * caught / total, 1) if total else None}

    return {
        "precision_pct": round(100 * precision, 2), "recall_pct": round(100 * recall, 2), "f1": round(f1, 3),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn, "by_anomaly_type": by_type,
    }


# ---------------------------------------------------------------------------
# Charts (Figure objects instead of pyplot, so requests don't share state)
# ---------------------------------------------------------------------------
def to_base64(fig: Figure) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def chart_category_spend(success: pd.DataFrame) -> str:
    spend = success.groupby("category")["amount"].sum().sort_values()
    fig = Figure(figsize=(7, 4.5))
    ax = fig.subplots()
    bars = ax.barh(spend.index, spend.values, color=sns.color_palette("crest", len(spend)))
    ax.bar_label(bars, labels=[f"{v / 1e5:,.1f} L" for v in spend.values], padding=3, fontsize=9)
    ax.set(title="Total Successful Spending by Category (INR)", xlabel="Total spent (INR lakh)", ylabel="")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e5:,.0f}"))
    return to_base64(fig)


def chart_day_hour_heatmap(success: pd.DataFrame) -> str:
    pivot = (
        success.pivot_table(index="day_of_week", columns="hour", values="amount", aggfunc="sum", fill_value=0)
        .reindex(index=DAY_ORDER, columns=range(24), fill_value=0)
        / 1000
    )
    fig = Figure(figsize=(7, 4.5))
    ax = fig.subplots()
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax, cbar_kws={"label": "Spent (INR thousand)"})
    ax.set(title="Spending Activity: Day of Week x Hour of Day", xlabel="Hour of day", ylabel="")
    return to_base64(fig)


def chart_app_bank(success: pd.DataFrame) -> str:
    spend = success.groupby(["upi_app", "bank"], as_index=False)["amount"].sum()
    spend["amount"] /= 1000
    fig = Figure(figsize=(7, 4.5))
    ax = fig.subplots()
    sns.barplot(data=spend, x="upi_app", y="amount", hue="bank", palette="Set2", ax=ax)
    ax.set(title="Successful Spending by UPI App & Bank", xlabel="", ylabel="Total spent (INR thousand)")
    ax.legend(title="Bank", fontsize=8, title_fontsize=9)
    return to_base64(fig)


def chart_recall_by_type(evaluation: dict | None) -> str:
    fig = Figure(figsize=(7, 4.5))
    ax = fig.subplots()
    if evaluation is None:
        ax.text(0.5, 0.5, "No is_anomaly / anomaly_type labels in this file", ha="center", va="center")
        ax.set_axis_off()
        return to_base64(fig)

    types = [t for t in ANOMALY_TYPES if evaluation["by_anomaly_type"][t]["total"]]
    recall = [evaluation["by_anomaly_type"][t]["recall_pct"] for t in types]
    bars = ax.bar(types, recall, color=sns.color_palette("flare", len(types)))
    ax.bar_label(bars, labels=[
        f"{r:.0f}%\n({evaluation['by_anomaly_type'][t]['caught']}/{evaluation['by_anomaly_type'][t]['total']})"
        for t, r in zip(types, recall)
    ], padding=3, fontsize=9)
    ax.set(title="Rule Alert Recall (%) by Anomaly Type", ylabel="Recall (%)", ylim=(0, 119))
    ax.tick_params(axis="x", labelrotation=15)
    return to_base64(fig)


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------
def alert_records(flagged: pd.DataFrame) -> list:
    out = flagged[ALERT_COLUMNS].copy()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out["amount"] = out["amount"].astype(float).round(2)
    return out.to_dict("records")


def filter_options(df: pd.DataFrame) -> dict:
    options = {}
    for column in ["user_id", "user_type", "category", "upi_app", "bank"]:
        options[column] = sorted(df[column].astype(str).unique()) if column in df.columns else []
    return options


def analyze(data: dict, filters: dict, sensitivity: float) -> dict:
    full, cutoff, has_labels = data["df"], data["warmup_end"], data["has_labels"]
    df = apply_filters(full, filters)
    success = df[df["status"] == "SUCCESS"]
    scored = df[df["timestamp"] >= cutoff]  # alerts are scored after the warm-up month

    flagged = flag_alerts(scored, sensitivity)
    evaluation = evaluate_rules(scored, flagged) if has_labels and not scored.empty else None

    period = {
        "data_start": full["timestamp"].min().strftime("%d %b %Y"),
        "data_end": full["timestamp"].max().strftime("%d %b %Y"),
        "warmup_month": full["timestamp"].min().strftime("%B %Y"),
        "alerts_from": cutoff.strftime("%d %b %Y"),
    }
    base = {"filter_options": filter_options(full), "period": period, "sensitivity": sensitivity}

    if df.empty:
        return {**base, "kpis": None, "alerts": [], "evaluation": None, "charts": None,
                "message": "No transactions match these filters."}

    kpis = {
        "total_spent": round(float(success["amount"].sum()), 2),
        "successful_txns": int(len(success)),
        "avg_spend": round(float(success["amount"].mean()), 2) if len(success) else 0.0,
        "success_rate_pct": round(100 * len(success) / len(df), 2),
        "failed_pending": int(df["status"].isin(["FAILED", "PENDING"]).sum()),
        "flagged_alerts": int(len(flagged)),
    }
    charts = None
    if not success.empty:
        charts = {
            "category_spend": chart_category_spend(success),
            "day_hour_heatmap": chart_day_hour_heatmap(success),
            "app_bank": chart_app_bank(success),
            "recall_by_type": chart_recall_by_type(evaluation),
        }
    return {**base, "kpis": kpis, "alerts": alert_records(flagged.head(50)),
            "evaluation": evaluation, "charts": charts}


def alerts_csv(data: dict, filters: dict, sensitivity: float) -> Response:
    df = apply_filters(data["df"], filters)
    flagged = flag_alerts(df[df["timestamp"] >= data["warmup_end"]], sensitivity)

    columns = (["transaction_id"] if "transaction_id" in flagged else []) + ALERT_COLUMNS[:6] + [
        "payee_vpa", "amount_vs_median", "txns_last_5min", "mins_since_prev", "rules_hit", "severity", "alert_reason"]
    csv_text = flagged[columns].round({"amount_vs_median": 2, "mins_since_prev": 1}).to_csv(index=False)
    return Response(
        content=csv_text.encode("utf-8-sig"),  # BOM so Excel shows ₹ correctly
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="flagged_upi_alerts.csv"'},
    )


# ---------------------------------------------------------------------------
# Routes (dual decorators handle both /api/* and stripped /* paths on Vercel)
# ---------------------------------------------------------------------------
def make_filters(user_id, user_type, category, upi_app, bank) -> dict:
    return {"user_id": user_id, "user_type": user_type, "category": category, "upi_app": upi_app, "bank": bank}


# Shared query parameters for every endpoint
UserId = Query("All")
UserType = Query("All")
Category = Query("All")
UpiApp = Query("All")
Bank = Query("All")
Sensitivity = Query(3.0, ge=1.0, le=10.0, description="amount_vs_median threshold for the high_amount rule")


@app.get("/api/analyze")
@app.get("/analyze")
def analyze_sample(user_id: str = UserId, user_type: str = UserType, category: str = Category,
                   upi_app: str = UpiApp, bank: str = Bank, alert_sensitivity: float = Sensitivity):
    filters = make_filters(user_id, user_type, category, upi_app, bank)
    return analyze(sample_data(), filters, alert_sensitivity)


@app.post("/api/upload")
@app.post("/upload")
def analyze_upload(file: UploadFile = File(...), user_id: str = UserId, user_type: str = UserType,
                   category: str = Category, upi_app: str = UpiApp, bank: str = Bank,
                   alert_sensitivity: float = Sensitivity):
    filters = make_filters(user_id, user_type, category, upi_app, bank)
    return analyze(read_upload(file), filters, alert_sensitivity)


@app.get("/api/export-alerts")
@app.get("/export-alerts")
def export_sample(user_id: str = UserId, user_type: str = UserType, category: str = Category,
                  upi_app: str = UpiApp, bank: str = Bank, alert_sensitivity: float = Sensitivity):
    filters = make_filters(user_id, user_type, category, upi_app, bank)
    return alerts_csv(sample_data(), filters, alert_sensitivity)


@app.post("/api/export-alerts")
@app.post("/export-alerts")
def export_upload(file: UploadFile = File(...), user_id: str = UserId, user_type: str = UserType,
                  category: str = Category, upi_app: str = UpiApp, bank: str = Bank,
                  alert_sensitivity: float = Sensitivity):
    filters = make_filters(user_id, user_type, category, upi_app, bank)
    return alerts_csv(read_upload(file), filters, alert_sensitivity)


# Local development only: serve the frontend from the same server
# (`uvicorn api.index:app --reload`). On Vercel, /public is served as static files.
if not os.getenv("VERCEL") and PUBLIC_DIR.exists():
    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="static")
