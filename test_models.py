"""
Sanity tests for the anomaly detection pipeline on Dataset/upi_transactions.csv.

Checks that the models are leak-free, split correctly, not overfitting, and
behave sensibly. Uses the exact same data loading, features, models and rules
as model_comparison.py and api/index.py.

Run:  python test_models.py      (exit code 1 if any test fails)
"""

import json
import math
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from api.index import ANOMALY_TYPES, DATA_PATH, analyze, flag_alerts, sample_data
from model_comparison import (CATEGORICAL, NUMERIC, OUTPUT_PATH, build_features, fit_model,
                              load_data, make_models, rule_engine_metrics)

WARMUP_END = pd.Timestamp("2025-02-01")
FORBIDDEN = ["transaction_id", "is_anomaly", "anomaly_type"]
SHORT = {"Binary Logistic Regression (BLR)": "BLR", "Decision Tree": "DT",
         "Random Forest": "RF", "Gradient Boosting": "GB"}

results = []  # (id, test name, passed, details)


def check(test_id: str, name: str, passed: bool, details: str) -> None:
    results.append((test_id, name, "PASS" if passed else "FAIL", details))


# ---------------------------------------------------------------------------
# Shared setup: same pipeline as model_comparison.py
# ---------------------------------------------------------------------------
start = time.time()
df, cutoff, test_start = load_data()
train = df["timestamp"] < test_start
X = build_features(df, train)
y = df["is_anomaly"]
X_train, X_test, y_train, y_test = X[train], X[~train], y[train], y[~train]
types_test = df.loc[~train, "anomaly_type"]

models = {name: fit_model(model, X_train, y_train) for name, model in make_models().items()}

# ---------------------------------------------------------------------------
# 1. Data leakage
# ---------------------------------------------------------------------------
leaked = [c for c in X.columns if any(c == f or c.startswith(f + "_") for f in FORBIDDEN)]
check("1a", "Label/ID columns not in X", not leaked,
      f"{X.shape[1]} features; forbidden found: {leaked or 'none'}")

raw = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
jan_rows = int((raw["timestamp"] < WARMUP_END).sum())
feb_dec_rows = len(raw) - jan_rows

api_data = sample_data()
full_view = analyze(api_data, {}, 3.0)
e = full_view["evaluation"]
eval_rows = e["TP"] + e["FP"] + e["FN"] + e["TN"]
earliest_alert = flag_alerts(api_data["df"][api_data["df"]["timestamp"] >= api_data["warmup_end"]], 3.0)["timestamp"].min()
jan_ok = (df["timestamp"].min() >= WARMUP_END and eval_rows == feb_dec_rows and earliest_alert >= WARMUP_END
          and len(df) == feb_dec_rows)
check("1b", "January excluded (train/test/eval)", jan_ok,
      f"{jan_rows:,} Jan rows dropped; model rows {len(df):,}, rule-eval rows {eval_rows:,} "
      f"= Feb-Dec rows {feb_dec_rows:,}; earliest train {df['timestamp'].min():%Y-%m-%d}, "
      f"earliest alert {earliest_alert:%Y-%m-%d}")

success_total = round(raw.loc[raw["status"] == "SUCCESS", "amount"].sum(), 2)
all_total = round(raw["amount"].sum(), 2)
kpi = full_view["kpis"]
spend_ok = (math.isclose(kpi["total_spent"], success_total, abs_tol=0.01)
            and kpi["successful_txns"] == int((raw["status"] == "SUCCESS").sum())
            and not math.isclose(kpi["total_spent"], all_total, abs_tol=0.01))
check("1c", "Spending totals use SUCCESS only", spend_ok,
      f"API total Rs {kpi['total_spent']:,.2f} = SUCCESS sum Rs {success_total:,.2f} "
      f"(all statuses would be Rs {all_total:,.2f})")

# ---------------------------------------------------------------------------
# 2. Train-test split integrity
# ---------------------------------------------------------------------------
overlap = set(df.loc[train, "transaction_id"]) & set(df.loc[~train, "transaction_id"])
check("2a", "No train/test row overlap", not overlap,
      f"train {int(train.sum()):,} rows, test {int((~train).sum()):,} rows, shared IDs: {len(overlap)}")

train_max, test_min = df.loc[train, "timestamp"].max(), df.loc[~train, "timestamp"].min()
check("2b", "Chronological split", train_max < test_min,
      f"max train {train_max:%Y-%m-%d %H:%M} < min test {test_min:%Y-%m-%d %H:%M}")

# ---------------------------------------------------------------------------
# 3. Shuffled-label sanity test: with random labels nothing should be learnable
# ---------------------------------------------------------------------------
y_shuffled = pd.Series(np.random.default_rng(42).permutation(y_train.to_numpy()), index=y_train.index)
fresh = make_models()
for name in ["Gradient Boosting", "Random Forest"]:
    model = fit_model(fresh[name], X_train, y_shuffled)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    # Leakage would keep AUC high. AUC below 0.5 is expected here: after shuffling, almost all real
    # anomalies in train are labelled 0, so the model learns "anomaly-looking = normal".
    check(f"3{'a' if name.startswith('G') else 'b'}", f"Shuffled labels -> AUC <= 0.55 ({SHORT[name]})",
          auc <= 0.55, f"ROC-AUC {auc:.4f} (expected <= 0.55; real labels give "
          f"{roc_auc_score(y_test, models[name].predict_proba(X_test)[:, 1]):.4f})")

# ---------------------------------------------------------------------------
# 4. Overfitting: train vs test gap
# ---------------------------------------------------------------------------
for letter, (name, model) in zip("abcd", models.items()):
    auc_tr = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    auc_te = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    f1_tr, f1_te = f1_score(y_train, model.predict(X_train)), f1_score(y_test, model.predict(X_test))
    check(f"4{letter}", f"Train-test AUC gap < 0.05 ({SHORT[name]})", auc_tr - auc_te < 0.05,
          f"AUC {auc_tr:.4f} -> {auc_te:.4f} (gap {auc_tr - auc_te:+.4f}); "
          f"F1 {f1_tr:.4f} -> {f1_te:.4f} (gap {f1_tr - f1_te:+.4f})")

# ---------------------------------------------------------------------------
# 5. Synthetic edge cases through the trained Gradient Boosting model
# ---------------------------------------------------------------------------
normal = df[train & (y == 0)]
base_amount = float(normal["amount"].median())
base = {
    "amount": base_amount, "hour": 14, "is_weekend": 0, "amount_vs_median": 1.0, "txns_last_5min": 0,
    "mins_since_prev": float(normal["mins_since_prev"].median()), "new_payee": 0, "new_device": 0, "new_city": 0,
    **{c: normal[c].mode()[0] for c in CATEGORICAL}, "status": "SUCCESS",
}
cases = [  # (id, label, overrides, expect_high)
    ("5A", "Normal payment", {}, False),
    ("5B", "Extreme spend (8x median)", {"amount_vs_median": 8.0, "amount": 8 * base_amount}, True),
    ("5C", "Odd hour (02:00) + 4x median", {"hour": 2, "amount_vs_median": 4.0, "amount": 4 * base_amount}, True),
    ("5D", "Rapid burst (5 in 5 min, 1 min gap)", {"txns_last_5min": 5, "mins_since_prev": 1.0}, True),
    ("5E", "New device + new city", {"new_device": 1, "new_city": 1}, True),
]
raw_cases = pd.DataFrame([{**base, **overrides} for _, _, overrides, _ in cases])
# One-hot without drop_first, then align to the training columns (the baseline level simply has no column)
X_cases = pd.concat([raw_cases[NUMERIC], pd.get_dummies(raw_cases[CATEGORICAL], dtype=int)], axis=1)
X_cases = X_cases.reindex(columns=X.columns, fill_value=0)
risk = models["Gradient Boosting"].predict_proba(X_cases)[:, 1]

for (case_id, label, overrides, expect_high), p in zip(cases, risk):
    passed = p > 0.60 if expect_high else p < 0.30
    note = "" if passed else "  known limitation, see README"
    check(case_id, label, passed, f"risk {p:.4f} (expected {'> 0.60' if expect_high else '< 0.30'}){note}")

# ---------------------------------------------------------------------------
# 6. Per-anomaly-type recall on the test months (weak spot if < 70%)
# ---------------------------------------------------------------------------
test_df = df[~train]
rule_pred = test_df.index.isin(flag_alerts(test_df, sensitivity=3.0).index)
predictions = {SHORT[n]: m.predict(X_test) for n, m in models.items()}
for letter, kind in zip("abcde", ANOMALY_TYPES):
    rows = (types_test == kind).to_numpy()
    recall = {short: 100 * pred[rows].mean() for short, pred in predictions.items()}
    weak = [s for s, r in recall.items() if r < 70]
    rules_recall = 100 * rule_pred[rows].mean()
    check(f"6{letter}", f"Recall >= 70%: {kind} (n={rows.sum()})", not weak,
          " | ".join(f"{s} {r:.1f}%" for s, r in recall.items())
          + f" | Rules {rules_recall:.1f}%{' (weak spot)' if rules_recall < 70 else ''}"
          + (f"  WEAK: {', '.join(weak)}" if weak else ""))

# ---------------------------------------------------------------------------
# 7. Rule engine ROC-AUC must be NaN, not a fake number
# ---------------------------------------------------------------------------
rule_auc = rule_engine_metrics(y_test, rule_pred)["ROC-AUC"]
saved_auc = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))["rule_engine_test"].get("ROC-AUC", "missing")
check("7", "Rule engine ROC-AUC is NaN", math.isnan(rule_auc) and saved_auc is None,
      f"computed {rule_auc}; model_metrics.json {json.dumps(saved_auc)} (0/1 flags cannot be ranked)")

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
width = max(len(r[1]) for r in results)
print(f"\n{'#':<4} {'Test':<{width}}  {'Result':<6}  Details")
print("-" * (width + 110))
for test_id, name, status, details in results:
    print(f"{test_id:<4} {name:<{width}}  {status:<6}  {details}")
failed = sum(r[2] == "FAIL" for r in results)
print("-" * (width + 110))
print(f"{len(results) - failed}/{len(results)} passed, {failed} failed  ({time.time() - start:.1f}s)")
sys.exit(1 if failed else 0)
