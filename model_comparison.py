"""
Offline ML benchmark for the UPI Spending Analyzer & Anomaly Alert Web App.

Trains BLR, Decision Tree, Random Forest and Gradient Boosting to predict
`is_anomaly`, prints one summary table, and saves everything the dashboard
needs to public/model_metrics.json (so Vercel never retrains models).

Leakage rules
    * transaction_id, is_anomaly and anomaly_type are never model inputs.
    * January (the warm-up month) is dropped before training.
    * Chronological split: the model trains on earlier months and is tested
      on the final two months, so it never sees the future.

Run once locally:   python model_comparison.py
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

# Reuse the exact feature engineering and rules the web API uses
from api.index import ANOMALY_TYPES, DATA_PATH, add_behavioral_features, flag_alerts, warmup_end

OUTPUT_PATH = Path(__file__).resolve().parent / "public" / "model_metrics.json"
TEST_MONTHS = 3  # last 3 months of data are the test set (Oct-Dec for a full year)

NUMERIC = ["amount", "hour", "is_weekend", "amount_vs_median", "txns_last_5min",
           "mins_since_prev", "new_payee", "new_device", "new_city"]
CATEGORICAL = ["user_type", "category", "txn_type", "upi_app", "bank", "status"]


def load_data() -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Load, add behavioral features, drop the warm-up month, pick the test cut-off."""
    df = add_behavioral_features(pd.read_csv(DATA_PATH))
    cutoff = warmup_end(df)
    df = df[df["timestamp"] >= cutoff].reset_index(drop=True)
    test_start = (df["timestamp"].max() - pd.DateOffset(months=TEST_MONTHS - 1)).to_period("M").to_timestamp()
    return df, cutoff, test_start


def build_features(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    """Numeric features + one-hot categoricals, with blanks filled."""
    X = df[NUMERIC].copy()
    X["amount_vs_median"] = X["amount_vs_median"].fillna(1.0)  # not enough history = "normal"
    X["mins_since_prev"] = X["mins_since_prev"].fillna(X.loc[train_mask, "mins_since_prev"].median())

    categorical = [c for c in CATEGORICAL if c in df.columns]  # user_type is optional
    return pd.concat([X, pd.get_dummies(df[categorical], drop_first=True, dtype=int)], axis=1)


def detection_by_type(anomaly_type: pd.Series, predicted) -> dict:
    """Recall % for each anomaly type (how many of that type were caught)."""
    out = {}
    for kind in ANOMALY_TYPES:
        rows = anomaly_type == kind
        out[kind] = round(100 * predicted[rows.to_numpy()].mean(), 1) if rows.any() else None
    return out


def make_models() -> dict:
    """The four classifiers, unfitted. Shared with test_models.py."""
    return {
        "Binary Logistic Regression (BLR)": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }


def fit_model(model, X_train, y_train):
    """Fit with class balancing. Gradient Boosting has no class_weight option,
    so it gets balanced sample weights instead."""
    if isinstance(model, GradientBoostingClassifier):
        return model.fit(X_train, y_train, sample_weight=compute_sample_weight("balanced", y_train))
    return model.fit(X_train, y_train)


def rule_engine_metrics(y_true, rule_pred) -> dict:
    """Rules output hard 0/1 flags with no score to rank by, so ROC-AUC is
    undefined (NaN) rather than a misleading number."""
    return {
        "Precision": round(precision_score(y_true, rule_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, rule_pred, zero_division=0), 4),
        "F1-Score": round(f1_score(y_true, rule_pred, zero_division=0), 4),
        "ROC-AUC": float("nan"),
    }


def main() -> None:
    df, cutoff, test_start = load_data()
    train = df["timestamp"] < test_start
    X = build_features(df, train)
    y = df["is_anomaly"]
    X_train, X_test, y_train, y_test = X[train], X[~train], y[train], y[~train]
    types_test = df.loc[~train, "anomaly_type"]

    models = make_models()
    rows, by_type = [], {}
    for name, model in models.items():
        fit_model(model, X_train, y_train)
        y_pred = model.predict(X_test)
        rows.append({
            "Model": name,
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        })
        by_type[name] = detection_by_type(types_test, y_pred)

    table = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True).round(4)

    # Rule engine on the same test months, for a like-for-like comparison
    test_df = df[~train]
    rule_pred = test_df.index.isin(flag_alerts(test_df, sensitivity=3.0).index)
    rules = rule_engine_metrics(y_test, rule_pred)
    by_type["Rule Engine (threshold 3.0)"] = detection_by_type(types_test, rule_pred)

    forest = models["Random Forest"]
    importances = (pd.Series(forest.feature_importances_, index=X.columns)
                   .sort_values(ascending=False).head(10).round(4))

    print(f"\nAnomaly model comparison: train {df.loc[train, 'timestamp'].min():%b}-"
          f"{df.loc[train, 'timestamp'].max():%b %Y}, test {test_start:%b}-{df['timestamp'].max():%b %Y}")
    print(table.to_string(index=False))
    print(f"Rule engine on the same test months: {rules}")

    OUTPUT_PATH.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "split": {
            "method": "chronological",
            "warmup_excluded_before": cutoff.strftime("%Y-%m-%d"),
            "train_period": f"{df.loc[train, 'timestamp'].min():%b %Y} - {df.loc[train, 'timestamp'].max():%b %Y}",
            "test_period": f"{test_start:%b %Y} - {df['timestamp'].max():%b %Y}",
            "train_rows": int(train.sum()), "train_anomalies": int(y_train.sum()),
            "test_rows": int((~train).sum()), "test_anomalies": int(y_test.sum()),
            "test_anomalies_by_type": {k: int((types_test == k).sum()) for k in ANOMALY_TYPES},
        },
        "models": table.to_dict(orient="records"),
        "rule_engine_test": {k: (None if pd.isna(v) else v) for k, v in rules.items()},  # NaN -> JSON null
        "detection_rate_by_type": by_type,
        "feature_importance": [{"feature": f, "importance": v} for f, v in importances.items()],
    }, indent=2))
    print(f"Saved {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
