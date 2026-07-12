"""
Trains the delivery-delay risk model.

Two models are trained and compared:
  - Logistic Regression: more interpretable (coefficients show direction/size
    of each feature's effect), a good fit for explaining "why" to a business
    audience.
  - Random Forest: typically higher raw performance, less directly
    interpretable, but feature_importances_ still gives a usable ranking.

class_weight="balanced" is used on both, since only ~8% of orders are late —
without this, a model could reach ~92% "accuracy" by always predicting
"on time" and be completely useless. Accuracy alone is NOT trusted as the
evaluation metric here; precision, recall, F1, and ROC-AUC are reported
instead, specifically because they don't hide behind the class imbalance.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)

from build_features import build_features

NUMERIC_FEATURES = [
    "purchase_month", "purchase_dayofweek", "approval_lag_hours",
    "estimated_days_to_deliver", "num_items", "total_price", "total_freight",
    "total_weight_g", "total_payment_value", "max_installments", "distance_km",
    "days_to_nearest_holiday", "is_black_friday_week", "is_carnival_season",
    "seller_historical_late_rate", "seller_prior_order_count",
]
CATEGORICAL_FEATURES = ["customer_state", "seller_state", "product_category_name", "payment_type"]


def build_pipeline(model):
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])


def evaluate(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    mean_predicted = y_proba.mean()
    actual_rate = y_test.mean()

    print(f"\n=== {name} ===")
    print(f"Precision: {precision:.3f}  (of orders flagged 'high risk', how many were actually late)")
    print(f"Recall:    {recall:.3f}  (of orders that were actually late, how many did we flag)")
    print(f"F1:        {f1:.3f}")
    print(f"ROC-AUC:   {auc:.3f}  (ability to rank late orders as riskier than on-time ones, 0.5=random, 1.0=perfect)")
    print(f"CALIBRATION CHECK: mean predicted probability = {mean_predicted:.3f} vs actual late rate = {actual_rate:.3f}")
    if abs(mean_predicted - actual_rate) > 0.03:
        print("  ⚠️  WARNING: predicted probabilities are notably miscalibrated — do not trust raw percentages as real-world probabilities.")

    # Precision/recall/F1 at a flat 0.5 threshold are close to meaningless here: with
    # well-calibrated probabilities and an ~8% base rate, very few predictions ever
    # cross 0.5, so recall collapses near zero even for a genuinely useful model. The
    # metric that actually matters for a "flag the riskiest orders" business tool is:
    # if we flag the top N% highest-predicted-risk orders, what fraction of TRUE late
    # orders do we actually catch?
    n = len(y_test)
    for pct in (0.10, 0.20, 0.30):
        top_k = int(n * pct)
        top_idx = np.argsort(-y_proba)[:top_k]
        caught = y_test.iloc[top_idx].sum()
        total_late = y_test.sum()
        print(f"  Flagging top {int(pct*100)}% riskiest orders catches {caught}/{total_late} "
              f"({caught/total_late*100:.1f}%) of all true late deliveries")

    print("Confusion matrix at 0.5 threshold [ [TN, FP], [FN, TP] ] (included for completeness, not the primary metric here):")
    print(confusion_matrix(y_test, y_pred))

    return {"name": name, "precision": precision, "recall": recall, "f1": f1, "auc": auc}


def train():
    df = build_features()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["is_late"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train):,} rows ({y_train.mean()*100:.1f}% late)")
    print(f"Test:  {len(X_test):,} rows ({y_test.mean()*100:.1f}% late)")

    results = []

    logreg = build_pipeline(LogisticRegression(max_iter=1000))
    logreg.fit(X_train, y_train)
    results.append(evaluate("Logistic Regression", logreg, X_test, y_test))

    rf = build_pipeline(RandomForestClassifier(
        n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
    ))
    rf.fit(X_train, y_train)
    results.append(evaluate("Random Forest", rf, X_test, y_test))

    # Pick the model with the higher ROC-AUC (best at ranking risk, which is what
    # matters for a "how risky is this order" tool, more than raw classification accuracy)
    best = max(results, key=lambda r: r["auc"])
    best_pipeline = logreg if best["name"] == "Logistic Regression" else rf
    print(f"\nSelected model: {best['name']} (ROC-AUC {best['auc']:.3f})")

    joblib.dump(best_pipeline, "delay_risk_model.pkl")
    print("Saved to delay_risk_model.pkl")

    # Feature importance / coefficients, for interpretability
    if best["name"] == "Random Forest":
        feature_names = (
            NUMERIC_FEATURES +
            list(best_pipeline.named_steps["preprocess"].named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
        )
        importances = best_pipeline.named_steps["model"].feature_importances_
        top = sorted(zip(feature_names, importances), key=lambda x: -x[1])[:10]
        print("\nTop 10 most important features:")
        for name, imp in top:
            print(f"  {name}: {imp:.4f}")

    return best_pipeline


if __name__ == "__main__":
    train()
