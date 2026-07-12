"""
Wraps the trained delivery-delay risk model in a business-friendly prediction
function. This is what the agent calls when a question is a hypothetical /
"what-if" prediction rather than a historical lookup (which SQL already
handles perfectly well on its own).
"""

import joblib
import json
import pandas as pd
from pathlib import Path

MODEL_PATH = "delay_risk_model.pkl"
STATE_DISTANCES_PATH = "state_distances.json"

_model = None  # loaded lazily so importing this module doesn't require the .pkl to exist yet
_state_distances = None


def _get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def _get_state_distances():
    global _state_distances
    if _state_distances is None:
        _state_distances = json.loads(Path(STATE_DISTANCES_PATH).read_text())
    return _state_distances


def get_real_distance_km(customer_state: str, seller_state: str) -> float:
    """Looks up the real, data-computed centroid-to-centroid distance between
    two Brazilian states. This replaced an earlier version that asked the LLM
    to *estimate* this distance from general geography knowledge — a genuine
    bug, since we already have exact geolocation data sitting in the database
    and had no reason to rely on a guess. Falls back to 500km (a rough
    national-average distance) if a state code isn't recognized."""
    distances = _get_state_distances()
    try:
        return distances[customer_state.upper()][seller_state.upper()]
    except KeyError:
        return 500.0


GLOBAL_LATE_RATE = 0.081  # overall historical late rate, used as the default assumption
                          # for a seller with no specified track record (cold-start default)


def predict_delay_risk(
    customer_state: str,
    seller_state: str,
    product_category_name: str,
    total_price: float,
    total_freight: float,
    total_weight_g: float,
    num_items: int = 1,
    max_installments: int = 1,
    payment_type: str = "credit_card",
    purchase_month: int = 6,
    purchase_dayofweek: int = 2,
    approval_lag_hours: float = 12.0,
    estimated_days_to_deliver: int = 15,
    distance_km: float = None,
    days_to_nearest_holiday: int = 15,
    is_black_friday_week: int = 0,
    is_carnival_season: int = 0,
    seller_historical_late_rate: float = GLOBAL_LATE_RATE,
    seller_prior_order_count: int = 50,
) -> dict:
    """Returns a dict with the predicted probability of late delivery and a
    plain-language risk category. All inputs correspond to information known
    at order-placement time — nothing here requires knowing the delivery
    outcome in advance (that would be the exact leakage mistake we deliberately
    avoided when building this model).

    distance_km: if not provided, computed automatically from real geolocation
    data based on customer_state/seller_state — do not pass a guessed value
    unless you specifically want to override the real computed distance.

    seller_historical_late_rate / seller_prior_order_count default to a
    "typical established seller" assumption (the overall average late rate,
    50 prior orders) when a specific seller's real track record isn't known —
    e.g. for a genuinely hypothetical future seller. If you DO know a real
    seller's actual track record, pass it in for a more accurate prediction."""

    model = _get_model()

    if distance_km is None:
        distance_km = get_real_distance_km(customer_state, seller_state)

    row = pd.DataFrame([{
        "purchase_month": purchase_month,
        "purchase_dayofweek": purchase_dayofweek,
        "approval_lag_hours": approval_lag_hours,
        "estimated_days_to_deliver": estimated_days_to_deliver,
        "num_items": num_items,
        "total_price": total_price,
        "total_freight": total_freight,
        "total_weight_g": total_weight_g,
        "total_payment_value": total_price + total_freight,
        "max_installments": max_installments,
        "distance_km": distance_km,
        "days_to_nearest_holiday": days_to_nearest_holiday,
        "is_black_friday_week": is_black_friday_week,
        "is_carnival_season": is_carnival_season,
        "seller_historical_late_rate": seller_historical_late_rate,
        "seller_prior_order_count": seller_prior_order_count,
        "customer_state": customer_state,
        "seller_state": seller_state,
        "product_category_name": product_category_name,
        "payment_type": payment_type,
    }])

    probability = model.predict_proba(row)[0][1]

    if probability < 0.10:
        risk_label = "Low"
    elif probability < 0.25:
        risk_label = "Moderate"
    else:
        risk_label = "High"

    return {
        "probability_late": round(float(probability), 4),
        "risk_label": risk_label,
        "inputs_used": row.iloc[0].to_dict(),
    }


if __name__ == "__main__":
    # Quick manual sanity check with two contrasting scenarios
    print("Scenario 1: nearby, cheap, light item")
    print(predict_delay_risk(
        customer_state="SP", seller_state="SP", product_category_name="cool_stuff",
        total_price=50, total_freight=10, total_weight_g=500, distance_km=50,
    ))

    print("\nScenario 2: far, heavy, expensive item, long installments")
    print(predict_delay_risk(
        customer_state="RR", seller_state="SP", product_category_name="furniture_decor",
        total_price=800, total_freight=120, total_weight_g=25000,
        max_installments=10, distance_km=3000,
    ))
