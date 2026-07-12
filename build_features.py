"""
Builds the training dataset for the delivery-delay risk model.

CRITICAL design constraint: every feature here must be knowable at the time
an order is PLACED, not after it's delivered. We deliberately exclude
order_delivered_carrier_date and order_delivered_customer_date from features
entirely (they're the outcome, not a predictor) — using them would be data
leakage: the model would "predict" delay using information that only exists
because the order already was or wasn't late.

Target: is_late = 1 if order_delivered_customer_date > order_estimated_delivery_date

Only DELIVERED orders are used for training (order_status = 'delivered' and both
dates present). Canceled/unavailable orders are excluded — a real, stated
limitation: this model predicts delay risk GIVEN an order gets delivered, it does
not predict cancellation risk.
"""

import sqlite3
import pandas as pd
import numpy as np
from math import radians
import holidays
from dateutil.easter import easter
from datetime import timedelta

DB_PATH = "olist.db"

# Official Brazilian national holidays, used to compute proximity-to-holiday
BR_HOLIDAYS = holidays.Brazil(years=[2015, 2016, 2017, 2018, 2019])
HOLIDAY_DATES = sorted(BR_HOLIDAYS.keys())


def days_to_nearest_holiday(dates: pd.Series) -> pd.Series:
    """Minimum distance in days from each purchase date to the nearest
    official Brazilian holiday (before or after), capped at 30 days."""
    holiday_arr = np.array(HOLIDAY_DATES, dtype="datetime64[D]")
    date_arr = dates.dt.date.values.astype("datetime64[D]")
    # For each date, find distance to closest holiday via broadcasting
    diffs = np.abs(date_arr[:, None] - holiday_arr[None, :]).astype("timedelta64[D]").astype(int)
    return pd.Series(np.minimum(diffs.min(axis=1), 30), index=dates.index)


def carnival_season_flag(dates: pd.Series) -> pd.Series:
    """True if within 10 days of Carnival Tuesday for that year — Carnival isn't
    an official national holiday in the `holidays` package (many businesses
    still close for it), but it showed up as a real disruption period in our
    control chart, so it's worth flagging explicitly rather than relying only
    on the generic 'purchase_month' feature to capture it indirectly."""
    def is_near_carnival(d):
        carnival_tuesday = easter(d.year) - timedelta(days=47)  # easter() returns a date object
        return abs((d.date() - carnival_tuesday).days) <= 10
    return dates.apply(is_near_carnival)


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two lat/lon points (vectorized over pandas Series)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371 * c  # Earth radius in km


def build_features() -> pd.DataFrame:
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)

    # --- Base: delivered orders with valid dates only ---
    orders = pd.read_sql("""
        SELECT order_id, customer_id, order_purchase_timestamp, order_approved_at,
               order_delivered_customer_date, order_estimated_delivery_date
        FROM orders
        WHERE order_status = 'delivered'
          AND order_delivered_customer_date IS NOT NULL
          AND order_estimated_delivery_date IS NOT NULL
          AND order_approved_at IS NOT NULL
    """, conn)

    orders["order_purchase_timestamp"] = pd.to_datetime(orders["order_purchase_timestamp"])
    orders["order_approved_at"] = pd.to_datetime(orders["order_approved_at"])
    orders["order_delivered_customer_date"] = pd.to_datetime(orders["order_delivered_customer_date"])
    orders["order_estimated_delivery_date"] = pd.to_datetime(orders["order_estimated_delivery_date"])

    # --- Target ---
    orders["is_late"] = (orders["order_delivered_customer_date"] > orders["order_estimated_delivery_date"]).astype(int)

    # --- Order-time-only features ---
    orders["purchase_month"] = orders["order_purchase_timestamp"].dt.month
    orders["purchase_dayofweek"] = orders["order_purchase_timestamp"].dt.dayofweek
    orders["approval_lag_hours"] = (orders["order_approved_at"] - orders["order_purchase_timestamp"]).dt.total_seconds() / 3600
    orders["estimated_days_to_deliver"] = (orders["order_estimated_delivery_date"] - orders["order_purchase_timestamp"]).dt.days

    # --- New: holiday / seasonality features ---
    # Black Friday isn't an official Brazilian holiday (it's a retail-driven
    # import from the US), so it needs its own explicit flag rather than
    # relying on the holidays package.
    orders["days_to_nearest_holiday"] = days_to_nearest_holiday(orders["order_purchase_timestamp"])
    orders["is_black_friday_week"] = (
        (orders["order_purchase_timestamp"].dt.month == 11) &
        (orders["order_purchase_timestamp"].dt.day >= 20)
    ).astype(int)
    orders["is_carnival_season"] = carnival_season_flag(orders["order_purchase_timestamp"]).astype(int)

    # --- Customer location ---
    customers = pd.read_sql("SELECT customer_id, customer_state, customer_zip_code_prefix FROM customers", conn)
    orders = orders.merge(customers, on="customer_id", how="left")

    # --- Order items aggregated to one row per order ---
    order_items = pd.read_sql("""
        SELECT order_id, product_id, seller_id, price, freight_value
        FROM order_items
    """, conn)
    products = pd.read_sql("SELECT product_id, product_category_name, product_weight_g FROM products", conn)
    category_translation = pd.read_sql(
        "SELECT product_category_name, product_category_name_english FROM category_translation", conn
    )
    products = products.merge(category_translation, on="product_category_name", how="left")
    # Use the ENGLISH category name as the actual feature — training on the raw
    # Portuguese name would silently mismatch every category question asked in
    # English (the router's extraction step produces English names), since only
    # a coincidental few categories like "cool_stuff" happen to already be
    # English in the raw data.
    products["product_category_name"] = products["product_category_name_english"]
    order_items = order_items.merge(products, on="product_id", how="left")

    item_agg = order_items.groupby("order_id").agg(
        num_items=("product_id", "count"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        total_weight_g=("product_weight_g", "sum"),
    ).reset_index()

    # Primary category = the category of the first item in the order (simplification
    # for multi-item, multi-category orders — a reasonable approximation given time constraints)
    primary_category = order_items.sort_values("order_id").groupby("order_id")["product_category_name"].first().reset_index()
    item_agg = item_agg.merge(primary_category, on="order_id", how="left")

    # Primary seller = the seller of the first item, used for seller_state / distance
    primary_seller = order_items.sort_values("order_id").groupby("order_id")["seller_id"].first().reset_index()
    item_agg = item_agg.merge(primary_seller, on="order_id", how="left")

    orders = orders.merge(item_agg, on="order_id", how="left")

    # --- Seller location ---
    sellers = pd.read_sql("SELECT seller_id, seller_state, seller_zip_code_prefix FROM sellers", conn)
    orders = orders.merge(sellers, on="seller_id", how="left")

    # --- New: seller historical late-rate (leakage-safe) ---
    # This is deliberately NOT simply "this seller's overall late rate" — that
    # would leak future orders into predictions about earlier ones. Instead,
    # for each order we only use the seller's track record from orders that
    # happened STRICTLY BEFORE this one (sorted by purchase timestamp). A
    # seller's first-ever order in the dataset has no prior history, so it
    # falls back to the global average late rate (a standard cold-start
    # handling approach).
    orders = orders.sort_values("order_purchase_timestamp").reset_index(drop=True)
    global_late_rate = orders["is_late"].mean()

    def expanding_prior_rate(group):
        # shift(1) excludes the current row itself — only prior orders count
        return group.shift(1).expanding().mean()

    orders["seller_historical_late_rate"] = (
        orders.groupby("seller_id")["is_late"].transform(expanding_prior_rate)
    )
    orders["seller_historical_late_rate"] = orders["seller_historical_late_rate"].fillna(global_late_rate)
    # Also track how much history we actually have for this seller — a rate
    # based on 1 prior order is much less reliable than one based on 200
    orders["seller_prior_order_count"] = orders.groupby("seller_id").cumcount()

    # --- Payments aggregated to one row per order ---
    payments = pd.read_sql("SELECT order_id, payment_type, payment_installments, payment_value FROM order_payments", conn)
    payment_agg = payments.groupby("order_id").agg(
        total_payment_value=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
    ).reset_index()
    primary_payment_type = payments.sort_values("order_id").groupby("order_id")["payment_type"].first().reset_index()
    payment_agg = payment_agg.merge(primary_payment_type, on="order_id", how="left")
    orders = orders.merge(payment_agg, on="order_id", how="left")

    # --- Distance between customer and seller (a real, sensible predictor: farther = likely riskier) ---
    geo = pd.read_sql("""
        SELECT geolocation_zip_code_prefix AS zip, AVG(geolocation_lat) AS lat, AVG(geolocation_lng) AS lng
        FROM geolocation GROUP BY geolocation_zip_code_prefix
    """, conn)
    conn.close()

    orders = orders.merge(
        geo.rename(columns={"zip": "customer_zip_code_prefix", "lat": "cust_lat", "lng": "cust_lng"}),
        on="customer_zip_code_prefix", how="left"
    )
    orders = orders.merge(
        geo.rename(columns={"zip": "seller_zip_code_prefix", "lat": "seller_lat", "lng": "seller_lng"}),
        on="seller_zip_code_prefix", how="left"
    )
    orders["distance_km"] = haversine_km(
        orders["cust_lat"], orders["cust_lng"], orders["seller_lat"], orders["seller_lng"]
    )

    # --- Final feature set ---
    feature_cols = [
        "purchase_month", "purchase_dayofweek", "approval_lag_hours", "estimated_days_to_deliver",
        "customer_state", "seller_state", "num_items", "total_price", "total_freight",
        "total_weight_g", "product_category_name", "total_payment_value", "max_installments",
        "payment_type", "distance_km",
        "days_to_nearest_holiday", "is_black_friday_week", "is_carnival_season",
        "seller_historical_late_rate", "seller_prior_order_count",
    ]
    df = orders[feature_cols + ["is_late"]].copy()

    # Drop rows with missing critical values (a small fraction — some orders have no
    # matching geolocation entry for their zip prefix, missing product weight/category
    # (the same raw-data gap found during the SQL agent build), or (rarely) no payment
    # row at all).
    before = len(df)
    df = df.dropna(subset=[
        "distance_km", "total_weight_g", "customer_state", "seller_state",
        "product_category_name", "total_payment_value", "max_installments", "payment_type",
    ])
    after = len(df)
    print(f"Dropped {before - after:,} rows with missing features ({(before-after)/before*100:.1f}%). Kept {after:,}.")

    return df


if __name__ == "__main__":
    df = build_features()
    print(df.shape)
    print(df["is_late"].value_counts(normalize=True))
    df.to_csv("delay_features.csv", index=False)
    print("Saved to delay_features.csv")
