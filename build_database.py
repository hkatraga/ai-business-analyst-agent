"""
Builds olist.db: a single SQLite database from the 9 Olist CSVs,
with explicit types, foreign keys, and indexes on join columns.

This is the database the agent queries. Wrapped as a function (build())
so app.py can call it automatically on first launch if olist.db doesn't
exist yet — this matters for cloud deployment, since the 168MB database
file itself is too large for GitHub (100MB per-file limit) but the
source CSVs are not, so the app builds its own database on first boot.
"""

import sqlite3
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
DB_PATH = "olist.db"

SCHEMA = """
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    customer_unique_id TEXT,
    customer_zip_code_prefix TEXT,
    customer_city TEXT,
    customer_state TEXT
);

CREATE TABLE sellers (
    seller_id TEXT PRIMARY KEY,
    seller_zip_code_prefix TEXT,
    seller_city TEXT,
    seller_state TEXT
);

CREATE TABLE category_translation (
    product_category_name TEXT PRIMARY KEY,
    product_category_name_english TEXT
);

CREATE TABLE products (
    product_id TEXT PRIMARY KEY,
    product_category_name TEXT,
    product_name_lenght REAL,
    product_description_lenght REAL,
    product_photos_qty REAL,
    product_weight_g REAL,
    product_length_cm REAL,
    product_height_cm REAL,
    product_width_cm REAL,
    FOREIGN KEY (product_category_name) REFERENCES category_translation(product_category_name)
);

CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT,
    order_status TEXT,
    order_purchase_timestamp TEXT,
    order_approved_at TEXT,
    order_delivered_carrier_date TEXT,
    order_delivered_customer_date TEXT,
    order_estimated_delivery_date TEXT,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE order_items (
    order_id TEXT,
    order_item_id INTEGER,
    product_id TEXT,
    seller_id TEXT,
    shipping_limit_date TEXT,
    price REAL,
    freight_value REAL,
    PRIMARY KEY (order_id, order_item_id),
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id),
    FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
);

CREATE TABLE order_payments (
    order_id TEXT,
    payment_sequential INTEGER,
    payment_type TEXT,
    payment_installments INTEGER,
    payment_value REAL,
    PRIMARY KEY (order_id, payment_sequential),
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

CREATE TABLE order_reviews (
    review_id TEXT,
    order_id TEXT,
    review_score INTEGER,
    review_comment_title TEXT,
    review_comment_message TEXT,
    review_creation_date TEXT,
    review_answer_timestamp TEXT,
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

CREATE TABLE geolocation (
    geolocation_zip_code_prefix TEXT,
    geolocation_lat REAL,
    geolocation_lng REAL,
    geolocation_city TEXT,
    geolocation_state TEXT
);
"""

LOAD_ORDER = [
    ("customers", "olist_customers_dataset.csv"),
    ("sellers", "olist_sellers_dataset.csv"),
    ("category_translation", "product_category_name_translation.csv"),
    ("products", "olist_products_dataset.csv"),
    ("orders", "olist_orders_dataset.csv"),
    ("order_items", "olist_order_items_dataset.csv"),
    ("order_payments", "olist_order_payments_dataset.csv"),
    ("order_reviews", "olist_order_reviews_dataset.csv"),
    ("geolocation", "olist_geolocation_dataset.csv"),
]

INDEXES = """
CREATE INDEX idx_orders_customer_id ON orders(customer_id);
CREATE INDEX idx_order_items_order_id ON order_items(order_id);
CREATE INDEX idx_order_items_product_id ON order_items(product_id);
CREATE INDEX idx_order_items_seller_id ON order_items(seller_id);
CREATE INDEX idx_order_payments_order_id ON order_payments(order_id);
CREATE INDEX idx_order_reviews_order_id ON order_reviews(order_id);
CREATE INDEX idx_products_category ON products(product_category_name);
CREATE INDEX idx_geolocation_zip ON geolocation(geolocation_zip_code_prefix);
"""


def build(progress_callback=None):
    """Builds olist.db from the source CSVs. progress_callback, if given,
    is called with a status string after each step (used to show progress
    in the Streamlit UI during first-time cloud setup)."""

    def report(msg):
        print(msg)
        if progress_callback:
            progress_callback(msg)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = ON;")

    cur.executescript(SCHEMA)
    conn.commit()
    report("Tables created.")

    for table_name, filename in LOAD_ORDER:
        df = pd.read_csv(DATA_DIR / filename)

        # Data quality fix: 2 product categories exist in the products CSV
        # but are missing from the translation CSV (a real gap in Olist's
        # own published data). Patch them in so the foreign key holds.
        if table_name == "category_translation":
            missing_translations = pd.DataFrame([
                {"product_category_name": "pc_gamer",
                 "product_category_name_english": "pc_gaming"},
                {"product_category_name": "portateis_cozinha_e_preparadores_de_alimentos",
                 "product_category_name_english": "kitchen_portable_appliances"},
            ])
            df = pd.concat([df, missing_translations], ignore_index=True)

        df.to_sql(table_name, conn, if_exists="append", index=False)
        report(f"Loaded {len(df):,} rows into {table_name}")

    conn.commit()

    cur.executescript(INDEXES)
    conn.commit()
    report("Indexes created.")

    conn.close()
    report(f"Done. Database saved to {DB_PATH}")


if __name__ == "__main__":
    build()
