"""
Human-written data dictionary for the Olist database.

This is deliberately NOT auto-generated from PRAGMA table_info alone —
column names and types tell the agent structure, but not meaning or
business context. This description is what gets placed in the agent's
system prompt so it can reason about which tables answer a given
question, before it ever touches real data.
"""

SCHEMA_DESCRIPTION = """
DATABASE: olist.db (SQLite) — Brazilian e-commerce marketplace, ~99,000 orders, 2016-2018.

TABLES AND THEIR BUSINESS MEANING:

customers
  - customer_id (PK): a per-order customer identifier (a repeat customer gets a
    new customer_id on each order — use customer_unique_id to track the same
    real person across multiple orders).
  - customer_unique_id: the stable identifier for a real customer across orders.
  - customer_zip_code_prefix, customer_city, customer_state: customer location.

orders
  - order_id (PK): one row per order.
  - customer_id (FK -> customers.customer_id)
  - order_status: e.g. 'delivered', 'shipped', 'canceled', 'unavailable'.
  - order_purchase_timestamp: when the order was placed.
  - order_approved_at: when payment was approved.
  - order_delivered_carrier_date: when it was handed to the shipping carrier.
  - order_delivered_customer_date: when it actually reached the customer (NULL if not yet delivered).
  - order_estimated_delivery_date: the delivery date PROMISED to the customer at purchase time.
  - Delivery performance / delay = order_delivered_customer_date vs order_estimated_delivery_date.
    A delay means delivered_customer_date > estimated_delivery_date.

order_items
  - Composite PK (order_id, order_item_id): one row per item within an order
    (an order can contain multiple items, possibly from different sellers).
  - product_id (FK -> products.product_id)
  - seller_id (FK -> sellers.seller_id)
  - price: item price (does NOT include freight).
  - freight_value: shipping cost for this item.
  - shipping_limit_date: the deadline the SELLER had to hand the item to the carrier.

order_payments
  - Composite PK (order_id, payment_sequential): an order can have multiple
    payment rows (e.g. split across payment methods).
  - payment_type: 'credit_card', 'boleto', 'voucher', 'debit_card'.
  - payment_installments: number of installments (common in Brazil).
  - payment_value: amount for this payment row. Sum across rows per order_id
    for total order payment value.

order_reviews
  - order_id (FK -> orders.order_id). NOTE: not a strict 1:1 — some orders have
    no review, and rarely more than one.
  - review_score: 1 to 5, numeric customer satisfaction rating. Use this for
    quantitative "review sentiment" analysis — it's language-independent.
  - review_comment_message: free-text comment, written in PORTUGUESE. Do not
    attempt sentiment analysis directly on this text unless explicitly asked;
    prefer review_score for sentiment/satisfaction questions.

products
  - product_id (PK)
  - product_category_name (FK -> category_translation.product_category_name),
    in PORTUGUESE. Join to category_translation for the English name.
  - product_weight_g, product_length_cm, product_height_cm, product_width_cm:
    physical dimensions, relevant to freight cost analysis.

category_translation
  - Maps product_category_name (Portuguese) -> product_category_name_english.
    ALWAYS join through this table when reporting category names to the user.

sellers
  - seller_id (PK), seller_zip_code_prefix, seller_city, seller_state.

geolocation
  - Maps a zip_code_prefix -> latitude/longitude. Many-to-many-ish (a zip prefix
    can have multiple lat/lng rows from different geocoding samples) — if you
    need ONE coordinate per zip, aggregate (e.g. AVG or pick MIN row) rather
    than joining directly, or you will multiply row counts.

KEY RELATIONSHIPS FOR JOINS:
  orders.customer_id -> customers.customer_id
  order_items.order_id -> orders.order_id
  order_items.product_id -> products.product_id
  order_items.seller_id -> sellers.seller_id
  order_payments.order_id -> orders.order_id
  order_reviews.order_id -> orders.order_id
  products.product_category_name -> category_translation.product_category_name
  customers.customer_zip_code_prefix -> geolocation.geolocation_zip_code_prefix
  sellers.seller_zip_code_prefix -> geolocation.geolocation_zip_code_prefix

COMMON PITFALLS TO AVOID:
  - Joining order_items to order_payments or order_reviews directly can
    duplicate rows if an order has multiple items — aggregate first or be
    careful with COUNT(DISTINCT ...).
  - geolocation has multiple rows per zip prefix; joining it naively inflates
    row counts. Aggregate to one row per zip if precision isn't needed.
  - order_delivered_customer_date is NULL for orders not yet delivered/canceled
    — filter or handle NULLs explicitly in date comparisons.
"""
