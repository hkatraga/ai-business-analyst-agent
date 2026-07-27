"""
Tests each deterministic check against a reconstruction of the REAL bug it's
meant to catch, plus a "should NOT flag" clean case for each — so we know
both that it catches real problems and that it doesn't cry wolf on fine SQL.
"""

from verifier_checks import (
    check_uniform_result, check_order_items_overcounting,
    check_flat_limit_on_grouped_ranking, check_prediction_plausibility,
    check_extreme_growth_rate,
)

passed = 0
failed = 0


def check(label, condition):
    global passed, failed
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    if condition:
        passed += 1
    else:
        failed += 1


# --- Bug #8 reconstruction: trivial 100% denominator ---
bug8_columns = ["customer_state", "num_orders", "percentage"]
bug8_rows = [("SP", 2296, 100.0), ("RJ", 1010, 100.0), ("MG", 814, 100.0), ("RN", 54, 100.0)]
issues = check_uniform_result(bug8_columns, bug8_rows)
check("Bug #8 (trivial 100%) is caught", len(issues) == 1 and "100%" in issues[0])

# Clean case: real varied percentages (the actual FIXED bug #8 result) should NOT flag
clean_rows = [("SE", 320, 24.71), ("TO", 210, 23.64), ("MG", 890, 14.04), ("SP", 2100, 14.98)]
issues = check_uniform_result(bug8_columns, clean_rows)
check("Varied real percentages do NOT falsely flag", len(issues) == 0)

# --- Bug #5 reconstruction: COUNT without DISTINCT via order_items ---
bug5_sql = """
SELECT oi.seller_id, COUNT(oi.order_id) AS late_delivery_count
FROM order_items oi JOIN orders o ON oi.order_id = o.order_id
WHERE o.order_delivered_customer_date > o.order_estimated_delivery_date
GROUP BY oi.seller_id ORDER BY late_delivery_count DESC LIMIT 5
"""
issues = check_order_items_overcounting(bug5_sql)
check("Bug #5 (COUNT without DISTINCT) is caught", len(issues) == 1)

# Clean case: the actual FIXED version using COUNT(DISTINCT ...) should NOT flag
bug5_fixed_sql = """
SELECT oi.seller_id, COUNT(DISTINCT oi.order_id) AS num_late_deliveries
FROM order_items oi JOIN orders o ON oi.order_id = o.order_id
WHERE o.order_delivered_customer_date > o.order_estimated_delivery_date
GROUP BY oi.seller_id ORDER BY num_late_deliveries DESC LIMIT 5
"""
issues = check_order_items_overcounting(bug5_fixed_sql)
check("Fixed COUNT(DISTINCT ...) does NOT falsely flag", len(issues) == 0)

# --- Bug #3 reconstruction: flat LIMIT cutting off grouped ranking ---
bug3_sql = """
SELECT c.customer_state, ct.product_category_name_english, AVG(orv.review_score) AS avg_score
FROM orders o JOIN customers c ON o.customer_id = c.customer_id
JOIN order_reviews orv ON o.order_id = orv.order_id
JOIN order_items oi ON o.order_id = oi.order_id
JOIN products p ON oi.product_id = p.product_id
JOIN category_translation ct ON p.product_category_name = ct.product_category_name
GROUP BY c.customer_state, ct.product_category_name_english
ORDER BY c.customer_state, avg_score ASC LIMIT 20
"""
issues = check_flat_limit_on_grouped_ranking(bug3_sql)
check("Bug #3 (flat LIMIT on 2-column GROUP BY, different entities) is caught", len(issues) == 1)

# Clean case: the actual FIXED version using ROW_NUMBER/PARTITION BY should NOT flag
bug3_fixed_sql = """
WITH ranked AS (
  SELECT customer_state, product_category_name_english, avg_score,
         ROW_NUMBER() OVER (PARTITION BY customer_state ORDER BY avg_score) AS rn
  FROM category_scores
) SELECT * FROM ranked WHERE rn <= 3 ORDER BY customer_state, avg_score
"""
issues = check_flat_limit_on_grouped_ranking(bug3_fixed_sql)
check("Fixed ROW_NUMBER/PARTITION BY does NOT falsely flag", len(issues) == 0)

# Clean case: single-dimension grouping with flat LIMIT is totally fine, should NOT flag
single_group_sql = """
SELECT customer_state, AVG(review_score) as avg_score FROM reviews
GROUP BY customer_state ORDER BY avg_score LIMIT 10
"""
issues = check_flat_limit_on_grouped_ranking(single_group_sql)
check("Single-column GROUP BY with flat LIMIT does NOT falsely flag", len(issues) == 0)

# Regression test: a real false positive caught during live testing. Multi-CTE
# query where an EARLY CTE has a 2-column GROUP BY (for a different purpose:
# computing yearly totals per state) and a LATER CTE has a single-column
# GROUP BY that's actually what the final LIMIT applies to. The first version
# of this check wrongly matched the first GROUP BY it found anywhere in the
# text, flagging a perfectly correct query.
multi_cte_sql = """
WITH region_sales AS (
  SELECT c.customer_state AS region, STRFTIME('%Y', o.order_purchase_timestamp) AS year,
         SUM(oi.price + oi.freight_value) AS total_sales
  FROM orders o JOIN customers c ON o.customer_id = c.customer_id
  JOIN order_items oi ON o.order_id = oi.order_id
  WHERE o.order_status = 'delivered'
  GROUP BY c.customer_state, STRFTIME('%Y', o.order_purchase_timestamp)
),
sales_growth AS (
  SELECT region, (total_sales_2017 - total_sales_2016) / total_sales_2016 AS sales_growth
  FROM (
    SELECT region,
           SUM(CASE WHEN year = '2016' THEN total_sales ELSE 0 END) AS total_sales_2016,
           SUM(CASE WHEN year = '2017' THEN total_sales ELSE 0 END) AS total_sales_2017
    FROM region_sales GROUP BY region
  ) subquery
  WHERE total_sales_2016 > 0
)
SELECT region, sales_growth FROM sales_growth ORDER BY sales_growth DESC LIMIT 1
"""
issues = check_flat_limit_on_grouped_ranking(multi_cte_sql)
check("REGRESSION: multi-CTE query with unrelated early 2-col GROUP BY does NOT falsely flag", len(issues) == 0)

# Regression test: a real false positive caught live on 2026-07-27. A
# top-sellers query grouped by seller_id + seller_city + seller_state — all
# describing ONE entity (the seller) via the same table alias `s` — was
# wrongly flagged as if it needed a per-state breakdown with ROW_NUMBER/
# PARTITION BY. The "corrected" answer then added an unwarranted hedge
# implying the ranking was incomplete, when the query (and answer) were
# correct as-is: the question asked for one flat ranked list of sellers,
# not a per-state breakdown, and city/state here are just descriptive
# attributes of the seller being displayed, not a second ranking dimension.
same_entity_sql = """
SELECT s.seller_id, s.seller_city, s.seller_state, COUNT(DISTINCT oi.order_id) AS num_delayed_orders
FROM sellers s
JOIN order_items oi ON s.seller_id = oi.seller_id
JOIN orders o ON oi.order_id = o.order_id
WHERE o.order_delivered_customer_date > o.order_estimated_delivery_date
GROUP BY s.seller_id, s.seller_city, s.seller_state
ORDER BY num_delayed_orders DESC LIMIT 20
"""
issues = check_flat_limit_on_grouped_ranking(same_entity_sql)
check("REGRESSION: same-entity GROUP BY (seller_id+city+state) does NOT falsely flag", len(issues) == 0)

# Sanity check: genuinely different entities/dimensions, even WITHOUT table
# aliases, should still be caught (falls back to comparing name prefixes).
different_unqualified_sql = """
SELECT customer_state, product_category_name, COUNT(*) AS n
FROM some_view
GROUP BY customer_state, product_category_name
ORDER BY n DESC LIMIT 10
"""
issues = check_flat_limit_on_grouped_ranking(different_unqualified_sql)
check("Different entities without aliases (state + category) still caught", len(issues) == 1)

# --- Bug #10-adjacent: implausible prediction probability ---
issues = check_prediction_plausibility(0.75, [], "Some answer text.")
check("Implausibly high probability (75%) is caught", len(issues) == 1)

issues = check_prediction_plausibility(0.12, [], "Some answer text.")
check("Plausible probability (12%) does NOT falsely flag", len(issues) == 0)

# --- Bug #14 reconstruction: undisclosed defaults ---
issues = check_prediction_plausibility(0.12, ["total_price", "total_weight_g"], "The risk is low based on distance.")
check("Undisclosed significant defaults are caught", len(issues) == 1)

issues = check_prediction_plausibility(0.12, ["total_price"], "Note: price was not specified, so we assumed a typical value.")
check("Properly disclosed defaults do NOT falsely flag", len(issues) == 0)

# --- Real case found live: extreme growth % driven by a near-zero baseline ---
# (state MT: 1 order in 2016, 409 orders in 2017 -> mathematically correct
# 874% "growth" that's practically meaningless given the tiny 2016 baseline)
growth_columns = ["region", "sales_growth"]
extreme_growth_rows = [("MT", 8.7448), ("SP", 0.15), ("RJ", 0.22)]
issues = check_extreme_growth_rate(growth_columns, extreme_growth_rows)
check("Real case: extreme growth from tiny baseline (MT, 874%) is caught", len(issues) == 1)

# Clean case: normal, reasonable growth rates should NOT flag
normal_growth_rows = [("SP", 0.15), ("RJ", 0.22), ("MG", 0.08), ("BA", -0.05)]
issues = check_extreme_growth_rate(growth_columns, normal_growth_rows)
check("Normal growth rates (8-22%) do NOT falsely flag", len(issues) == 0)

# Same real case but if the SQL had multiplied by 100 (percentage-scale representation)
extreme_growth_pct_rows = [("MT", 874.48), ("SP", 15.0), ("RJ", 22.0)]
issues = check_extreme_growth_rate(growth_columns, extreme_growth_pct_rows)
check("Extreme growth in percentage-scale representation (874.48) is also caught", len(issues) == 1)

print(f"\n{passed} passed, {failed} failed")
if failed:
    raise SystemExit(1)
