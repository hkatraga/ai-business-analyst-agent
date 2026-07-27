"""
Deterministic verification checks — no LLM calls, pure Python, fast, and
(critically) each one is built directly from an ACTUAL bug found during this
project's development, not a generic "check everything" wishlist. Every
function below is tested against a reconstruction of the real bug it targets
before being trusted (see test_verifier_checks.py).

This module only contains checks that can be verified with plain code. The
harder, more semantic checks (does an ordinal claim match its row's actual
value, does the answer respect known domain facts like review-score direction
or Brazilian state codes) need judgment and live in llm_audit.py instead —
splitting it this way means the checks that CAN be made airtight with code
are, rather than everything being fuzzy.
"""

import re


def check_uniform_result(columns: list, rows: list) -> list:
    """Bug #8 pattern: a percentage/rate column that's ~100% (or ~0%) across
    EVERY row is a strong signal of a self-referential denominator (the
    numerator and denominator came from the same filtered set), not a real
    finding. Flags any numeric column where all values sit within 1 percentage
    point of 0 or 100, but only when there are enough rows to make "always
    identical" meaningful (a single-row result naturally has no comparison)."""
    if len(rows) < 3:
        return []

    issues = []
    for col_idx, col_name in enumerate(columns):
        name_lower = col_name.lower()
        if not any(kw in name_lower for kw in ("percent", "pct", "rate", "ratio")):
            continue
        try:
            values = [float(row[col_idx]) for row in rows if row[col_idx] is not None]
        except (ValueError, TypeError, IndexError):
            continue
        if len(values) < 3:
            continue

        # Handle both 0-1 and 0-100 scales
        scale_max = 100 if max(values) > 1.5 else 1
        near_max = scale_max - (scale_max * 0.01)
        near_min = scale_max * 0.01

        if all(v >= near_max for v in values):
            issues.append(
                f"Column '{col_name}' is ~100% for all {len(values)} rows — likely a "
                f"self-referential denominator (numerator and denominator computed from "
                f"the same filtered set) rather than a real finding. Re-check that the "
                f"denominator uses a broader condition than the numerator."
            )
        elif all(v <= near_min for v in values):
            issues.append(
                f"Column '{col_name}' is ~0% for all {len(values)} rows — check whether "
                f"the numerator and denominator conditions are accidentally mutually "
                f"exclusive, which would trivially always yield 0."
            )
    return issues


def check_order_items_overcounting(sql: str) -> list:
    """Bug #5 pattern: counting rows from order_items (which has one row per
    ITEM, not per order) without DISTINCT silently inflates any 'count of
    orders' by however many multi-item orders exist. This is a heuristic text
    check on the SQL — it can have false positives/negatives, so it's phrased
    as a caution to re-check, not a hard failure."""
    if "order_items" not in sql.lower():
        return []

    issues = []
    # Look for COUNT(...) that does NOT contain DISTINCT, where the query also
    # references order_items — the risky pattern is COUNT(x) or COUNT(*) used
    # to count "orders" when the FROM/JOIN includes order_items.
    count_calls = re.findall(r"COUNT\s*\(([^)]*)\)", sql, re.IGNORECASE)
    for call in count_calls:
        if "distinct" not in call.lower():
            issues.append(
                f"Found COUNT({call.strip()}) without DISTINCT in a query that joins "
                f"order_items. If this is meant to count ORDERS (not items), an order "
                f"with multiple items will be counted multiple times. Verify this is "
                f"intentionally counting items, or add DISTINCT on order_id."
            )
    return issues


def _group_col_entity_key(col: str) -> str:
    """Best-effort guess at 'which entity does this GROUP BY column describe'.
    Prefers the table alias/qualifier (e.g. 's' in 's.seller_state'). Falls
    back to the column name's first underscore-separated token (e.g.
    'seller' in 'seller_state') when no qualifier is present, so unqualified
    SQL is still handled."""
    col = col.strip()
    if "." in col:
        return col.split(".")[0].strip()
    return col.split("_")[0].strip()


def check_flat_limit_on_grouped_ranking(sql: str) -> list:
    """Bug #3 pattern: a query that GROUPs BY one column (e.g. state) but also
    ranks/breaks down BY A SECOND, INDEPENDENT dimension (e.g. category) needs
    a per-group limit (ROW_NUMBER() OVER PARTITION BY...), not one flat LIMIT —
    otherwise the first group alphabetically/numerically consumes the entire
    limit and every other group is silently invisible. This is a heuristic: it
    flags when a query GROUPs BY two+ columns from DIFFERENT entities AND has
    a flat LIMIT with no PARTITION BY / ROW_NUMBER present, which is exactly
    the shape that caused bug #3.

    IMPORTANT — same-entity columns are NOT a multi-dimension breakdown.
    Grouping by e.g. `s.seller_id, s.seller_city, s.seller_state` is really
    just grouping by "seller" — city/state are descriptive attributes of one
    seller, not an independent second ranking dimension. A real false
    positive caught live: a top-sellers query grouped by seller_id plus its
    city/state (to display them), got flagged as if it needed a per-state
    breakdown, and the "corrected" answer added an unwarranted hedge implying
    the ranking was incomplete. This function now checks whether the GROUP BY
    columns share a table qualifier (or name prefix, if unqualified) — if
    they all point to the same entity, it's a single-dimension ranking and a
    flat LIMIT is correct."""
    sql_lower = sql.lower()
    if "row_number" in sql_lower or "partition by" in sql_lower:
        return []  # already using the correct per-group pattern

    # Use the LAST GROUP BY in the query, not the first. A multi-CTE query can
    # have several GROUP BY clauses for entirely different purposes (e.g. one
    # CTE grouping by state+year to compute yearly totals, then a later CTE
    # grouping by state alone to rank a single computed metric) — matching the
    # first one found anywhere in the text pairs the wrong GROUP BY with the
    # final LIMIT and produces a false positive, exactly like a real case we
    # caught: an early 2-column GROUP BY in one CTE was wrongly blamed for a
    # LIMIT that actually belonged to a later, single-column GROUP BY.
    group_by_matches = list(re.finditer(r"group by\s+(.+?)(?:having|order by|limit|\)|$)", sql_lower, re.DOTALL))
    has_flat_limit = re.search(r"limit\s+\d+", sql_lower) is not None

    if group_by_matches and has_flat_limit:
        last_group_by = group_by_matches[-1]
        group_cols = [c.strip() for c in last_group_by.group(1).split(",") if c.strip()]

        if len(group_cols) >= 2:
            entity_keys = {_group_col_entity_key(c) for c in group_cols}
            if len(entity_keys) < 2:
                # All GROUP BY columns describe the same entity (same table
                # alias, or same name prefix) — this is a single-dimension
                # ranking, not a per-group breakdown. A flat LIMIT is correct.
                return []

            issues = [
                f"Query's final GROUP BY has {len(group_cols)} columns ({', '.join(group_cols)}) "
                f"spanning what look like different entities/dimensions, but uses a flat LIMIT "
                f"with no ROW_NUMBER()/PARTITION BY. If this is meant to show a breakdown across "
                f"multiple groups (e.g. top items PER state), a flat LIMIT will let the first "
                f"group alone consume the entire limit, hiding every other group."
            ]
            return issues
    return []


def check_extreme_growth_rate(columns: list, rows: list) -> list:
    """Real case found during live testing: a query correctly computed 874%
    year-over-year sales growth for a state — mathematically correct, but the
    baseline year had exactly ONE order. A percentage built on a baseline that
    small is technically accurate and practically meaningless; a single
    different order would have swung the "growth rate" wildly with no real
    change in the business story. This check can't see the baseline value
    directly (it's often only in an intermediate CTE, not the final result),
    so it flags on the RESULT side instead: any column that looks like a
    growth/change metric with an extreme value is worth a manual check of the
    baseline period's volume before trusting it as a real trend."""
    if not rows:
        return []

    issues = []
    growth_keywords = ("growth", "change", "yoy", "pct_change", "increase", "delta")
    for col_idx, col_name in enumerate(columns):
        name_lower = col_name.lower()
        if not any(kw in name_lower for kw in growth_keywords):
            continue
        try:
            values = [float(row[col_idx]) for row in rows if row[col_idx] is not None]
        except (ValueError, TypeError, IndexError):
            continue
        if not values:
            continue

        # Handles both representations: a raw ratio (e.g. 8.74 meaning +874%)
        # or an already-scaled percentage number (e.g. 874.48). 200%/2.0x is
        # the flagging threshold either way — comfortably above ordinary
        # strong growth (e.g. doubling = 100%/1.0x) but well below the kind of
        # number a near-zero baseline produces.
        extreme = [v for v in values if abs(v) > 2.0 or abs(v) > 200]
        if extreme:
            worst = max(extreme, key=abs)
            issues.append(
                f"Column '{col_name}' shows an extreme value ({worst}) suggesting a very large "
                f"percentage change. Large growth/change percentages are often driven by a tiny "
                f"baseline period (e.g. comparing against a period with very few orders) — "
                f"technically correct but practically misleading. Verify the baseline period's "
                f"volume before treating this as a meaningful trend."
            )
    return issues


def check_prediction_plausibility(probability: float, defaulted_fields: list, answer_text: str) -> list:
    """Two ML-tool-specific checks:
    1. Bug-adjacent: the trained model has NEVER produced a probability above
       0.43 across 19,000 real test predictions (verified directly against the
       test set, not guessed). A prediction meaningfully above that range is
       a red flag worth surfacing, not silently trusting.
    2. Bug #14 pattern: if significant inputs (price/weight/installments) were
       defaulted rather than stated in the question, the answer should
       actually disclose that, not just silently use made-up numbers dressed
       up as a precise percentage."""
    issues = []
    if probability > 0.55:
        issues.append(
            f"Predicted probability ({probability:.1%}) is well outside the range the model "
            f"has ever actually produced on real test data (max observed: 43%). Double-check "
            f"the inputs for this prediction are realistic, not extreme/out-of-distribution values."
        )

    significant_defaults = [f for f in defaulted_fields if f in
                             ("total_price", "total_weight_g", "total_freight", "max_installments")]
    if significant_defaults:
        mentions_assumption = any(
            kw in answer_text.lower() for kw in ("assum", "default", "not specified", "wasn't stated", "not mentioned")
        )
        if not mentions_assumption:
            issues.append(
                f"Significant inputs were defaulted ({', '.join(significant_defaults)}) but the "
                f"answer doesn't appear to disclose this assumption to the reader."
            )
    return issues


def run_deterministic_checks(result: dict) -> list:
    """Top-level entry point. Takes a result dict from router.answer_business_question
    and runs all applicable deterministic checks based on which tool produced it."""
    all_issues = []

    if result.get("tool_used") == "sql":
        sql = result.get("final_sql") or ""
        trace = result.get("trace", [])
        if sql:
            all_issues += check_order_items_overcounting(sql)
            all_issues += check_flat_limit_on_grouped_ranking(sql)
        if trace and trace[-1].get("status") == "success":
            columns = trace[-1].get("columns", [])
            preview = trace[-1].get("result_preview", [])
            if columns and preview:
                all_issues += check_uniform_result(columns, preview)
                all_issues += check_extreme_growth_rate(columns, preview)

    elif result.get("tool_used") == "predict":
        prediction = result.get("prediction", {})
        defaulted = result.get("defaulted_fields", [])
        answer = result.get("answer", "")
        all_issues += check_prediction_plausibility(
            prediction.get("probability_late", 0), defaulted, answer
        )

    return all_issues
