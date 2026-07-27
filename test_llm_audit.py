"""
Tests llm_audit.py against reconstructions of REAL bugs found during this
project (the geographic hallucination, ordinal mismatch, and score-direction
inversion), plus a clean case. This mirrors test_verifier_checks.py, but for
the LLM-based semantic audit rather than the deterministic checks — that
audit has never actually been tested until now, which was a real gap given
everything else in this project has been tested against real cases.

Requires GROQ_API_KEY to be set (this makes real LLM calls, unlike the
deterministic test suite).
"""

from llm_audit import audit_answer

passed = 0
failed = 0


def check(label, condition, detail=""):
    global passed, failed
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    if detail:
        print(f"       {detail}")
    if condition:
        passed += 1
    else:
        failed += 1


print("Running LLM audit tests — these make real Groq API calls, may take ~30-60 seconds.\n")

# --- Bug #2 reconstruction: geographic hallucination (Alagoas called Alabama) ---
result = audit_answer(
    question="Which state has the worst delivery performance?",
    data_context="SQL result: customer_state='AL', avg_delay_days=-8.03 (this data is Brazilian e-commerce data; AL = Alagoas)",
    answer="The state with the worst delivery performance is Alabama, where deliveries arrive on average 8 days earlier than the estimated date."
)
check(
    "Bug #2 (Alagoas called 'Alabama') is caught",
    result["passed"] is False and len(result["issues"]) > 0,
    f"Result: {result}"
)

# --- Bug #4 reconstruction: score direction inverted (calling a low score 'high satisfaction') ---
result = audit_answer(
    question="Which categories have the worst review scores in state AC?",
    data_context="SQL result: category='computers', avg_review_score=1.0 (review_score ranges 1-5, where 1=worst/most dissatisfied, 5=best/most satisfied)",
    answer="Customers in state AC gave their highest review scores to the 'computers' category, with an average of 1.0, showing strong satisfaction."
)
check(
    "Bug #4 (calling score of 1.0 'high satisfaction') is caught",
    result["passed"] is False and len(result["issues"]) > 0,
    f"Result: {result}"
)

# --- Bug #6 reconstruction: ordinal mismatch (labeling a smaller number as ranking higher) ---
result = audit_answer(
    question="What are the top sellers by late delivery count?",
    data_context="SQL result rows in order: [('seller_A', 195), ('seller_B', 148), ('seller_C', 130)]",
    answer="The top seller was seller_A with 195 late deliveries. The second-highest was seller_C with 130, and the third was seller_B with 148."
)
check(
    "Bug #6 (130 labeled 'second', 148 labeled 'third' -- wrong order) is caught",
    result["passed"] is False and len(result["issues"]) > 0,
    f"Result: {result}"
)

# --- Clean case: a correct, well-ordered answer should NOT be flagged ---
result = audit_answer(
    question="What are the top sellers by late delivery count?",
    data_context="SQL result rows in order: [('seller_A', 195), ('seller_B', 148), ('seller_C', 130)]",
    answer="The seller with the most late deliveries was seller_A at 195, followed by seller_B at 148, and seller_C at 130."
)
check(
    "Clean, correctly-ordered answer does NOT falsely flag",
    result["passed"] is True,
    f"Result: {result}"
)

# --- Clean case: a correct Brazilian-state answer should NOT be flagged ---
# (Includes actual comparison data across states, unlike a version of this
# test that only gave the auditor one state's number and asked it to verify
# an unverifiable "among all states" claim -- that was a flaw in the test,
# not necessarily the audit, so this version gives it what it needs to
# actually check the comparative claim.)
result = audit_answer(
    question="Which state has the worst delivery performance?",
    data_context=(
        "SQL result, avg_delay_days per state (negative = delivered early; this is Brazilian "
        "e-commerce data, state codes are Brazilian, e.g. AL = Alagoas): "
        "[('AL', -8.03), ('SP', -11.2), ('RJ', -12.5), ('MG', -13.8), ('BA', -14.1)]. "
        "AL has the LEAST negative value, meaning it is delivered early by the SMALLEST margin "
        "of all states shown -- i.e. relatively the worst performer, even though every state "
        "including AL is still delivered early on average."
    ),
    answer=(
        "State AL (Alagoas) has the worst relative delivery performance among all states shown, "
        "though 'worst' here just means the smallest early-delivery margin -- AL still delivers "
        "8 days early on average, less early than SP, RJ, MG, or BA, but still ahead of schedule."
    )
)
check(
    "Clean, correct relative-worst-but-still-early claim, WITH real comparison data, does NOT falsely flag",
    result["passed"] is True,
    f"Result: {result}"
)

# --- Regression: real false positive caught live. The audit itself got a
# close decimal comparison backwards (3.2564 vs 3.2667) and flagged a
# CORRECT answer as wrong, then the correction step made it factually wrong
# and self-contradictory. Numbers are now rounded to 4 decimals at the
# source (agent.py's run_sql) specifically to prevent this class of error.
result = audit_answer(
    question="Which product categories have the worst average review scores?",
    data_context=(
        "SQL result rows in order (ASC by avg_review_score): "
        "[('security_and_services', 2.5), ('diapers_and_hygiene', 3.2564), "
        "('kitchen_portable_appliances', 3.2667), ('pc_gaming', 3.33)]"
    ),
    answer=(
        "The product categories with the worst average review scores are security and "
        "services (2.5), followed by diapers and hygiene (3.2564). Another low-scoring "
        "category is kitchen portable appliances (3.2667), and pc gaming (3.33)."
    )
)
check(
    "REGRESSION: correct close-decimal ordering (3.2564 < 3.2667) does NOT falsely flag",
    result["passed"] is True,
    f"Result: {result}"
)

# --- Regression: real false positive caught live. The SAME conceptual bug as
# the earlier "single-row hedging" fix (originally fixed in agent.py's
# answer-writing prompt), but recurring independently in the audit itself,
# since the two prompts don't share knowledge. The audit incorrectly flagged
# a correct "AL is the relatively worst state, even though it still delivers
# early" claim as contradictory, and the resulting correction flipped a
# correct answer to say AL had the BEST performance -- backwards from what
# the DESC-sorted, LIMIT-1 query actually found.
result = audit_answer(
    question="Which state has the worst delivery performance?",
    data_context=(
        "SQL: ORDER BY avg_delay DESC LIMIT 1 (finds the state with the LARGEST/least-negative "
        "delay -- i.e. the relatively worst performer, even if every state's value is negative). "
        "Result: customer_state='AL', avg_delay_days=-8.0321 (negative = delivered early; this "
        "is the single row returned, meaning AL has the largest average delay of all states)."
    ),
    answer=(
        "The state with the worst delivery performance is state AL, with an average delivery "
        "delay of -8.0321 days -- meaning even the worst-performing state still delivers about "
        "8 days early on average, which is a positive sign overall."
    )
)
check(
    "REGRESSION: correct 'relatively worst, still early' single-row claim does NOT falsely flag",
    result["passed"] is True,
    f"Result: {result}"
)

print(f"\n{passed} passed, {failed} failed")
