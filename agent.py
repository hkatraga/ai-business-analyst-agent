"""
The agent core.

Loop:
  1. Given a plain-English business question + the schema description
     + recent conversation context, ask the LLM to write a SQLite query.
  2. Execute it.
  3. If it errors, feed the exact error message back to the LLM and ask
     it to fix the query (self-correction). Capped at MAX_ATTEMPTS tries.
  4. Once a query succeeds, hand the question + SQL + result rows back
     to the LLM and ask for a plain-English business answer.

Two additions on top of the core loop:
  - PERSISTENT CACHE (cache.json): before doing any of the above, check
    whether this exact question has been answered before. If so, return
    the saved answer instantly with zero LLM calls. This matters most
    when rehearsing the same demo questions repeatedly before an
    interview — first run costs tokens, every rehearsal after is free
    and instant.
  - SESSION MEMORY: the last few question/answer pairs from this run
    are passed as context, so a follow-up like "break that down by
    state instead" can be understood without repeating everything.

Every step is logged into a `trace` list so the reasoning process can be
displayed, not just the final answer — this is what makes it demonstrably
"agentic" rather than a single LLM call.
"""

import os
import re
import json
import sqlite3
from pathlib import Path
from openai import OpenAI
from schema import SCHEMA_DESCRIPTION

MODEL = "llama-3.3-70b-versatile"
DB_PATH = "olist.db"
MAX_ATTEMPTS = 3
CACHE_PATH = Path("cache.json")
MAX_MEMORY_TURNS = 3  # how many recent Q&A pairs to keep as context

client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)


# ---------------------------------------------------------------------
# Persistent cache — the "external memory" layer
# ---------------------------------------------------------------------

def normalize_question(q: str) -> str:
    """Collapse whitespace/case so near-identical phrasing hits the same cache entry."""
    return " ".join(q.lower().strip().split())


def load_cache() -> dict:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_cache(cache: dict):
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def clear_cache():
    """Wipes the entire cache — use if you find a bad/incorrect cached answer
    and want to start clean rather than manually editing cache.json."""
    if CACHE_PATH.exists():
        CACHE_PATH.unlink()
        print("Cache cleared.")
    else:
        print("No cache file exists yet — nothing to clear.")


def clear_cache_entry(question: str):
    """Removes just one question from the cache, e.g. after spotting it gave
    a wrong answer, without wiping everything else you've already verified."""
    cache = load_cache()
    key = normalize_question(question)
    if key in cache:
        del cache[key]
        save_cache(cache)
        print(f"Removed cached entry for: {question}")
    else:
        print("That question wasn't in the cache.")


# ---------------------------------------------------------------------
# LLM calls
# ---------------------------------------------------------------------

def call_llm(messages, max_tokens=800):
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.1,  # low temperature: we want consistent, correct SQL, not creative variation
    )
    return response.choices[0].message.content


def extract_sql(llm_output: str) -> str:
    """Pull SQL out of a ```sql ... ``` fenced block. Falls back to raw output."""
    match = re.search(r"```sql\s*(.*?)```", llm_output, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\s*(.*?)```", llm_output, re.DOTALL)
    if match:
        return match.group(1).strip()
    return llm_output.strip()


def run_sql(query: str):
    """Executes a query against the read-only Olist database.
    Returns (success: bool, result: list[tuple] | error message, columns: list[str])"""
    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        cur = conn.cursor()
        cur.execute(query)
        columns = [desc[0] for desc in cur.description] if cur.description else []
        rows = cur.fetchmany(50)  # cap result size — the agent doesn't need 90k rows to reason
        conn.close()

        # Round floats to 4 decimal places before they reach ANY LLM call — a
        # real bug was found where comparing two long repeating decimals
        # (e.g. 3.2564102564102564 vs 3.2666666666666666) caused BOTH the
        # answer-writing step and the verifier's independent audit to get the
        # comparison backwards. Rounding at the single source that feeds both
        # (rather than patching each consumer separately) fixes it everywhere
        # at once, and 4 decimal places is more than enough precision for any
        # metric in this dataset (scores, percentages, prices, distances).
        rounded_rows = [
            tuple(round(v, 4) if isinstance(v, float) else v for v in row)
            for row in rows
        ]
        return True, rounded_rows, columns
    except sqlite3.Error as e:
        return False, str(e), []


SQL_SYSTEM_PROMPT = f"""You are a SQL analyst agent for a Brazilian e-commerce marketplace database.
You write SQLite queries to answer business questions.

{SCHEMA_DESCRIPTION}

RULES:
- Write ONE SQLite query that answers the question.
- Always join category_translation when reporting category names (never show raw Portuguese names).
- Prefer aggregated, LIMIT-ed results (e.g. LIMIT 20) over raw row dumps.
- Respond with a short one-line reasoning, then the SQL in a ```sql fenced code block.
- If you previously wrote a query that errored, fix the actual problem — don't repeat the same mistake.
- If the question refers back to a previous question in the conversation (e.g. "break that
  down by state", "what about last year"), use the recent conversation context provided to
  understand what "that" refers to.
- CRITICAL — multi-dimensional breakdowns: if the question asks to break results down by TWO
  dimensions at once (e.g. "by category, broken down by state" -> many rows per state), a
  single flat LIMIT will cut off the result set after just the first group in sort order
  (e.g. only showing state "AC" because it's alphabetically first), silently hiding every
  other group. This is a real bug to avoid. Instead:
    * If you need the top N rows PER GROUP (e.g. worst 3 categories in EACH state), use a
      window function: ROW_NUMBER() OVER (PARTITION BY <group_column> ORDER BY <metric>) AS rn,
      wrapped in a subquery, then filter WHERE rn <= N in the outer query.
    * If you just need ONE summary value per group (e.g. one avg score per state), a flat
      LIMIT is fine since there's naturally one row per group already.
  Always sanity-check: would this query's LIMIT cut off entire groups before they appear? If
  yes, restructure using the window-function pattern above.
- CRITICAL — counting orders via order_items: order_items has ONE ROW PER ITEM, not one row
  per order. An order with 3 items produces 3 rows. If a question asks to count or rank
  "orders" (e.g. "sellers with the most late deliveries," "how many orders..."), and your query
  joins through order_items, you MUST use COUNT(DISTINCT order_items.order_id), never
  COUNT(order_items.order_id) or COUNT(*) — otherwise multi-item orders get counted multiple
  times, silently inflating results for sellers/products that tend to appear in multi-item
  orders. This does not apply to genuinely item-level questions (e.g. "how many total items
  were sold") where counting rows is correct.
- CRITICAL — percentage denominators: when computing "what percentage of X have property Y"
  (e.g. "what percentage of orders with >5 installments also got a below-average review"),
  the DENOMINATOR must be the count of ALL items matching the BROADER condition (X) alone —
  e.g. ALL orders with >5 installments, regardless of review score — NOT a count from a CTE
  or subquery that already applies BOTH conditions (X and Y). A common mistake is writing a
  denominator subquery that filters on the same combined condition as the numerator, which
  trivially always yields 100%. Sanity-check before finalizing: build the denominator from a
  SEPARATE CTE/subquery that only applies the broader filter (X), and the numerator from one
  that applies both (X and Y). If your percentages all come out at or near 100%, that is a
  strong signal the denominator is wrong — stop and re-derive it rather than trusting the
  output.
- CRITICAL — "correlation" / "relationship between X and Y" questions: computing two separate
  averages (e.g. avg(X) and avg(Y) grouped by some third category) does NOT test whether X and
  Y actually move together, even though it can sound like it does in a written answer. SQLite
  has no built-in CORR() function, so use one of these two approaches instead:
    (a) GROUP BY the discrete values (or reasonable bins) of X itself (e.g. GROUP BY
        payment_installments, not by payment_type), and show AVG(Y) for each value/bin of X.
        This lets a real trend across X's values become visible (e.g. does avg order value
        rise as installment count rises, 1, 2, 3...10+?).
    (b) Compute an actual Pearson correlation coefficient using the standard formula built
        from SUM()s:
        (n*SUM(x*y) - SUM(x)*SUM(y)) / SQRT((n*SUM(x*x)-SUM(x)*SUM(x)) * (n*SUM(y*y)-SUM(y)*SUM(y)))
        where n = COUNT(*), x and y are the two numeric columns being compared.
  Prefer (a) for business-readability unless the question specifically asks for a correlation
  coefficient/statistic. Also, when "order value" is part of the question, remember an order
  can have multiple rows in order_payments (split payments) — use SUM(payment_value) grouped
  by order_id to get one true total per order, not the raw per-row payment_value.
"""


def format_memory(conversation_history: list) -> str:
    """Formats recent Q&A pairs into a short text block for prompt context."""
    if not conversation_history:
        return ""
    recent = conversation_history[-MAX_MEMORY_TURNS:]
    lines = ["RECENT CONVERSATION (for resolving follow-up references):"]
    for turn in recent:
        lines.append(f"Q: {turn['question']}")
        lines.append(f"A: {turn['answer']}")
    return "\n".join(lines)


def generate_sql(question: str, history: list, conversation_history: list) -> str:
    """history = (attempted_sql, error_message) pairs from prior FAILED attempts on THIS question.
    conversation_history = prior (question, answer) pairs from EARLIER questions in this session."""
    messages = [{"role": "system", "content": SQL_SYSTEM_PROMPT}]

    memory_block = format_memory(conversation_history)
    user_content = (f"{memory_block}\n\n" if memory_block else "") + f"Business question: {question}"

    if history:
        user_content += "\n\nPrevious attempts that failed:\n"
        for i, (sql, error) in enumerate(history, 1):
            user_content += f"\nAttempt {i} SQL:\n{sql}\nAttempt {i} error:\n{error}\n"
        user_content += "\nFix the query so it runs successfully."

    messages.append({"role": "user", "content": user_content})
    return call_llm(messages)


ANSWER_SYSTEM_PROMPT = """You are a business analyst presenting findings to a non-technical stakeholder.
Given a business question, the SQL query used, and the raw result rows, write a clear,
concise answer (3-6 sentences). Cite specific numbers from the results. Do not mention SQL,
databases, or tables in your answer — speak in business terms only.

IMPORTANT: This data is from a BRAZILIAN marketplace. Any two-letter state codes
(e.g. AL, SP, RJ, MG, BA, PR, RS, PE, CE, PA, SC, GO, MA, PB, ES, PI, RN, MT, MS,
DF, SE, AM, RO, TO, AC, AP, RR) are Brazilian states, NEVER US states. For example
AL = Alagoas (Brazil), not Alabama. Do not translate or reinterpret them as US
locations under any circumstances. If you're unsure of a full state name, just
refer to it by its code (e.g. "state AL") rather than guessing a country.

IMPORTANT — review_score direction: review_score ranges 1-5, where 1 means the
customer was very DISSATISFIED (worst possible experience) and 5 means very
SATISFIED (best possible experience). A score of 1.0 or 2.0 is BAD, not good —
never describe a low score as "high satisfaction" or "the highest score." Before
writing your answer, check the SQL's ORDER BY / ROW_NUMBER direction: if it sorts
ascending (lowest score first) to find the WORST performers, describe the results
as the worst-performing items, not the best, even though they appear "first" or
"top" in the ranked list. "Top of a worst-first ranking" means "most problematic,"
not "best."

IMPORTANT — preserve actual row order and values when describing a MULTI-ROW ranking:
if the result has SEVERAL rows representing a ranking (e.g. top 5), and you use ordinal
words ("first," "second," "third"), each ordinal MUST match the row's actual position AND
its value must be consistent with the sort direction. Before writing each ordinal claim,
check the value against the ones next to it in the result. Do not skip a row, reorder rows,
or assign an ordinal that contradicts the numbers you're citing. If you're not fully certain
of a row's exact rank, describe it without an ordinal (e.g. "another seller, X, also had a
high number of late deliveries") rather than guessing incorrectly.

This rule does NOT apply when the result is a SINGLE row (e.g. a query with LIMIT 1 finding
"the worst" or "the best" of something) — in that case there is nothing to compare it against,
so state the finding directly and confidently. Do not hedge, second-guess, or say the result
"doesn't really represent" the answer just because the value seems counterintuitive (e.g. the
"worst" state for delivery delay might still have a NEGATIVE delay, meaning even the worst
performer is delivering early on average — that's a real, valid, useful finding, not a reason
to doubt the query). Simply explain what the number means in plain terms and move on.
"""


def generate_answer(question: str, sql: str, columns: list, rows: list) -> str:
    result_str = f"Columns: {columns}\nRows: {rows}"
    messages = [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}\n\nSQL used:\n{sql}\n\nResult:\n{result_str}"},
    ]
    return call_llm(messages, max_tokens=400)


def answer_question(question: str, conversation_history: list = None, use_cache: bool = True) -> dict:
    """Runs the full agent loop. Returns a dict with the trace and final answer.
    conversation_history: list of {"question": ..., "answer": ...} from earlier in this session.
    use_cache: if True, checks/writes the persistent cache (skips LLM entirely on a hit)."""
    conversation_history = conversation_history or []
    cache = load_cache() if use_cache else {}
    cache_key = normalize_question(question)

    if use_cache and cache_key in cache:
        cached_result = cache[cache_key]
        cached_result["cached"] = True
        return cached_result

    trace = []
    history = []

    for attempt in range(1, MAX_ATTEMPTS + 1):
        llm_output = generate_sql(question, history, conversation_history)
        sql = extract_sql(llm_output)

        trace.append({
            "attempt": attempt,
            "llm_reasoning": llm_output,
            "sql": sql,
        })

        success, result, columns = run_sql(sql)

        if success:
            trace[-1]["status"] = "success"
            # Stored for both display and verification. 30 rows (not just 5) so
            # the verifier's uniformity check (bug #8 pattern) has real coverage
            # of multi-row results, not just whatever happens to be first.
            trace[-1]["result_preview"] = result[:30]
            trace[-1]["columns"] = columns
            answer = generate_answer(question, sql, columns, result)
            final_result = {
                "question": question,
                "trace": trace,
                "final_sql": sql,
                "answer": answer,
                "attempts_needed": attempt,
                "cached": False,
            }
            if use_cache:
                cache[cache_key] = final_result
                save_cache(cache)
            return final_result
        else:
            trace[-1]["status"] = "error"
            trace[-1]["error"] = result
            history.append((sql, result))

    # Exhausted all attempts without success — NOT cached, so a future
    # retry (e.g. after a prompt/schema fix) gets a fresh attempt.
    return {
        "question": question,
        "trace": trace,
        "final_sql": None,
        "answer": f"I wasn't able to write a working query after {MAX_ATTEMPTS} attempts. "
                  f"Last error: {history[-1][1]}",
        "attempts_needed": MAX_ATTEMPTS,
        "cached": False,
    }


if __name__ == "__main__":
    # Interactive multi-question session so memory/cache actually matter.
    print("Business Analyst Agent — ask questions, type 'quit' to exit.")
    print("Commands: 'clear cache' wipes all cached answers.")
    print("          'forget: <question>' removes just one cached answer (e.g. if it was wrong).")
    print("          'fresh: <question>' re-answers a question from scratch, ignoring any cached hit,")
    print("                              and overwrites the cache with the new (corrected) result.\n")
    conversation_history = []

    while True:
        q = input("Ask a business question (or 'quit'): ").strip()
        if q.lower() in ("quit", "exit"):
            break
        if not q:
            continue

        if q.lower() == "clear cache":
            clear_cache()
            continue

        if q.lower().startswith("forget:"):
            clear_cache_entry(q[len("forget:"):].strip())
            continue

        force_fresh = q.lower().startswith("fresh:")
        if force_fresh:
            q = q[len("fresh:"):].strip()

        result = answer_question(q, conversation_history=conversation_history, use_cache=not force_fresh)

        # Even when forcing a fresh answer, save the corrected result into the
        # cache so the bad old answer (if there was one) gets overwritten.
        if force_fresh and not result.get("cached"):
            cache = load_cache()
            cache[normalize_question(q)] = {k: v for k, v in result.items() if k != "cached"}
            save_cache(cache)

        if result.get("cached"):
            print("\n[CACHE HIT — no LLM calls made]")
        else:
            print("\n" + "=" * 60)
            print("REASONING TRACE")
            print("=" * 60)
            for step in result["trace"]:
                print(f"\n--- Attempt {step['attempt']} ({step['status']}) ---")
                print(step["sql"])
                if step["status"] == "error":
                    print(f"ERROR: {step['error']}")

        print("\n" + "=" * 60)
        print("FINAL ANSWER")
        print("=" * 60)
        print(result["answer"])
        print()

        conversation_history.append({"question": q, "answer": result["answer"]})
