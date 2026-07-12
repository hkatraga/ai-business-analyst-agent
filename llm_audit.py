"""
LLM-based semantic audit — for the categories of bug that genuinely need
judgment, not pattern-matching: does an ordinal claim ("second highest") in
the written answer actually match that row's real value, and does the answer
respect known domain facts (review_score direction, Brazilian vs US state
codes) that a language model can plausibly get backwards from its own
training-data assumptions.

This is deliberately a SEPARATE, independent LLM call from the one that wrote
the original answer — a model auditing its own freshly-written text in the
same call is much less likely to catch its own mistake than a fresh pass
whose only job is scrutiny. This mirrors why a second pair of human eyes
catches things the original writer doesn't.
"""

import json
from agent import call_llm

AUDIT_SYSTEM_PROMPT = """You are a strict fact-checker reviewing a business analyst's
written answer against the raw data it was supposedly based on. You are NOT the one who
wrote the answer — your only job is to find factual inconsistencies, not to improve style
or phrasing.

Check specifically for these known failure patterns:

1. ORDINAL/RANKING MISMATCHES: if the answer uses words like "first", "second", "third",
   "highest", "lowest", "most", "least" to describe specific rows, verify each claim against
   the ACTUAL values in the raw data provided. A claim is WRONG if, e.g., it calls a smaller
   number "second highest" when a different row has a larger number that should rank higher.

2. REVIEW SCORE DIRECTION: review_score ranges 1-5, where 1 = worst/most dissatisfied and
   5 = best/most satisfied. Flag any claim that describes a LOW score (1-2) as "high
   satisfaction," "highest score," or similarly positive language, or a HIGH score (4-5) as
   dissatisfaction.

3. GEOGRAPHIC FACTS: this data is entirely Brazilian. Two-letter codes like AL, SP, RJ, BA,
   PE, CE, MG, PR, RS, PA, SC, GO, MA, PB, ES, PI, RN, MT, MS, DF, SE, AM, RO, TO, AC, AP, RR
   are Brazilian STATES, never US states (e.g. AL = Alagoas, never Alabama). Flag any claim
   that treats a Brazilian state code as a US location.

Respond with ONLY a JSON object, no other text:
{"passed": true} if no issues found, or
{"passed": false, "issues": ["specific issue description", ...]} if any are found.

Be precise and specific in issue descriptions (name the exact claim and why it's wrong).
Do NOT flag stylistic choices, omissions, or things that are merely imprecise but not
factually wrong. Only flag genuine factual contradictions against the data provided.
"""


def audit_answer(question: str, data_context: str, answer: str) -> dict:
    """data_context should be a text representation of whatever the answer was
    supposedly based on (SQL result rows, or ML prediction inputs/output)."""
    messages = [
        {"role": "system", "content": AUDIT_SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Question asked: {question}\n\n"
            f"Underlying data the answer should be based on:\n{data_context}\n\n"
            f"Written answer to audit:\n{answer}"
        )},
    ]
    raw = call_llm(messages, max_tokens=500)

    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        # If the auditor itself fails to respond in the expected format, fail
        # open with a visible note rather than silently treating it as "passed"
        return {"passed": False, "issues": [f"Audit step returned unparseable output: {raw!r}"]}

    try:
        result = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return {"passed": False, "issues": [f"Audit step returned invalid JSON: {raw!r}"]}

    result.setdefault("issues", [])
    return result
