"""
Top-level verifier — runs both the deterministic checks (verifier_checks.py)
and the LLM semantic audit (llm_audit.py) against a result from
router.answer_business_question, and if genuine issues are found, makes ONE
attempt to regenerate a corrected answer with those specific issues fed back.

This deliberately mirrors the SQL agent's own self-correction loop from last
night — same idea (show the exact problem, ask for a fix, don't loop forever),
now applied to answer ACCURACY rather than SQL execution errors. Capped at one
correction attempt: this is a verification layer, not an open-ended argument
with itself.
"""

from agent import call_llm
from verifier_checks import run_deterministic_checks
from llm_audit import audit_answer

MAX_CORRECTION_ATTEMPTS = 1


def build_data_context(result: dict) -> str:
    """Builds a plain-text description of the underlying data an answer was
    supposedly based on, for both the SQL and predict tool paths."""
    if result.get("tool_used") == "sql":
        sql = result.get("final_sql", "")
        trace = result.get("trace", [])
        preview = trace[-1].get("result_preview", []) if trace else []
        return f"SQL query used:\n{sql}\n\nResult rows (preview):\n{preview}"
    else:
        return (
            f"Model inputs used: {result.get('params', {})}\n"
            f"Fields that were defaulted: {result.get('defaulted_fields', [])}\n"
            f"Model prediction: {result.get('prediction', {})}"
        )


CORRECTION_PROMPT = """You previously wrote a business answer that a fact-checker found
specific problems with. Rewrite the answer, fixing ONLY the issues listed, while keeping
everything else about the answer's content and tone the same. Do not introduce new claims
not supported by the underlying data.

CRITICAL: output ONLY the corrected plain-English business answer, nothing else. Do NOT
include SQL, code blocks, column names, technical terms like ROW_NUMBER/PARTITION BY/CTE, or
any meta-commentary about the query or how it should be rewritten. The reader is a business
stakeholder, not an engineer — the same rule the original answer followed applies here too.
If an issue can't be resolved without re-running the underlying query (e.g. it flags a
structural SQL concern rather than a wording error), simply state the finding using the data
you do have and note that a fuller breakdown would need to be re-run, without ever naming a
SQL construct.
"""


def generate_corrected_answer(question: str, data_context: str, original_answer: str, issues: list) -> str:
    messages = [
        {"role": "system", "content": CORRECTION_PROMPT},
        {"role": "user", "content": (
            f"Question: {question}\n\nUnderlying data:\n{data_context}\n\n"
            f"Original answer:\n{original_answer}\n\n"
            f"Issues found:\n" + "\n".join(f"- {issue}" for issue in issues) +
            f"\n\nWrite the corrected answer."
        )},
    ]
    return call_llm(messages, max_tokens=400)


def verify(result: dict) -> dict:
    """Takes a result dict from router.answer_business_question. Returns it
    augmented with verification metadata: verification_issues (list, empty if
    clean), was_corrected (bool), and if corrected, the answer field is
    updated in place to the corrected version (original kept in
    original_answer for transparency)."""

    deterministic_issues = run_deterministic_checks(result)

    data_context = build_data_context(result)
    audit_result = audit_answer(result["question"], data_context, result["answer"])
    semantic_issues = audit_result.get("issues", []) if not audit_result.get("passed", True) else []

    all_issues = deterministic_issues + semantic_issues

    result["verification_issues"] = all_issues
    result["was_corrected"] = False

    if all_issues:
        result["original_answer"] = result["answer"]
        corrected = generate_corrected_answer(result["question"], data_context, result["answer"], all_issues)
        result["answer"] = corrected
        result["was_corrected"] = True

    return result
