"""
Streamlit UI for the AI-Enabled Business Analyst Agent.

This is a thin presentation layer over router.py and verifier.py — all the
actual reasoning, tool routing, SQL generation, ML prediction, caching,
memory, and verification logic lives there and is untouched. This file just
gives it a window.

Run with: streamlit run app.py
"""

import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="AI Business Analyst Agent",
    page_icon="📊",
    layout="wide",
)

# --- First-run setup: build the database from source CSVs if it doesn't
# exist yet. This matters specifically for cloud deployment: olist.db is
# 168MB, over GitHub's 100MB per-file limit, so it's never committed to
# the repo. The 9 source CSVs (all individually under the limit) are
# committed instead, and the app builds its own database the first time
# it boots. Locally, you already have olist.db, so this is skipped.
if not Path("olist.db").exists():
    import build_database
    progress_area = st.empty()
    progress_lines = []

    def _report(msg):
        progress_lines.append(msg)
        progress_area.code("\n".join(progress_lines))

    with st.spinner("First-time setup: building the database from source CSVs (~1-2 minutes)..."):
        build_database.build(progress_callback=_report)
    progress_area.empty()

from agent import load_cache, clear_cache, save_cache, normalize_question
from router import answer_business_question
from verifier import verify


def _cache_key_for(question: str, tool_used: str) -> str:
    """Must exactly match the key scheme each tool's own caching uses
    internally (agent.py for sql, router.py's 'predict::' prefix for
    predict), so this can find and overwrite the same entry."""
    key = normalize_question(question)
    return key if tool_used == "sql" else "predict::" + key


def get_verified_answer(question: str, conversation_history: list) -> dict:
    """Wraps answer_business_question + verify with a cache-consistency fix:
    without this, every cache hit would re-run the full audit/correction LLM
    calls again (defeating the entire point of caching), AND a corrected
    answer would never actually persist to the cache — the next person asking
    the same question would see the pre-correction version. Both were real
    gaps, not hypothetical: caching only ever wrapped the raw answer, since
    verification was added as a layer on top afterward without the cache
    being updated to account for it."""
    result = answer_business_question(question, conversation_history=conversation_history)

    if result.get("cached"):
        # Already verified (and possibly corrected) the first time this
        # question was cached — see the save below. Old cache entries from
        # before this fix won't have these keys, hence the safe defaults.
        result.setdefault("verification_issues", [])
        result.setdefault("was_corrected", False)
        return result

    result = verify(result)

    # Persist the FINAL (post-verification/correction) result, overwriting
    # the pre-verification entry that answer_business_question's own internal
    # caching already saved — so the next cache hit shows the corrected
    # answer, not the original.
    cache = load_cache()
    cache[_cache_key_for(question, result["tool_used"])] = result
    save_cache(cache)

    return result

# --- Minimal styling polish ---
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .answer-box {
        background-color: #1a2332;
        border-left: 4px solid #4CAF50;
        padding: 1.2rem 1.5rem;
        border-radius: 6px;
        margin-top: 0.5rem;
    }
    .cache-badge {
        background-color: #2d4a2d; color: #90ee90;
        padding: 0.2rem 0.7rem; border-radius: 12px;
        font-size: 0.85rem; display: inline-block; margin-right: 8px;
    }
    .fresh-badge {
        background-color: #2d3a4a; color: #87ceeb;
        padding: 0.2rem 0.7rem; border-radius: 12px;
        font-size: 0.85rem; display: inline-block; margin-right: 8px;
    }
    .tool-badge-sql {
        background-color: #3a2d4a; color: #d8b4fe;
        padding: 0.2rem 0.7rem; border-radius: 12px;
        font-size: 0.85rem; display: inline-block; margin-right: 8px;
    }
    .tool-badge-predict {
        background-color: #4a3a2d; color: #fbbf24;
        padding: 0.2rem 0.7rem; border-radius: 12px;
        font-size: 0.85rem; display: inline-block; margin-right: 8px;
    }
    .verified-badge {
        background-color: #1a4a2d; color: #86efac;
        padding: 0.2rem 0.7rem; border-radius: 12px;
        font-size: 0.85rem; display: inline-block;
    }
    .flagged-badge {
        background-color: #4a2d2d; color: #fca5a5;
        padding: 0.2rem 0.7rem; border-radius: 12px;
        font-size: 0.85rem; display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# --- Session state ---
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []
if "question_input" not in st.session_state:
    st.session_state.question_input = ""
if "demo_just_clicked" not in st.session_state:
    st.session_state.demo_just_clicked = False

# --- Sidebar ---
with st.sidebar:
    st.header("About this agent")
    st.markdown(
        "Ask a plain-English business question about a Brazilian e-commerce "
        "marketplace (~99,000 orders, 2016-2018). A router decides whether "
        "your question is **historical** (answered via SQL, with "
        "self-correction) or a **hypothetical what-if** (answered via a "
        "trained ML model). Every answer is then run through an independent "
        "**verifier** that checks it against the underlying data before you "
        "see it."
    )

    st.divider()
    st.subheader("Try a demo question")
    demo_questions = [
        "Which product categories have the worst average review scores?",
        "Compare average delivery delay between customer states",
        "What percentage of orders paid in more than 5 installments also received a below-average review score, broken down by customer state, for states with at least 50 such orders?",
        "Which sellers have the most orders with delivery delays?",
        "What's the delay risk for an order from Roraima to a seller in Sao Paulo during Black Friday week, heavy furniture, paid in 10 installments?",
        "What's the risk of delay for a random order from an established seller in Bahia to a customer in Amazonas?",
    ]
    for dq in demo_questions:
        if st.button(dq, use_container_width=True, key=f"demo_{hash(dq)}"):
            st.session_state.question_input = dq
            st.session_state.demo_just_clicked = True

    st.divider()
    cache = load_cache()
    st.caption(f"📦 {len(cache)} question(s) cached — instant, zero-token replay")
    if st.button("Clear cache", use_container_width=True):
        clear_cache()
        st.rerun()

    if st.button("Clear conversation memory", use_container_width=True):
        st.session_state.conversation_history = []
        st.rerun()

# --- Main area ---
st.title("📊 AI-Enabled Business Analyst Agent")
st.caption("Multi-tool agent (SQL + ML) with an independent verifier — Olist Brazil e-commerce data")

question = st.text_input(
    "Ask a business question:",
    placeholder="e.g. Which product categories have the worst average review scores?",
    key="question_input",
)

ask_col, _ = st.columns([1, 5])
ask_clicked = ask_col.button("Ask", type="primary")

demo_triggered = st.session_state.demo_just_clicked
st.session_state.demo_just_clicked = False

if (ask_clicked or demo_triggered) and question:
    with st.spinner("Routing, reasoning, and verifying..."):
        result = get_verified_answer(question, st.session_state.conversation_history)

    # --- Badges: cache status, tool used, verification status ---
    badges = []
    if result.get("cached"):
        badges.append('<span class="cache-badge">⚡ Instant — answered from cache, 0 tokens used</span>')
    else:
        if result["tool_used"] == "sql":
            attempts = result.get("attempts_needed", 1)
            badges.append(f'<span class="fresh-badge">🧠 Fresh reasoning — {attempts} attempt(s)</span>')
        badges.append('<span class="tool-badge-sql">🗄️ SQL tool</span>' if result["tool_used"] == "sql"
                       else '<span class="tool-badge-predict">🔮 ML prediction tool</span>')

    if result["verification_issues"]:
        badges.append(f'<span class="flagged-badge">⚠️ Verifier flagged {len(result["verification_issues"])} issue(s) — answer corrected</span>')
    else:
        badges.append('<span class="verified-badge">✅ Verified — no issues found</span>')

    st.markdown(" ".join(badges), unsafe_allow_html=True)

    # --- Tool-specific detail ---
    if result["tool_used"] == "sql" and not result.get("cached"):
        with st.expander("🔍 Show reasoning trace (SQL attempts, errors, corrections)",
                          expanded=(result.get("attempts_needed", 1) > 1)):
            for step in result["trace"]:
                status_icon = "✅" if step["status"] == "success" else "❌"
                st.markdown(f"**Attempt {step['attempt']} {status_icon}**")
                st.code(step["sql"], language="sql")
                if step["status"] == "error":
                    st.error(f"SQL error: {step['error']}")

    elif result["tool_used"] == "predict":
        with st.expander("🔍 Show model inputs and prediction", expanded=False):
            st.markdown("**Extracted from your question:**")
            st.json(result.get("params", {}))
            if result.get("defaulted_fields"):
                st.caption(f"Defaulted (not mentioned in your question): {', '.join(result['defaulted_fields'])}")
            st.markdown("**Model output:**")
            st.json(result.get("prediction", {}))

    # --- Verification detail ---
    if result["verification_issues"]:
        with st.expander(f"⚠️ Verifier issues ({len(result['verification_issues'])})", expanded=True):
            for issue in result["verification_issues"]:
                st.warning(issue)
            if result.get("original_answer"):
                st.markdown("**Original answer (before correction):**")
                st.markdown(f'<div class="answer-box" style="border-left-color:#fca5a5;">{result["original_answer"]}</div>',
                            unsafe_allow_html=True)

    st.markdown("### Answer")
    st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)

    st.session_state.conversation_history.append({"question": question, "answer": result["answer"]})

# --- Conversation history for this session ---
just_answered = bool((ask_clicked or demo_triggered) and question)
history_to_show = st.session_state.conversation_history[:-1] if just_answered else st.session_state.conversation_history

if history_to_show:
    st.divider()
    st.subheader("Earlier this session")
    for turn in reversed(history_to_show):
        with st.container():
            st.markdown(f"**Q:** {turn['question']}")
            st.markdown(f"*{turn['answer']}*")
            st.markdown("---")
