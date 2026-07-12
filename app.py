"""
Streamlit UI for the AI-Enabled Business Analyst Agent.

This is a thin presentation layer over agent.py — all the actual
reasoning, SQL generation, self-correction, caching, and memory logic
lives there and is untouched. This file just gives it a window.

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

from agent import answer_question, load_cache, clear_cache, normalize_question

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
        background-color: #2d4a2d;
        color: #90ee90;
        padding: 0.2rem 0.7rem;
        border-radius: 12px;
        font-size: 0.85rem;
        display: inline-block;
    }
    .fresh-badge {
        background-color: #2d3a4a;
        color: #87ceeb;
        padding: 0.2rem 0.7rem;
        border-radius: 12px;
        font-size: 0.85rem;
        display: inline-block;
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
        "marketplace (~99,000 orders, 2016-2018). The agent decides which "
        "tables it needs, writes SQL, executes it, **self-corrects if the "
        "query errors**, and answers in business language."
    )

    st.divider()
    st.subheader("Try a demo question")
    demo_questions = [
        "Which product categories have the worst average review scores?",
        "Compare average delivery delay between customer states",
        "What percentage of orders paid in more than 5 installments also received a below-average review score, broken down by customer state, for states with at least 50 such orders?",
        "Which sellers have the most orders with delivery delays?",
        "Does payment installment count correlate with order value?",
    ]
    for dq in demo_questions:
        if st.button(dq, use_container_width=True, key=f"demo_{hash(dq)}"):
            # Setting session_state here, BEFORE the text_input widget below is
            # instantiated in this same script run, is what actually populates
            # the box — passing value= directly to text_input doesn't work
            # once a widget already has a key tracked in session_state.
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
st.caption("Multi-table reasoning over a real 99k-order e-commerce database — Olist (Brazil)")

question = st.text_input(
    "Ask a business question:",
    placeholder="e.g. Which product categories have the worst average review scores?",
    key="question_input",
)

ask_col, _ = st.columns([1, 5])
ask_clicked = ask_col.button("Ask", type="primary")

# A demo click fills the box; the person can then still hit "Ask" themselves,
# or we auto-run it immediately for a faster live-demo flow. Auto-run is used
# here since that's the intended demo behavior — click once, see the answer.
demo_triggered = st.session_state.demo_just_clicked
st.session_state.demo_just_clicked = False  # consume the flag so it doesn't re-fire on later reruns

if (ask_clicked or demo_triggered) and question:
    with st.spinner("Reasoning through the schema and writing SQL..."):
        result = answer_question(question, conversation_history=st.session_state.conversation_history)

    if result.get("cached"):
        st.markdown('<span class="cache-badge">⚡ Instant — answered from cache, 0 tokens used</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<span class="fresh-badge">🧠 Fresh reasoning — {result["attempts_needed"]} attempt(s)</span>', unsafe_allow_html=True)

        with st.expander("🔍 Show reasoning trace (SQL attempts, errors, corrections)", expanded=(result["attempts_needed"] > 1)):
            for step in result["trace"]:
                status_icon = "✅" if step["status"] == "success" else "❌"
                st.markdown(f"**Attempt {step['attempt']} {status_icon}**")
                st.code(step["sql"], language="sql")
                if step["status"] == "error":
                    st.error(f"SQL error: {step['error']}")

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
