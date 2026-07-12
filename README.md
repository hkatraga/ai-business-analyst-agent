# AI-Enabled Business Analyst Agent

A text-to-SQL agent that answers plain-English business questions over a real, multi-table
e-commerce database — it plans which tables it needs, writes SQL, executes it, **self-corrects
when the query errors**, and writes the answer in business language, not raw rows.

Built as a portfolio project demonstrating the "AI-enabled business analyst" skillset: applied
AI/automation layered on top of real analytical and data reasoning, rather than a pure ML
engineering exercise.

**[Live demo →](YOUR_STREAMLIT_URL_HERE)**

---

## What it does

Ask a question like:

> "What percentage of orders paid in more than 5 installments also received a below-average
> review score, broken down by customer state, for states with at least 50 such orders?"

The agent:
1. Reads a written schema description (not raw data) to decide which of the 9 tables it needs
2. Writes a SQLite query
3. Executes it against a real database
4. **If the query errors, feeds the exact error message back to itself and rewrites the query**
   (capped at 3 attempts)
5. Once a query succeeds, converts the raw result into a plain-English business answer

Every step is logged and shown in the UI, so the reasoning — not just the final answer — is
visible and demoable.

## Why this dataset

[Olist's Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce):
~99,000 real orders (2016-2018) across 9 relational tables (customers, orders, order items,
products, sellers, reviews, payments, geolocation, category translations). Chosen specifically
because it's genuinely relational — answering real business questions (delivery performance,
review score drivers, seller underperformance) requires joining 3-4 tables correctly, which is
the actual skill this project demonstrates. A single flat table couldn't prove that.

## Architecture

```
schema.py          — hand-written data dictionary (table meanings + relationships),
                      injected into every prompt so the agent reasons from business
                      context, not just column names
build_database.py   — one-time (or first-boot) ETL: loads the 9 CSVs into SQLite with
                      explicit types, foreign keys, and indexes on join columns
agent.py            — the core loop: generate SQL -> execute -> self-correct on error ->
                      generate business-language answer. Also handles persistent caching
                      and session memory (see below).
app.py              — Streamlit UI wrapping agent.py; no reasoning logic of its own
```

**LLM:** Llama 3.3 70B Versatile via [Groq's free tier](https://console.groq.com) — chosen over
running a local model (e.g. via Ollama) for reliability within a tight build window: no local
GPU/driver dependency, and meaningfully faster + better multi-step reasoning than an 8B model
would give locally. Ollama was kept installed as a documented fallback (swappable backend) in
case of rate limits or offline demo needs, though the primary build path uses Groq.

**Database:** SQLite — no server, no cost, and entirely sufficient for a 99k-row analytical
workload. Foreign keys and indexes are explicit, not auto-inferred, because the agent's join
correctness depends on them.

## Two features beyond the base agent loop

**Persistent caching** (`cache.json`): every successfully-answered question is saved to a local
JSON file. Re-asking the same question — which happens constantly while rehearsing a demo —
returns the saved answer instantly with **zero LLM calls**. Includes manual override commands
(`clear cache`, `forget: <question>`, `fresh: <question>`) so a bad cached answer can be
corrected rather than being stuck permanently.

**Session memory**: the last few question/answer pairs in a session are passed as context, so a
follow-up like *"now break that down by state instead"* resolves correctly without repeating the
full original question.

## Real bugs found and fixed during development

Being able to describe these — not just "it worked" — is the actual point of the project.

1. **Missing category translations.** 2 of the product categories in the raw `products.csv` had
   no matching row in `product_category_name_translation.csv` — a genuine gap in Olist's own
   published data. Left unfixed, those products would have silently disappeared from any
   category-based analysis. Fixed by patching the translation table with the missing rows before
   load, rather than relaxing the foreign key constraint.

2. **Geographic hallucination.** Asked to compare delivery performance by state, the model
   correctly identified state code `AL` as the worst performer — but then wrote "Alabama" in its
   answer. `AL` is Alagoas, a Brazilian state; there's no Alabama in this dataset. The LLM
   pattern-matched to its more familiar US context. Fixed by explicitly telling the
   answer-generation prompt that all state codes are Brazilian, never US, with a short reference
   list.

3. **Flat LIMIT cutting off groups.** Asked to break a ranking down by state, the query applied a
   single `LIMIT 20` across a result set sorted by state name — so all 20 rows were consumed by
   the alphabetically-first state (`AC`), silently hiding every other state despite the question
   asking for a per-state breakdown. Fixed by teaching the agent to recognize multi-dimensional
   breakdowns and use `ROW_NUMBER() OVER (PARTITION BY ...)` to get top-N *per group* instead of
   one flat limit.

4. **Inverted score interpretation.** After fixing bug 3, the correctly-generated SQL returned the
   *worst*-performing categories per state (scores of 1.0-2.0) — but the answer-writing step
   described these low scores as "high satisfaction" and "highest scores," since it had no
   explicit knowledge of which direction the 1-5 scale runs. Fixed by adding explicit
   score-direction context to the answer prompt.

## Known limitations (by design, not oversights)

- One SQL query per question — no multi-query planning for questions that genuinely need
  several independent lookups combined
- Review sentiment is scored numerically only (`review_score`, 1-5); the free-text review
  comments are in Portuguese and are deliberately not used for sentiment analysis in this version
- "Below average" thresholds are computed as a single global average, not adjusted per
  category/state — a reasonable simplification for a demo, not a rigorous statistical baseline
- Self-correction is capped at 3 attempts; a sufficiently hard question can still exhaust all 3
- Groq's free tier caps requests per minute — fine for normal use and demos, would need a paid
  tier for production-scale traffic

## Running it locally

```bash
pip install -r requirements.txt
python build_database.py   # one-time: builds olist.db from data/*.csv
python agent.py            # CLI version
# or
streamlit run app.py       # UI version
```

Requires a free [Groq API key](https://console.groq.com) set as the `GROQ_API_KEY` environment
variable. No paid tier, credit card, or billing setup needed anywhere in this project.

## Data source

[Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
via Kaggle, released by Olist under a CC BY-NC-SA 4.0 license.
