"""
Multi-tool orchestrator — sits on top of the existing SQL agent (agent.py)
and the new ML prediction tool (predict.py).

Routing logic:
  - HISTORICAL / DESCRIPTIVE questions ("which sellers had the most late
    deliveries", "what's the average delay by state") are answered by the
    existing SQL agent — the data to answer them already exists and SQL
    is the correct, exact tool.
  - HYPOTHETICAL / WHAT-IF questions ("what's the delay risk for an order
    from X to Y with Z installments") CANNOT be answered by SQL, because
    no such order exists in the historical data. These are routed to the
    trained ML model instead.

This distinction matters and is deliberately made explicit rather than left
for the LLM to guess implicitly: asking a SQL agent to "predict" something
that isn't in the data leads it to either error or, worse, quietly make
something up. A real router step, not a single LLM call that pretends to
do everything, is what makes this genuinely a multi-tool agent.
"""

import json
from agent import call_llm, answer_question, load_cache, save_cache, normalize_question
from predict import predict_delay_risk

ROUTER_SYSTEM_PROMPT = """You classify a business question into exactly one of two categories:

"sql" — the question asks about something in HISTORICAL data: past orders, actual
  outcomes, aggregates, trends, comparisons, rankings. Answerable by querying a
  database of real past orders. Examples: "which sellers had the most late
  deliveries", "what's the average review score by category", "how many orders
  were placed in 2017".

"predict" — the question asks about a HYPOTHETICAL or FUTURE order that doesn't
  exist in historical data: "what is the risk of delay for an order like X",
  "if a customer orders Y, how likely is it to be late", "should I worry about
  an order from state A to state B with Z installments". These require a
  predictive model, not a database lookup, because no matching historical row
  exists to look up.

Respond with ONLY the single word "sql" or "predict", nothing else.
"""


def classify_question(question: str) -> str:
    messages = [
        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    # max_tokens is deliberately generous here (not just enough for one word) —
    # an earlier, tighter version could truncate a non-compliant response
    # (e.g. "I think this question is about...") before it ever reached the
    # actual classification word, silently defaulting to the wrong route.
    result = call_llm(messages, max_tokens=30).strip().lower()
    return "predict" if "predict" in result else "sql"


EXTRACTION_SYSTEM_PROMPT = """Extract structured order parameters from a business question
about delivery-delay risk. Respond with ONLY a JSON object, no other text, using these keys
(use the given defaults for anything not mentioned or implied in the question):

{
  "customer_state": "<2-letter Brazilian state code, default 'SP'>",
  "seller_state": "<2-letter Brazilian state code, default 'SP'>",
  "product_category_name": "<MUST be one of the exact valid category names listed below,
     choose the closest match to what's mentioned, default 'cool_stuff' if unclear>",
  "total_price": <number — if a qualitative term is used instead of a figure, estimate a
     reasonable real value: "cheap"~30-60, "expensive"/"pricey"~500-1000, default 100>,
  "total_freight": <number, scale proportionally with total_price and weight if not stated,
     default 20>,
  "total_weight_g": <number in grams — translate qualitative terms: "light"~200-500,
     "heavy"~10000-30000, "very heavy"/bulky furniture/appliances~25000-50000, default 1000>,
  "num_items": <integer, default 1>,
  "max_installments": <integer, default 1>,
  "payment_type": "<credit_card|boleto|debit_card|voucher, default 'credit_card'>",
  "purchase_month": <1-12, infer from context (e.g. "during the holidays" -> 12,
     "Black Friday" -> 11), default 6>,
  "is_black_friday_week": <1 if the question mentions Black Friday or late November
     shopping surge, else 0>,
  "is_carnival_season": <1 if the question mentions Carnival or Brazilian Carnival
     season (mid-Feb), else 0>,
  "seller_historical_late_rate": <only include this if the question explicitly
     states a seller's known past late rate (e.g. "a seller who is late 20% of the
     time") — otherwise OMIT this key entirely and let the default apply>,
  "seller_prior_order_count": <if the question describes the seller as "new",
     "unproven", "just starting out", or similar, set this to 0. If described as
     "established", "experienced", or "high-volume", set to 200. Otherwise OMIT
     this key and let the default apply>
}

Brazilian state codes: AC,AL,AP,AM,BA,CE,DF,ES,GO,MA,MT,MS,MG,PA,PB,PR,PE,PI,RJ,RN,RS,RO,RR,SC,SP,SE,TO.

Valid product_category_name values (choose the closest match — do not invent a category
not in this list):
agro_industry_and_commerce, air_conditioning, art, arts_and_craftmanship, audio, auto, baby,
bed_bath_table, books_general_interest, books_imported, books_technical, cds_dvds_musicals,
christmas_supplies, cine_photo, computers, computers_accessories, consoles_games,
construction_tools_construction, construction_tools_lights, construction_tools_safety,
cool_stuff, costruction_tools_garden, costruction_tools_tools, diapers_and_hygiene, drinks,
dvds_blu_ray, electronics, fashio_female_clothing, fashion_bags_accessories,
fashion_childrens_clothes, fashion_male_clothing, fashion_shoes, fashion_sport,
fashion_underwear_beach, fixed_telephony, flowers, food, food_drink, furniture_bedroom,
furniture_decor, furniture_living_room, furniture_mattress_and_upholstery, garden_tools,
health_beauty, home_appliances, home_appliances_2, home_comfort_2, home_confort,
home_construction, housewares, industry_commerce_and_business,
kitchen_dining_laundry_garden_furniture, kitchen_portable_appliances, la_cuisine,
luggage_accessories, market_place, music, musical_instruments, office_furniture,
party_supplies, pc_gaming, perfumery, pet_shop, security_and_services,
signaling_and_security, small_appliances, small_appliances_home_oven_and_coffee,
sports_leisure, stationery, tablets_printing_image, telephony, toys, watches_gifts
"""


def extract_prediction_params(question: str) -> dict:
    messages = [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    raw = call_llm(messages, max_tokens=400)
    # Extract just the {...} object even if the model adds stray prose or code
    # fences around it despite instructions not to — a naive strip of code
    # fences alone would fail if the model instead wrote a sentence before/after
    # the JSON, so we find the outermost braces directly.
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Could not find a JSON object in extraction output: {raw!r}")
    return json.loads(raw[start:end + 1])


PREDICTION_ANSWER_PROMPT = """You are a business analyst explaining a delivery-delay risk
prediction to a non-technical stakeholder. Given the question, the model's inputs, which
inputs were DEFAULTED (not actually mentioned in the question) vs explicitly given, and its
output (probability and risk label), write a clear 3-5 sentence answer. State the probability
plainly, explain the risk label, and mention 1-2 factors likely driving that risk level (e.g.
long distance, heavy weight, many installments, month/seasonality) based on the inputs shown.
Be honest that this is a MODEL ESTIMATE based on historical patterns (ROC-AUC ~0.77), not a
certainty — real-world factors like weather or carrier issues aren't captured. If any
SIGNIFICANT inputs (price, weight, or installments) were defaulted rather than stated in the
question, briefly mention that assumption was made, since it affects how much to trust the
specific percentage. Do not mention SQL or databases; this answer comes from a predictive
model, not a data lookup.
"""


def generate_prediction_answer(question: str, params: dict, defaulted_fields: list, prediction: dict) -> str:
    messages = [
        {"role": "system", "content": PREDICTION_ANSWER_PROMPT},
        {"role": "user", "content": (
            f"Question: {question}\n\nInputs used: {params}\n\n"
            f"Fields that were DEFAULTED (not mentioned in the question): {defaulted_fields}\n\n"
            f"Model output: {prediction}"
        )},
    ]
    return call_llm(messages, max_tokens=350)


def answer_business_question(question: str, conversation_history: list = None, use_cache: bool = True) -> dict:
    """Top-level entry point: classifies the question, routes to the right tool,
    and returns a result dict tagged with which tool handled it."""
    conversation_history = conversation_history or []
    route = classify_question(question)

    if route == "sql":
        result = answer_question(question, conversation_history=conversation_history, use_cache=use_cache)
        result["tool_used"] = "sql"
        return result

    # route == "predict"
    # Caching for the predict path, namespaced separately from SQL cache
    # entries (prefixed "predict::") so identical wording routed to different
    # tools can never collide. Previously this path had NO caching at all —
    # a real inconsistency gap, since the SQL path already benefited from
    # this and repeated hypothetical questions (very likely while rehearsing
    # a demo) were re-spending tokens every single time for no reason.
    cache = load_cache() if use_cache else {}
    cache_key = "predict::" + normalize_question(question)
    if use_cache and cache_key in cache:
        cached_result = cache[cache_key]
        cached_result["cached"] = True
        return cached_result

    params = extract_prediction_params(question)
    # These are the fields the LLM was told it's allowed to omit and let
    # predict_delay_risk's own defaults apply — anything in this set that
    # isn't a key in `params` was silently defaulted, and the person asking
    # deserves to know that, since it affects how much to trust the specific
    # percentage returned.
    optional_fields = {
        "num_items", "max_installments", "payment_type", "purchase_month",
        "seller_historical_late_rate", "seller_prior_order_count",
        "is_black_friday_week", "is_carnival_season", "total_price",
        "total_freight", "total_weight_g",
    }
    defaulted_fields = sorted(optional_fields - params.keys())

    prediction = predict_delay_risk(**params)
    answer = generate_prediction_answer(question, params, defaulted_fields, prediction)
    result = {
        "question": question,
        "tool_used": "predict",
        "params": params,
        "defaulted_fields": defaulted_fields,
        "prediction": prediction,
        "answer": answer,
        "cached": False,
    }

    if use_cache:
        cache[cache_key] = result
        save_cache(cache)

    return result


if __name__ == "__main__":
    print("Multi-tool Business Analyst Agent — ask questions, type 'quit' to exit.\n")
    conversation_history = []

    while True:
        q = input("Ask a business question (or 'quit'): ").strip()
        if q.lower() in ("quit", "exit"):
            break
        if not q:
            continue

        result = answer_business_question(q, conversation_history=conversation_history)

        print(f"\n[Routed to: {result['tool_used'].upper()} tool]")
        if result["tool_used"] == "predict":
            print(f"Extracted inputs: {result['params']}")
            print(f"Model output: {result['prediction']}")

        print("\n" + "=" * 60)
        print("ANSWER")
        print("=" * 60)
        print(result["answer"])
        print()

        conversation_history.append({"question": q, "answer": result["answer"]})
