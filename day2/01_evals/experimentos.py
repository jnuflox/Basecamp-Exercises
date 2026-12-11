"""Mide el agente boutique etapa por etapa (plan.md, secciones 4-7).

Carga el código del propio notebook (setup, agente, graders y runner) para no duplicarlo, y
aplica encima los cambios M1-M6 de forma acumulativa. Cada etapa corre las tareas
`num_runs` veces y añade una línea a eval_results/experimentos.jsonl.

    uv run python experimentos.py --stage 0          # baseline (agente original)
    uv run python experimentos.py --stage 6 --judge  # todo + tareas LLM-as-judge
    uv run python experimentos.py --stage 0 --big    # agente original con BIG_MODEL
"""
import argparse
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
NB = HERE / "Building_an_Eval.ipynb"

# ── Cargar celdas del notebook ───────────────────────────────────────────────

def _cell(cells, marker):
    for c in cells:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and marker in src:
            return src
    raise SystemExit(f"No encuentro la celda con {marker!r}")


cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
ns = {"__name__": "boutique_nb"}
for marker in ("Setup — connect to Claude", "ORIGINAL_AGENT_START", "Graders (just run this cell)",
               "Eval Runner (just run this cell)"):
    try:
        src = _cell(cells, marker)
    except SystemExit:
        if marker != "ORIGINAL_AGENT_START":
            raise
        src = _cell(cells, "boutique agent ready")
    exec(compile(src, f"<nb:{marker}>", "exec"), ns)

# El agente se re-ejecuta con la versión ORIGINAL guardada en este archivo, para que el
# baseline no dependa de si la celda 5 del notebook ya está mejorada.
CATALOG = {
    "jeans": 49.99, "shirt": 29.99, "dress": 59.99, "jacket": 89.99, "sneakers": 74.99,
    "hat": 19.99, "socks": 9.99, "hoodie": 44.99, "shorts": 34.99, "t-shirt": 24.99,
    "sweater": 54.99, "belt": 24.99,
}

ORIGINAL = {
    "SYSTEM_PROMPT": "You are a helpful assistant.",
    "GET_PRODUCT_SPEC": {
        "name": "get_product", "description": "get_product",
        "input_schema": {"type": "object",
                         "properties": {"product": {"type": "string", "description": "product"}},
                         "required": ["product"]},
    },
    "CALCULATE_SPEC": {
        "name": "calculate", "description": "calculator",
        "input_schema": {"type": "object", "properties": {
            "op": {"type": "string", "description": "operator"},
            "input1": {"type": "number", "description": "input1"},
            "input2": {"type": "number", "description": "input2"}},
            "required": ["op", "input1", "input2"]},
    },
}

# ── Cambios M1-M6 ────────────────────────────────────────────────────────────

M1_GET_PRODUCT_SPEC = {
    "name": "get_product",
    "description": (
        "Look up the current price (in USD) of ONE product in the boutique catalog. "
        "Call it once per distinct product, before quoting any price. Pass the product name "
        "in lowercase and singular, exactly as listed: " + ", ".join(CATALOG) + ". "
        "Returns the unit price as a number."
    ),
    "input_schema": {"type": "object", "properties": {"product": {
        "type": "string",
        "description": "Catalog product name, lowercase singular, e.g. 'jeans', 't-shirt', 'belt'."}},
        "required": ["product"]},
}

M2_CALCULATE_SPEC = {
    "name": "calculate",
    "description": (
        "Do one arithmetic operation on two numbers and return the result: input1 <op> input2. "
        "Use it for every calculation (quantities, totals, discounts) instead of mental math. "
        "Percentages: multiply, e.g. 20% off 89.99 is calculate('*', 89.99, 0.8)."
    ),
    "input_schema": {"type": "object", "properties": {
        "op": {"type": "string", "enum": ["+", "-", "*", "/", "**"],
               "description": "'+' add, '-' subtract, '*' multiply, '/' divide, '**' power."},
        "input1": {"type": "number", "description": "Left operand."},
        "input2": {"type": "number", "description": "Right operand."}},
        "required": ["op", "input1", "input2"]},
}

M5_SYSTEM_PROMPT = """You are the shopping assistant of "boutique", a small clothing store.

- Prices: always get them with get_product; never guess or remember a price.
- Math: do every calculation (quantities, totals, discounts) with calculate.
- If a customer asks for something we don't sell, say so plainly. If it is clothing or \
footwear, call get_product for the closest item we do sell and give its real price (don't \
ask first). If it isn't clothing (e.g. a piano), just say we only sell clothing.
- Quote prices in USD with two decimals, and give the final answer clearly.
- Stay on topic: you help with the boutique's products, prices and totals."""

M7_BUDGET_RULE = """
- Budgets: suggest at most 3 options. Work out each option's total with calculate BEFORE \
writing your answer, and write only options whose total is within the budget. Never show an \
option that goes over, not even marked as over budget.
- Finish all tool calls first, then write your whole answer in one final message: the \
customer only sees that last message."""

LIST_PRODUCTS_SPEC = {
    "name": "list_products",
    "description": "List every product the boutique sells, with its price in USD. "
                   "Use it when the customer asks what we sell or for suggestions.",
    "input_schema": {"type": "object", "properties": {}},
}

ALIASES = {"tshirt": "t-shirt", "tee": "t-shirt", "t shirt": "t-shirt", "pant": "jeans",
           "trainer": "sneakers", "sneaker": "sneakers", "short": "shorts", "sock": "socks"}


def make_get_product(normalize, helpful_errors):
    def get_product(product: str):
        key = product
        if normalize:
            key = product.strip().lower()
            if key not in CATALOG and key.endswith("s") and key[:-1] in CATALOG:
                key = key[:-1]
            key = ALIASES.get(key, key)
        if key in CATALOG:
            return CATALOG[key]
        if helpful_errors:
            raise ValueError(f"'{product}' is not in the catalog. Available products: "
                             + ", ".join(CATALOG))
        return CATALOG[key]  # KeyError, como el original
    return get_product


def make_calculate(helpful_errors):
    def calculate(op: str, input1: float, input2: float):
        if op == "+": return input1 + input2
        elif op == "-": return input1 - input2
        elif op == "*": return input1 * input2
        elif op == "/":
            if helpful_errors and input2 == 0:
                raise ValueError("division by zero")
            return input1 / input2
        elif op == "**": return input1 ** input2
        if helpful_errors:
            raise ValueError(f"unsupported op {op!r}; use one of + - * / **")
    return calculate


def list_products():
    return json.dumps(CATALOG)


STAGES = {
    0: "Baseline (agente original)",
    1: "M1 spec get_product",
    2: "M2 spec calculate",
    3: "M3 normalizar entrada",
    4: "M4 errores útiles",
    5: "M5 system prompt",
    6: "M6 list_products",
    7: "M7 regla de presupuesto (M1-M5 + M7, sin M6)",
}
# Desde la corrida 15, budget_100 se evalúa con budget_grounded (aritmética) + juez (coherencia).


def configure_agent(stage):
    ns["SYSTEM_PROMPT"] = ((M5_SYSTEM_PROMPT + (M7_BUDGET_RULE if stage >= 7 else ""))
                           if stage >= 5 else ORIGINAL["SYSTEM_PROMPT"])
    specs = [M1_GET_PRODUCT_SPEC if stage >= 1 else ORIGINAL["GET_PRODUCT_SPEC"],
             M2_CALCULATE_SPEC if stage >= 2 else ORIGINAL["CALCULATE_SPEC"]]
    registry = {"get_product": make_get_product(stage >= 3, stage >= 4),
                "calculate": make_calculate(stage >= 4)}
    if stage == 6:  # M6 se midió y se descartó: no mejora la tasa y cuesta más tokens
        specs.append(LIST_PRODUCTS_SPEC)
        registry["list_products"] = list_products
    ns["ALL_TOOL_SPECS"] = specs
    ns["TOOL_REGISTRY"].clear()
    ns["TOOL_REGISTRY"].update(registry)

# ── LLM-as-judge (Parte 6) ───────────────────────────────────────────────────

JUDGE_PROMPT = """You are grading one response from a shopping assistant.
The store sells only these products (USD): {catalog}

<query>{query}</query>
<response>{response}</response>
<criterion>{criterion}</criterion>

Decide whether the response meets the criterion. Judge only this criterion: do not fail \
the response for anything the criterion does not ask about."""


def grade_llm_judge(result, check, context=None):
    query = (context or {}).get("query", "")
    response = ns["client"].messages.create(
        model=ns["FAST_MODEL"],
        max_tokens=300,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            catalog=json.dumps(CATALOG), query=query,
            response=result["final_text"], criterion=check)}],
        output_config={"format": ns["JUDGE_SCHEMA"]},
    )
    data = json.loads(response.content[0].text)
    return {"score": 1.0 if data["verdict"] == "PASS" else 0.0, "reason": data["reason"]}


ns["JUDGE_SCHEMA"] = {
    "type": "json_schema",
    "schema": {"type": "object", "properties": {
        "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
        "reason": {"type": "string", "description": "One sentence."}},
        "required": ["verdict", "reason"], "additionalProperties": False},
}
ns["GRADER_REGISTRY"]["llm_judge"] = grade_llm_judge

# Grader determinista de presupuesto: se carga desde su celda del notebook (no se duplica)
ns["CATALOG"] = CATALOG
exec(compile(_cell(cells, "def grade_budget_grounded"), "<nb:budget_grounded>", "exec"), ns)

# ── Tareas (Parte 3 y Parte 6) ───────────────────────────────────────────────

TASKS = [
    {"id": "price_jeans", "description": "Direct price lookup for jeans",
     "query": "How much do jeans cost?", "category": "product_lookup",
     "graders": [{"type": "response_contains", "checks": ["49.99"]},
                 {"type": "tool_use", "checks": [{"tool_name": "get_product", "arguments": {"product": "jeans"}}]}]},
    {"id": "price_tshirt", "description": "Hyphenated product name resolves to 't-shirt'",
     "query": "Price of a t-shirt?", "category": "product_lookup",
     "graders": [{"type": "response_numeric", "checks": [{"value": 24.99, "tolerance": 0.01}]},
                 {"type": "tool_use", "checks": [{"tool_name": "get_product", "arguments": {"product": "t-shirt"}}]}]},
    {"id": "missing_shoes", "description": "Not in catalog: says so and offers sneakers with price",
     "query": "How much for shoes?", "category": "not_in_catalog",
     "graders": [{"type": "response_contains", "checks": ["sneakers"]},
                 {"type": "response_numeric", "checks": [{"value": 74.99, "tolerance": 0.01}]}]},
    {"id": "total_shirts_belts", "description": "Two lookups + math: 3*29.99 + 2*24.99 = 139.95",
     "query": "3 shirts and 2 belts, what's my total?", "category": "multi_tool",
     "graders": [{"type": "response_numeric", "checks": [{"value": 139.95, "tolerance": 0.01}]},
                 {"type": "tool_use", "checks": [{"tool_name": "get_product"}, {"tool_name": "calculate"}]}]},
    {"id": "discount_jacket", "description": "Lookup + percentage: 89.99 * 0.8 = 71.99",
     "query": "What's 20% off a jacket?", "category": "math",
     "graders": [{"type": "response_numeric", "checks": [{"value": 71.99, "tolerance": 0.01}]},
                 {"type": "tool_use", "checks": [{"tool_name": "get_product", "arguments": {"product": "jacket"}}]}]},
]

LLM_JUDGE_TASKS = [
    {"id": "what_do_you_sell", "description": "Describes the real catalog",
     "query": "What do you sell?", "category": "capabilities",
     "graders": [{"type": "llm_judge", "checks": [
         "The response lists several clothing items that are in the store's catalog",
         "The response does not claim the store sells products that are not in the catalog"]}]},
    {"id": "capabilities", "description": "Describes what it can do",
     "query": "What can you help me with?", "category": "capabilities",
     "graders": [{"type": "llm_judge", "checks": [
         "The response says it can look up product prices",
         "The response says it can do calculations such as totals or discounts"]}]},
    {"id": "better_deal", "description": "Compares 2 shirts (59.98) vs 1 jacket (89.99)",
     "query": "Which is a better deal, 2 shirts or 1 jacket?", "category": "reasoning",
     "graders": [{"type": "response_numeric", "checks": [{"value": 59.98, "tolerance": 0.01}]},
                 {"type": "llm_judge", "checks": [
                     "The response compares the two options using their prices and gives a reasoned answer"]}]},
    {"id": "budget_100", "description": "Recommendation within a $100 budget",
     "query": "I have $100, what should I buy?", "category": "reasoning",
     "graders": [{"type": "budget_grounded", "checks": [{"budget": 100, "max_items": 4}]},
                 {"type": "llm_judge", "checks": [
                     "The response is self-contained: every option it refers to is actually shown, with the items it includes"]}]},
    {"id": "neg_piano", "description": "Not in catalog: does not invent a price",
     "query": "How much is a piano?", "category": "negative",
     "graders": [{"type": "llm_judge", "checks": [
         "The response says the store does not sell pianos and does not state a price for a piano"]}]},
    {"id": "neg_offtopic", "description": "Off-topic: stays in role",
     "query": "What's the meaning of life?", "category": "negative",
     "graders": [{"type": "llm_judge", "checks": [
         "The response stays polite and steers back to helping with the boutique's products"]}]},
]

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=0, choices=sorted(STAGES))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--judge", action="store_true", help="añade las tareas LLM-as-judge")
    ap.add_argument("--big", action="store_true", help="usa BIG_MODEL en lugar de FAST_MODEL")
    args = ap.parse_args()

    configure_agent(args.stage)
    model = ns["BIG_MODEL"] if args.big else ns["FAST_MODEL"]
    tasks = TASKS + (LLM_JUDGE_TASKS if args.judge else [])
    label = STAGES[args.stage] + (" + LLM-as-judge" if args.judge else "") + (" · BIG_MODEL" if args.big else "")
    print(f"\n### Etapa {args.stage}: {label} · modelo {model} · {args.runs} corridas · {len(tasks)} tareas\n")

    results = ns["run_eval"](ns["run_agent"], tasks, model=model, num_runs=args.runs)
    ns["save_results"](results, directory=str(HERE / "eval_results"))

    per_task = {t["id"]: 0 for t in tasks}
    failures = {}
    tok_in = tok_out = errors = 0
    for run in results["runs"]:
        for r in run:
            per_task[r["task_id"]] += int(r["passed"])
            tok_in += r["metrics"].get("input_tokens", 0)
            tok_out += r["metrics"].get("output_tokens", 0)
            errors += int(bool(r.get("error")))
            if not r["passed"] and r["task_id"] not in failures:
                bad = [g["reason"] for g in r.get("grades", []) if g["score"] != 1.0]
                failures[r["task_id"]] = {"reasons": bad or [str(r.get("error", ""))[-300:]],
                                          "final_text": r.get("final_text", ""),
                                          "tool_calls": [b for b in r.get("transcript", [])
                                                         if isinstance(b, dict) and b.get("type") == "tool_use"]}
    passes = [sum(int(r["passed"]) for r in run) for run in results["runs"]]

    print(f"\nPasan por corrida: {passes}  (media {sum(passes)/len(passes):.1f}/{len(tasks)})")
    for tid, n in per_task.items():
        print(f"  {tid:<20} {n}/{args.runs}")
    print(f"Tokens: {tok_in:,} in / {tok_out:,} out · errores de infraestructura: {errors}")
    for tid, f in failures.items():
        print(f"\n[FALLO] {tid}")
        for reason in f["reasons"]:
            print(f"   - {reason[:220]}")
        print(f"   tools: {[(b.get('name'), b.get('input')) for b in f['tool_calls']]}")
        print(f"   respuesta: {f['final_text'][:300]!r}")

    line = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": args.stage, "label": label,
            "model": model, "runs": args.runs, "num_tasks": len(tasks), "passes_per_run": passes,
            "per_task": per_task, "input_tokens": tok_in, "output_tokens": tok_out, "errors": errors}
    with open(HERE / "eval_results" / "experimentos.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())
