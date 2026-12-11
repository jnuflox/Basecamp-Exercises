"""Experimentos del laboratorio Inference Optimization (ver plan.md, secciones 5-7 y 6.1).

Carga las definiciones del propio Inference_Optimization.py (sin duplicarlas) y registra
cada medición en resultados/corridas.jsonl.

  uv run python experimentos.py base            # Partes 1-4 tal cual (v0 UNA vez -> baseline.json)
  uv run python experimentos.py sprint S1 S2    # configuraciones del sprint (plan.md §7)
  uv run python experimentos.py tools           # T1-T3: structured output vs tool forzada vs tool agéntica

El grader, GOLD, engagement_score y los pipelines no se modifican.
"""
import ast
import pathlib
import statistics
import sys
import time

import registro

AQUI = pathlib.Path(__file__).resolve().parent
FUENTE = AQUI / "Inference_Optimization.py"

# Llamadas que gastan API (o dependen de ellas): no se ejecutan al cargar definiciones.
CARAS = {"_stream_request", "run_portfolio", "extract_structured", "run_scorecard",
         "cached_extract", "triage", "measure", "steering_committee_slide"}


def celdas_de_codigo() -> list[str]:
    texto = FUENTE.read_text(encoding="utf-8")
    trozos = texto.split("\n# %%")
    trozos[0] = trozos[0].removeprefix("# %%")
    return [t.split("\n", 1)[1] for t in trozos if not t.startswith(" [markdown]")]


def _llama_cara(nodo) -> bool:
    for n in ast.walk(nodo):
        if isinstance(n, ast.Call):
            f = n.func
            nombre = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if nombre in CARAS:
                return True
    return False


def cargar_definiciones() -> dict:
    """Ejecuta solo imports, definiciones y asignaciones baratas de todas las celdas."""
    ns = {"__name__": "__main__"}
    registro.ACTIVO = False
    ns["BASELINE"] = registro.cargar_baseline()
    for celda in celdas_de_codigo():
        for nodo in ast.parse(celda).body:
            if isinstance(nodo, (ast.Expr, ast.For)):
                continue
            if not isinstance(nodo, (ast.FunctionDef, ast.ClassDef)) and _llama_cara(nodo):
                continue
            if isinstance(nodo, ast.Assign) and any(
                    getattr(t, "id", "") == "BASELINE" for t in nodo.targets):
                continue
            try:
                exec(compile(ast.Module([nodo], []), "Inference_Optimization.py", "exec"), ns)
            except NameError:
                pass  # depende de una medición que no se ejecutó (p. ej. `par`)
    registro.ACTIVO = True
    return ns


# ── Fase base: Partes 1-4 tal cual (incluye v0, una sola vez) ─────────────────────────────
def fase_base():
    if registro.BASELINE_JSON.exists():
        raise SystemExit("baseline.json ya existe: v0 se mide una sola vez. Bórralo a mano "
                         "si de verdad quieres repetirlo.")
    ns = {"__name__": "__main__"}
    for celda in celdas_de_codigo():
        exec(compile(celda, "Inference_Optimization.py", "exec"), ns)
        if "build_batch_requests(CONTRACTS)" in celda:
            break  # Partes 5-6 las corren el sprint y la ejecución final del notebook


# ── Sprint (plan.md §7) ───────────────────────────────────────────────────────────────────
def configuraciones(ns):
    H, S, O = ns["MODEL_HAIKU"], ns["MODEL_SONNET"], ns["MODEL_OPUS"]
    base = dict(triage_routing=False, routine_model=O, complex_model=O, cache_playbook=False,
                structured_single_pass=False, max_tokens=8000, effort=None, parallel_workers=0)
    s1 = base | dict(structured_single_pass=True, max_tokens=1000)
    s2 = s1 | dict(cache_playbook=True)
    s3 = s2 | dict(routine_model=S, complex_model=S)
    s4 = s3 | dict(effort="low")
    s5 = s2 | dict(routine_model=H, complex_model=H)
    s6 = s2 | dict(triage_routing=True, routine_model=H, complex_model=S)
    s6b = s6 | dict(effort="low")
    return {
        "S1": ("1 pasada + schema (Opus)", s1, 1),
        "S2": ("+ caché del playbook (Opus)", s2, 2),
        "S3": ("+ Sonnet", s3, 2),
        "S4": ("+ effort low (Sonnet)", s4, 2),
        "S5": ("Haiku para todo", s5, 2),
        "S6": ("Routing Haiku/Sonnet", s6, 2),
        "S6b": ("Routing Haiku/Sonnet + effort low", s6b, 2),
        # S7 y S8 se fijan tras ver S4-S6 (plan.md §7): mejor configuración + paralelo, variante libre
        "S7": ("Haiku para todo + paralelo ×4", s5 | dict(parallel_workers=4), 1),
        "S8": ("Haiku + risk_tier calculado en código", s5 | dict(derive_risk_tier=True), 3),
    }


def correr_sprint(ns, claves):
    cfgs = configuraciones(ns)
    BASELINE = ns["BASELINE"]
    for clave in claves:
        nombre, cfg, pasadas = cfgs[clave]
        ns["CONFIG"] = dict(cfg)
        pipeline = ns["clausescan_v1"]
        if ns["CONFIG"].get("derive_risk_tier"):
            pipeline = s8_pipeline(ns)
        for p in range(1, pasadas + 1):
            cap = registro.capturar(pipeline)
            rep = ns["run_scorecard"](cap, label=f"{clave} · {nombre} · pasada {p}/{pasadas}")
            registro.guardar_reporte("sprint", rep, cap, etiqueta=clave, nombre=nombre,
                                     pasada=p, pasadas=pasadas, config=ns["CONFIG"],
                                     score=ns["engagement_score"](rep, BASELINE))


def derivar_risk_tier(fields, normalize_cap):
    """La regla del playbook es determinista: HIGH = change-of-control Y sin cap; MEDIUM = una
    de las dos banderas; LOW = ninguna. Se calcula en código a partir de los dos campos que el
    modelo sí lee del contrato, en lugar de pedirle al modelo que haga la cuenta."""
    if not fields:
        return fields
    banderas = bool(fields.get("change_of_control")) + (normalize_cap(fields.get("liability_cap_usd")) is None)
    return {**fields, "risk_tier": ("LOW", "MEDIUM", "HIGH")[banderas], "risk_tier_modelo": fields.get("risk_tier")}


def s8_pipeline(ns):
    """Variante libre (S8): clausescan_v1 tal cual + risk_tier derivado en código."""
    def pipe(contract):
        out = ns["clausescan_v1"](contract)
        out["fields"] = derivar_risk_tier(out["fields"], ns["_normalize_cap"])
        return out
    return pipe


# ── Experimento de tools (plan.md §6.1) ───────────────────────────────────────────────────
def correr_tools(ns):
    client, S = ns["client"], ns["MODEL_SONNET"]
    schema = ns["EXTRACTION_SCHEMA"]["schema"]
    record_tool = {"name": "record_contract_fields",
                   "description": "Record the five audited fields (plus evidence) for one contract.",
                   "input_schema": schema}
    get_tool = {"name": "get_contract",
                "description": "Return the full text of a supplier contract by its ID.",
                "input_schema": {"type": "object",
                                 "properties": {"contract_id": {"type": "string"}},
                                 "required": ["contract_id"]}}
    por_id = {c["id"]: c for c in ns["CONTRACTS"]}

    def llamada(t_ref, **kw):
        t0 = time.perf_counter()
        ttft, total, resp = ns["_stream_request"](model=S, max_tokens=1000,
                                                  system=ns["CACHED_SYSTEM"], **kw)
        return resp, {"inicio": t0 - t_ref, "ttft": ttft, "ttc": total,
                      **registro.uso(resp.usage), "cost": ns["calculate_cost"](S, resp.usage)}

    def t1(c, t_ref):
        resp, info = llamada(t_ref, messages=[{"role": "user", "content":
                                               ns["EXTRACT_INSTRUCTION"] + c["text"]}],
                             output_config={"format": ns["EXTRACTION_SCHEMA"]})
        return ns["extract_json"](ns["text_of"](resp)), [info]

    def tool_input(resp, nombre):
        for b in resp.content:
            if b.type == "tool_use" and b.name == nombre:
                return b
        return None

    def t2(c, t_ref):
        resp, info = llamada(t_ref, messages=[{"role": "user", "content":
                                               "Record the five audited fields for the contract "
                                               "below with the record_contract_fields tool."
                                               "\n\nCONTRACT:\n" + c["text"]}],
                             tools=[record_tool],
                             tool_choice={"type": "tool", "name": "record_contract_fields"})
        b = tool_input(resp, "record_contract_fields")
        return (b.input if b else None), [info]

    def t3(c, t_ref):
        msgs = [{"role": "user", "content":
                 f"Review supplier contract {c['id']}. Fetch its text with get_contract, then "
                 "record the five audited fields with record_contract_fields."}]
        r1, i1 = llamada(t_ref, messages=msgs, tools=[get_tool, record_tool],
                         tool_choice={"type": "tool", "name": "get_contract"})
        pedido = tool_input(r1, "get_contract")
        cid = (pedido.input or {}).get("contract_id", c["id"]) if pedido else c["id"]
        texto = por_id.get(cid, c)["text"]           # "ejecutar" la tool: leer el contrato
        msgs += [{"role": "assistant", "content": r1.content},
                 {"role": "user", "content": [{"type": "tool_result",
                                               "tool_use_id": pedido.id, "content": texto}]}]
        r2, i2 = llamada(t_ref, messages=msgs, tools=[get_tool, record_tool],
                         tool_choice={"type": "tool", "name": "record_contract_fields"})
        b = tool_input(r2, "record_contract_fields")
        return (b.input if b else None), [i1, i2]

    variantes = [("T1", "Structured output", t1), ("T2", "Tool forzada", t2),
                 ("T3", "Tool agéntica get_contract", t3)]
    for clave, nombre, fn in variantes:
        filas = []
        for c in ns["CONTRACTS"]:
            t_ref = time.perf_counter()
            fields, llamadas = fn(c, t_ref)
            elapsed = time.perf_counter() - t_ref
            checks = ns["grade_fields"](fields, ns["GOLD"][c["id"]])
            filas.append({"id": c["id"], "fields": fields, "checks": checks,
                          "n_correct": sum(checks.values()), "n_fields": len(checks),
                          "elapsed": elapsed, "ttft": llamadas[0]["ttft"],
                          "cost": sum(l["cost"] for l in llamadas), "calls": len(llamadas),
                          "llamadas": llamadas})
            print(f"  {clave} {c['id']}: {sum(checks.values())}/5 · {elapsed:.1f}s · "
                  f"${filas[-1]['cost']:.4f} · {len(llamadas)} llamada(s)")
        total = sum(f["n_fields"] for f in filas)
        rep = {"variante": clave, "nombre": nombre, "model": S, "rows": filas,
               "accuracy": sum(f["n_correct"] for f in filas) / total,
               "p50_s": statistics.median(f["elapsed"] for f in filas),
               "p50_ttft": statistics.median(f["ttft"] for f in filas),
               "cost_per_contract": sum(f["cost"] for f in filas) / len(filas)}
        print(f"{clave} {nombre}: acc {rep['accuracy']*100:.0f}% · p50 {rep['p50_s']:.1f}s · "
              f"${rep['cost_per_contract']:.4f}/contrato")
        registro.guardar("tools", rep)


# ── Caché en frío de verdad ───────────────────────────────────────────────────────────────
def correr_cache_frio(ns):
    """La celda de la palanca 1 encontró la caché ya escrita: la caché es por organización y
    otra sesión con la misma clave había usado el mismo playbook en los últimos 5 minutos.
    Para ver una escritura real, se antepone una marca única al playbook (el prefijo sigue
    siendo idéntico entre las dos llamadas) y se repite el par frío → caliente."""
    import uuid
    S, c = ns["MODEL_SONNET"], ns["CONTRACTS"][0]
    system = [{"type": "text", "text": f"[sesión {uuid.uuid4()}]\n" + ns["PLAYBOOK"],
               "cache_control": {"type": "ephemeral"}}]
    for fase in ("cold", "warm"):
        ttft, total, resp = ns["_stream_request"](
            [{"role": "user", "content": ns["EXTRACT_INSTRUCTION"] + c["text"]}],
            model=S, max_tokens=1000, system=system,
            output_config={"format": ns["EXTRACTION_SCHEMA"]})
        u = registro.uso(resp.usage)
        print(f"{fase}: {total*1000:.0f} ms · TTFT {ttft*1000:.0f} ms · {u}")
        registro.guardar("cache", {"fase": fase, "model": S, "ms": total * 1000, "ttft_ms": ttft * 1000,
                                   "uso": u, "cost": ns["calculate_cost"](S, resp.usage),
                                   "nota": "prefijo único (caché fría garantizada), schema, streaming"})


if __name__ == "__main__":
    registro.ORIGEN = "experimentos"
    orden = sys.argv[1] if len(sys.argv) > 1 else ""
    if orden == "base":
        fase_base()
    elif orden == "sprint":
        correr_sprint(cargar_definiciones(), sys.argv[2:])
    elif orden == "tools":
        correr_tools(cargar_definiciones())
    elif orden == "cache":
        correr_cache_frio(cargar_definiciones())
    else:
        raise SystemExit(__doc__)
