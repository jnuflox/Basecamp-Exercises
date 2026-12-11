"""Genera reporte_evals.html: los 6 pasos del ejercicio y sus resultados, con gráficos.

Solo LEE datos que ya existen; no llama a la API ni toca el notebook:
  - eval_results/experimentos.jsonl   (una línea por etapa medida con experimentos.py)
  - etiquetas_corridas.json           (nombre de cada corrida, por número de línea)
  - eval_results/eval_*.json          (la última corrida completa del notebook, 11 tareas)
  - Building_an_Eval.ipynb            (salida de la validación del juez)

    uv run python generar_reporte.py      # -> reporte_evals.html
"""
import glob
import html
import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "reporte_evals.html"

# ── Datos ────────────────────────────────────────────────────────────────────

runs = [json.loads(l) for l in (HERE / "eval_results" / "experimentos.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
labels_file = HERE / "etiquetas_corridas.json"
labels = json.loads(labels_file.read_text(encoding="utf-8")) if labels_file.exists() else {}
for i, r in enumerate(runs, 1):
    r["n"] = i
    r["name"] = labels.get(str(i), r["label"])
    r["passed"] = sum(r["passes_per_run"])
    r["total"] = r["runs"] * r["num_tasks"]
    r["rate"] = r["passed"] / r["total"]
    r["tok_per_exec"] = (r["input_tokens"] + r["output_tokens"]) / r["total"]
    r["big"] = "opus" in r["model"]

det = [r for r in runs if r["num_tasks"] == 5]     # 5 tareas deterministas
full = [r for r in runs if r["num_tasks"] == 11]   # + 6 tareas con LLM-as-judge

# Última corrida completa del notebook (11 tareas)
nb_final = None
# El notebook guarda como eval_default_* (run_eval sin model=); experimentos.py como eval_<modelo>_*
for f in sorted(glob.glob(str(HERE / "eval_results" / "eval_default_*.json")), key=lambda f: pathlib.Path(f).stat().st_mtime, reverse=True):
    d = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
    if d["config"]["num_tasks"] == 11:
        nb_final = d
        nb_final["file"] = pathlib.Path(f).name
        break

nb = json.loads((HERE / "Building_an_Eval.ipynb").read_text(encoding="utf-8"))
nb_text = "\n".join("".join(o.get("text", "")) for c in nb["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
m = re.search(r"Judge sanity check: (\d+)/(\d+)", nb_text)
judge_ok, judge_n = (int(m.group(1)), int(m.group(2))) if m else (None, None)
judge_lines = re.findall(r"^(OK |XX ) expected (PASS|FAIL): (\d)/3 \| (.*)$", nb_text, re.M)

TASK_ORDER = ["price_jeans", "price_tshirt", "missing_shoes", "total_shirts_belts", "discount_jacket",
              "what_do_you_sell", "capabilities", "better_deal", "budget_100", "neg_piano", "neg_offtopic"]

baseline = det[0]
final_det = max((r for r in det if not r["big"] and r["runs"] >= 10), key=lambda r: r["n"])
final_full = full[-1]
opus = next((r for r in det if r["big"]), None)
nb_final_rate = None
if nb_final:
    p = sum(r["passed"] for run in nb_final["runs"] for r in run)
    t = sum(len(run) for run in nb_final["runs"])
    nb_final_rate = (p, t)

esc = html.escape


def pct(x):
    return f"{x * 100:.0f}%"

# ── Gráficos (SVG generado desde los datos) ──────────────────────────────────

def bar_chart(items, max_value, fmt, aria, width=720, row=30, label_w=330):
    """Barras horizontales; items: (etiqueta, valor, clase, tooltip)."""
    h = row * len(items) + 28
    plot_w = width - label_w - 64
    out = [f'<svg class="chart" viewBox="0 0 {width} {h}" role="img" aria-label="{esc(aria)}">']
    for k in range(5):  # rejilla 0, 25, 50, 75, 100 %
        x = label_w + plot_w * k / 4
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="4" y2="{h - 22}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{h - 6}" text-anchor="middle">{fmt(max_value * k / 4)}</text>')
    for i, (lab, val, cls, tip) in enumerate(items):
        y = 6 + i * row
        bh = row - 12
        w = max(plot_w * val / max_value, 2)
        r = min(4, w / 2)
        x0 = label_w
        path = (f"M{x0},{y} H{x0 + w - r:.1f} Q{x0 + w:.1f},{y} {x0 + w:.1f},{y + r} "
                f"V{y + bh - r} Q{x0 + w:.1f},{y + bh} {x0 + w - r:.1f},{y + bh} H{x0} Z")
        out.append(f'<g class="hit" data-tip="{esc(tip)}"><rect class="hitbox" x="0" y="{y - 5}" width="{width}" height="{row}"/>'
                   f'<text class="lab" x="{label_w - 10}" y="{y + bh / 2 + 4}" text-anchor="end">{esc(lab)}</text>'
                   f'<path class="bar {cls}" d="{path}"/>'
                   f'<text class="val" x="{x0 + w + 6:.1f}" y="{y + bh / 2 + 4}">{fmt(val)}</text></g>')
    out.append(f'<line class="axis" x1="{label_w}" x2="{label_w}" y1="2" y2="{h - 22}"/></svg>')
    return "\n".join(out)


SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac"]  # azul, claro -> oscuro


def heat_color(v):
    idx = min(int(v * (len(SEQ) - 1) + 0.5), len(SEQ) - 1)
    return SEQ[idx], ("#ffffff" if idx >= 3 else "#191919")


def heatmap(cols, aria):
    """cols: (nombre, {task: (pasan, de)})."""
    cw, rh, lw, top = 92, 28, 170, 96
    w = lw + cw * len(cols) + 8
    h = top + rh * len(TASK_ORDER) + 8
    out = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(aria)}">']
    for j, (name, _) in enumerate(cols):
        x = lw + cw * j + cw / 2
        out.append(f'<text class="tick" transform="translate({x:.0f},{top - 8}) rotate(-28)" text-anchor="start">{esc(name)}</text>')
    for i, task in enumerate(TASK_ORDER):
        y = top + rh * i
        out.append(f'<text class="lab" x="{lw - 10}" y="{y + rh / 2 + 4}" text-anchor="end">{task}</text>')
        for j, (name, data) in enumerate(cols):
            x = lw + cw * j
            if task not in data:
                out.append(f'<text class="tick" x="{x + cw / 2}" y="{y + rh / 2 + 4}" text-anchor="middle">—</text>')
                continue
            p, t = data[task]
            fill, ink = heat_color(p / t)
            out.append(f'<g class="hit" data-tip="{esc(task)} · {esc(name)}: {p}/{t}">'
                       f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{rh - 2}" rx="4" fill="{fill}"/>'
                       f'<text x="{x + cw / 2}" y="{y + rh / 2 + 4}" text-anchor="middle" fill="{ink}" class="cell">{p}/{t}</text></g>')
    out.append("</svg>")
    return "\n".join(out)


def table(headers, rows):
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'


# Gráfico 1: tareas deterministas por etapa
det_items = [(r["name"] + (f" ({r['runs']} corridas)" if r["runs"] != 5 else ""), r["rate"],
              "s2" if r["big"] else "s1",
              f"{r['name']} · {r['model']} · {r['passed']}/{r['total']} ejecuciones aprobadas")
             for r in det]
chart_det = bar_chart(det_items, 1.0, pct, "Tasa de aprobación de las 5 tareas deterministas por etapa")

# Gráfico 2: suite completa
full_items = [(r["name"] + (f" ({r['runs']} corridas)" if r["runs"] != 5 else ""), r["rate"], "s1",
               f"{r['name']} · {r['passed']}/{r['total']} ejecuciones aprobadas") for r in full]
if nb_final_rate:
    full_items.append(("Notebook · ejecución final", nb_final_rate[0] / nb_final_rate[1], "s1",
                       f"Notebook ({nb_final['file']}) · {nb_final_rate[0]}/{nb_final_rate[1]}"))
chart_full = bar_chart(full_items, 1.0, pct, "Tasa de aprobación de la suite completa (11 tareas)")

# Gráfico 3: tokens por ejecución de tarea (gráfico aparte: nunca doble eje)
tok_items = [(r["name"] + (" · Opus" if r["big"] and "Opus" not in r["name"] else ""),
              r["tok_per_exec"], "s2" if r["big"] else "s1",
              f"{r['name']}: {r['input_tokens']:,} in + {r['output_tokens']:,} out / {r['total']} ejecuciones")
             for r in det]
tok_max = 1000 * (int(max(r["tok_per_exec"] for r in det) * 1.1 // 1000) + 1)
chart_tok = bar_chart(tok_items, tok_max, lambda v: f"{v:,.0f}", "Tokens por ejecución de tarea")

# Gráfico 4: mapa de calor tarea × etapa
cols = [(r["name"].split(" · ")[0], {k: (v, r["runs"]) for k, v in r["per_task"].items()}) for r in full]
if nb_final:
    per = {}
    for run in nb_final["runs"]:
        for x in run:
            p, t = per.get(x["task_id"], (0, 0))
            per[x["task_id"]] = (p + int(x["passed"]), t + 1)
    cols.append(("Notebook", per))
chart_heat = heatmap(cols, "Aprobaciones por tarea y etapa")

# Tabla de todas las corridas
rows = [[r["n"], esc(r["ts"]), esc(r["name"]), esc(r["model"]), r["num_tasks"], r["runs"],
         f"{r['passed']}/{r['total']}", pct(r["rate"]), f"{r['input_tokens']:,} / {r['output_tokens']:,}"]
        for r in runs]
tbl_runs = table(["#", "Fecha", "Etapa", "Modelo", "Tareas", "Corridas", "Aprobadas", "Tasa", "Tokens in / out"], rows)
tbl_heat = table(["Tarea"] + [c[0] for c in cols],
                 [[t] + [(f"{c[1][t][0]}/{c[1][t][1]}" if t in c[1] else "—") for c in cols] for t in TASK_ORDER])

# ── Diagrama de flujo del eval ───────────────────────────────────────────────

FLOW = """
<svg class="chart flow" viewBox="0 0 860 250" role="img" aria-label="Diagrama de flujo: tareas, runner, agente, graders y resultados">
  <defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="arrowhead"/></marker></defs>
  <g class="node"><rect x="10" y="20" width="150" height="70" rx="10"/><text x="85" y="50" text-anchor="middle" class="nt">Tasks</text><text x="85" y="70" text-anchor="middle" class="ns">id · query · graders</text></g>
  <g class="node"><rect x="230" y="20" width="160" height="70" rx="10"/><text x="310" y="50" text-anchor="middle" class="nt">Runner</text><text x="310" y="70" text-anchor="middle" class="ns">run_eval · 5 hilos</text></g>
  <g class="node accent"><rect x="460" y="20" width="170" height="70" rx="10"/><text x="545" y="50" text-anchor="middle" class="nt">Agente boutique</text><text x="545" y="70" text-anchor="middle" class="ns">Haiku + tools</text></g>
  <g class="node"><rect x="690" y="20" width="160" height="70" rx="10"/><text x="770" y="50" text-anchor="middle" class="nt">Transcript</text><text x="770" y="70" text-anchor="middle" class="ns">parse_transcript</text></g>
  <g class="node"><rect x="690" y="160" width="160" height="70" rx="10"/><text x="770" y="186" text-anchor="middle" class="nt">Graders</text><text x="770" y="206" text-anchor="middle" class="ns">contains · numeric</text><text x="770" y="220" text-anchor="middle" class="ns">tool_use · llm_judge</text></g>
  <g class="node"><rect x="400" y="160" width="190" height="70" rx="10"/><text x="495" y="190" text-anchor="middle" class="nt">Results</text><text x="495" y="210" text-anchor="middle" class="ns">PASS solo si TODOS los checks pasan</text></g>
  <g class="node"><rect x="110" y="160" width="200" height="70" rx="10"/><text x="210" y="190" text-anchor="middle" class="nt">Mejora (1 palanca)</text><text x="210" y="210" text-anchor="middle" class="ns">prompt · specs · errores</text></g>
  <path class="edge" d="M160,55 H228" marker-end="url(#arr)"/>
  <path class="edge" d="M390,55 H458" marker-end="url(#arr)"/>
  <path class="edge" d="M630,55 H688" marker-end="url(#arr)"/>
  <path class="edge" d="M770,90 V158" marker-end="url(#arr)"/>
  <path class="edge" d="M690,195 H592" marker-end="url(#arr)"/>
  <path class="edge" d="M400,195 H312" marker-end="url(#arr)"/>
  <path class="edge dashed" d="M210,160 V125 H545 V92" marker-end="url(#arr)"/>
  <text class="ns" x="380" y="118" text-anchor="middle">re-ejecutar el eval (5–10 corridas)</text>
  <g class="loop"><rect x="560" y="100" width="100" height="22" rx="6"/><text x="610" y="115" text-anchor="middle">get_product · calculate</text></g>
</svg>"""

# ── Pasos ────────────────────────────────────────────────────────────────────

def step(num, es, en, did, found, extra=""):
    return f"""
<section class="step">
  <div class="step-head"><span class="badge" aria-label="Completado">✓</span>
    <h3>{num}. {esc(es)} <span class="en">· {esc(en)}</span></h3></div>
  <div class="cols"><div><h4>Qué se hizo</h4>{did}</div><div><h4>Qué se encontró</h4>{found}</div></div>
  {extra}
</section>"""


fails_base = "".join(f"<li><code>{t}</code>: {v}/{baseline['runs']}</li>" for t, v in baseline["per_task"].items())

steps_html = "".join([
    step(1, "Conoce al agente", "Meet the agent",
         "<p>Leí el agente (celda 5): un catálogo de 12 productos, dos tools (<code>get_product</code>, "
         "<code>calculate</code>) y el prompt <code>\"You are a helpful assistant.\"</code>. Las 6 consultas sugeridas "
         "se lanzaron como tareas del eval, para que cada observación quede medida y no dependa de una charla suelta.</p>",
         "<ul><li>Las specs están vacías: <code>description: \"get_product\"</code>, <code>\"calculator\"</code>, "
         "<code>\"operator\"</code>.</li><li>Ante «3 shirts and 2 belts» o «20% off a jacket» el agente "
         "<b>no llama a ninguna tool</b>: le pide el precio al cliente.</li><li>«shoes» llama a "
         "<code>get_product('shoes')</code>, recibe <code>Error: 'shoes'</code> y se rinde.</li>"
         "<li>«t-shirt» funciona: el guion no era un problema (hipótesis H1 descartada).</li></ul>"),
    step(2, "Lee el framework", "Read the framework",
         "<p>Tasks → Runner → Graders → Results. Graders en un <i>registry</i> (dict); el runner no imprime, "
         "recibe el agente como parámetro y separa <i>fallo de ejecución</i> (error) de <i>fallo de tarea</i> "
         "(respuesta incorrecta). Una tarea pasa solo si pasan todos sus checks.</p>",
         "<ul><li><code>response_numeric</code>: su regex también captura comas sueltas (<code>','</code>). "
         "Es inofensivo, pero ensucia los mensajes.</li><li><code>parse_transcript</code> y <code>run_agent</code> se quedan "
         "solo con el <b>último</b> bloque de texto. Si el agente escribe entre llamadas a tools, el cliente "
         "pierde parte de la respuesta (lo destapó <code>budget_100</code>).</li></ul>",
         FLOW),
    step(3, "Escribe tus evals", "Write your evals",
         "<p>Cinco tareas nuevas junto al ejemplo <code>price_jeans</code>. Se comprueba el argumento exacto de "
         "<code>tool_use</code> solo cuando el argumento es lo que se prueba (t-shirt, jacket).</p>"
         + table(["Tarea", "Consulta", "Esperado", "Graders"], [
             ["price_tshirt", "Price of a t-shirt?", "24.99", "numeric + tool_use(t-shirt)"],
             ["missing_shoes", "How much for shoes?", "no hay; sneakers 74.99", "contains + numeric"],
             ["total_shirts_belts", "3 shirts and 2 belts…", "3×29.99 + 2×24.99 = 139.95", "numeric + tool_use"],
             ["discount_jacket", "What's 20% off a jacket?", "89.99 × 0.8 = 71.99", "numeric + tool_use(jacket)"],
             ["what_do_you_sell", "What do you sell?", "catálogo real", "llm_judge (paso 6)"]]),
         "<p>«What do you sell?» no se puede corregir con texto ni con números: cualquier descripción válida del "
         "catálogo sirve. Pasa a la suite del juez (paso 6).</p>"),
    step(4, "Ejecuta el eval", "Run the eval",
         f"<p>Primera corrida, inspección de <code>discount_jacket</code> con <code>inspect_task</code> y línea base "
         f"de 5 corridas.</p><p class='kpi-inline'>Línea base: <b>{baseline['passed']}/{baseline['total']}</b> "
         f"({pct(baseline['rate'])})</p>",
         f"<ul>{fails_base}</ul><p>Los fallos son casi constantes (0/5, 1/5 y 0/5): no son mala suerte del muestreo. "
         f"Al agente le falta información para resolver estas consultas.</p>"),
    step(5, "Mejora y vuelve a ejecutar", "Improve. Re-run.",
         "<p>Un cambio cada vez sobre la celda del agente, midiendo cada etapa con 5–10 corridas "
         "(<code>experimentos.py</code>). Los cambios que no aportaban se descartaron.</p>",
         "<ul><li><b>M1</b> (describir <code>get_product</code> y listar el catálogo) basta para llegar a "
         f"{pct(det[1]['rate'])} en las 5 tareas deterministas.</li>"
         "<li>M2–M4 no mueven la tasa (4.8–5.0/5), pero la hacen más robusta frente a entradas raras.</li>"
         "<li>M5 introdujo una <b>alucinación</b>: «sneakers for $89.99» sin llamar a la tool. La corrigió M5b "
         "(«busca el precio real de la alternativa»).</li>"
         "<li>M6 (<code>list_products</code>) se descartó: no mejora y cuesta +9 % de tokens.</li>"
         "<li>M7–M7c: regla de presupuesto, máximo 3 opciones y la respuesta en un único mensaje final.</li></ul>"
         + (f"<p>Un modelo mayor no lo arregla: <b>Opus 4.8 con el agente original saca {pct(opus['rate'])}</b>, "
            f"frente al {pct(final_det['rate'])} de Haiku con las specs mejoradas.</p>" if opus else "")),
    step(6, "Agrega LLM como juez", "Add LLM-as-Judge",
         "<p><code>grade_llm_judge()</code> con salida estructurada (<code>output_config</code> + esquema "
         "<code>PASS/FAIL</code>), un criterio por llamada y el catálogo como contexto. Seis tareas: catálogo, "
         "capacidades, mejor oferta, presupuesto de $100 y dos negativas (piano y una pregunta fuera de tema).</p>"
         + (f"<p class='kpi-inline'>Validación del juez: <b>{judge_ok}/{judge_n}</b> casos conocidos acertados</p>"
            if judge_ok is not None else ""),
         "<ul><li>Falso negativo corregido: el juez penalizaba que el agente mencionara «discounts». Ahora se le pide "
         "que juzgue <i>solo</i> el criterio.</li><li>El juez falla alrededor de 1 de cada 3 veces en la suma "
         "jacket + hat = $109.98: tiene la misma debilidad aritmética que el agente. Además <b>aprobó dos respuestas que se "
         "pasaban del presupuesto</b>. La aritmética pasó a un grader determinista (ver «Pendientes ejecutados»).</li>"
         f"<li>Suite completa con el agente original: <b>{pct(full[0]['rate'])}</b> → final: "
         f"<b>{pct(final_full['rate'])}</b>"
         + (f" (notebook: {nb_final_rate[0]}/{nb_final_rate[1]})" if nb_final_rate else "") + ".</li></ul>"),
])

judge_tbl = ""
if judge_lines:
    judge_tbl = "<details><summary>Ver la validación del juez</summary>" + table(
        ["", "Esperado", "Aciertos", "Respuesta de prueba"],
        [["✓" if ok.strip() == "OK" else "✗", exp, f"{n}/3", esc(resp)] for ok, exp, n, resp in judge_lines]) + "</details>"

budget_lines = re.findall(r"^(OK |XX ) expected (PASS|FAIL) \| (.*)$", nb_text, re.M)
turn_lines = re.findall(r"^(max_turns=\d+)\s*: (PASS|FAIL) · turns=(\d+) · stopped=(\S+) · error=(\w+)$", nb_text, re.M)
grader_run = next((r for r in runs if r["name"].startswith("Grader det.")), None)

pend_html = f"""
<section class="step">
  <div class="step-head"><span class="badge" aria-label="Completado">✓</span><h3>Grader determinista para presupuestos <span class="en">· budget_grounded</span></h3></div>
  <div class="cols"><div><h4>Qué se hizo</h4>
  <p><code>grade_budget_grounded()</code> comprueba con código dos cosas: (1) cada cantidad en $ es un precio del catálogo,
  un total de hasta 4 artículos dentro del presupuesto o lo que sobra de él; (2) en cada frase que nombra 2 o más artículos,
  el total que se afirma es la suma real de esos artículos. Las cantidades redondeadas («around $95») admiten $1 de margen.
  <code>budget_100</code> usa ahora este grader para la aritmética y el juez solo para la coherencia.</p>
  {table(["", "Esperado", "Motivo del grader"], [["✓" if ok.strip() == "OK" else "✗", exp, esc(why)] for ok, exp, why in budget_lines]) if budget_lines else ""}
  </div><div><h4>Qué se encontró</h4>
  <p>Comparado con el juez sobre las 55 respuestas de <code>budget_100</code> guardadas: <b>49/55 coinciden</b>. De los 6 desacuerdos:</p>
  {table(["Caso", "Juez", "Grader", "Quién acierta"], [
      ["«Jeans + T-shirt + Socks + Hat — $84.97» (suman $104.96)", "PASS", "FAIL", "grader: se pasa del presupuesto"],
      ["«Jeans + Shirt + Hat + Socks — $99.97» (suman $109.96)", "PASS", "FAIL", "grader: se pasa del presupuesto"],
      ["Opciones correctas, con un encabezado confuso", "FAIL", "PASS", "grader: falso negativo del juez"],
      ["3 respuestas cortadas («All three options…» y solo se ve una)", "FAIL", "PASS", "juez: lo cubre el criterio de coherencia"]])}
  {f"<p class='kpi-inline'>Suite con el grader nuevo: <b>{grader_run['passed']}/{grader_run['total']}</b> ({pct(grader_run['rate'])}), {grader_run['runs']} corridas</p>" if grader_run else ""}
  </div></div>
</section>
<section class="step">
  <div class="step-head"><span class="badge" aria-label="Completado">✓</span><h3>Límite de turnos en <code>run_agent</code> <span class="en">· max turns guard</span></h3></div>
  <div class="cols"><div><h4>Qué se hizo</h4>
  <p><code>run_agent</code> se detiene tras <code>MAX_TURNS = 10</code> llamadas al modelo. La tarea cortada se sigue calificando
  (normalmente falla) y el runner guarda <code>metrics["stopped"] = "max_turns"</code>, así que un agente en bucle aparece como
  tarea fallida con motivo y no bloquea el eval.</p></div>
  <div><h4>Qué se encontró</h4>
  {table(["Límite", "Resultado", "Turnos", "stopped", "Error de ejecución"], [list(t) for t in turn_lines]) if turn_lines else "<p>—</p>"}
  <p>Con el límite normal la tarea pasa en pocos turnos; forzado a 1, se corta de forma controlada, sin excepción.</p></div></div>
</section>"""

# ── HTML ─────────────────────────────────────────────────────────────────────

CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;--good:#006c10;--critical:#dc3c3d}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;--good:#53c556}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;--good:#53c556}
*{box-sizing:border-box}
body{margin:0}
.viz-root{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--page);color:var(--text-primary);line-height:1.5;min-height:100vh}
main{max-width:1060px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 12px}h3{font-size:17px;margin:0}h4{font-size:13px;margin:0 0 6px;color:var(--text-secondary);text-transform:uppercase;letter-spacing:.04em}
.sub{color:var(--text-secondary);margin:0 0 24px}
.card,.step{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:20px;margin:0 0 16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:16px}
.tile .k{color:var(--text-secondary);font-size:13px}.tile .v{font-size:32px;font-weight:650}.tile .d{font-size:13px;color:var(--text-secondary)}
.step-head{display:flex;gap:10px;align-items:center;margin-bottom:12px}
.badge{display:inline-grid;place-items:center;width:26px;height:26px;border-radius:50%;background:var(--good);color:#fff;font-weight:700;font-size:14px}
.en{color:var(--text-secondary);font-weight:400}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:20px}@media (max-width:760px){.cols{grid-template-columns:1fr}}
.kpi-inline{font-size:15px}
ul{padding-left:20px;margin:0}li{margin:4px 0}
code{font-family:ui-monospace,Consolas,monospace;font-size:.9em;background:var(--page);padding:1px 5px;border-radius:4px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid)}th{color:var(--text-secondary);font-weight:600}
details{margin-top:8px}summary{cursor:pointer;color:var(--text-secondary);font-size:13px}
.chart{width:100%;height:auto;display:block;margin:6px 0}
.chart text{font-family:inherit}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.tick{fill:var(--text-secondary);font-size:11px;font-variant-numeric:tabular-nums}
.lab{fill:var(--text-primary);font-size:12px}.val{fill:var(--text-primary);font-size:12px;font-weight:600;font-variant-numeric:tabular-nums}
.cell{font-size:12px;font-weight:600}
.bar.s1{fill:var(--series-1)}.bar.s2{fill:var(--series-2)}
.hitbox{fill:transparent}.hit:hover .bar{opacity:.85}.hit:hover rect[rx="4"]{stroke:var(--text-primary);stroke-width:1.5}
.legend{display:flex;gap:16px;font-size:12px;color:var(--text-secondary);margin:4px 0}.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.caveat{font-size:12px;color:var(--text-secondary);margin:6px 0 0}
.flow .node rect{fill:var(--page);stroke:var(--axis);stroke-width:1.2}.flow .node.accent rect{stroke:var(--series-1);stroke-width:2}
.flow .nt{fill:var(--text-primary);font-size:14px;font-weight:650}.flow .ns{fill:var(--text-secondary);font-size:11px}
.flow .edge{fill:none;stroke:var(--text-secondary);stroke-width:1.5}.flow .dashed{stroke-dasharray:5 4}.flow .arrowhead{fill:var(--text-secondary)}
.flow .loop rect{fill:var(--surface-1);stroke:var(--series-1)}.flow .loop text{fill:var(--text-primary);font-size:10px}
#tip{position:fixed;pointer-events:none;background:var(--text-primary);color:var(--surface-1);font-size:12px;padding:6px 9px;border-radius:6px;opacity:0;transition:opacity .08s;max-width:340px;z-index:9}
.toggle{float:right;font:inherit;font-size:12px;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);border-radius:8px;padding:4px 10px;cursor:pointer}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('.hit').forEach(g=>{
  g.addEventListener('mousemove',e=>{tip.textContent=g.dataset.tip;tip.style.opacity=1;
    tip.style.left=Math.min(e.clientX+14,innerWidth-360)+'px';tip.style.top=(e.clientY+14)+'px'});
  g.addEventListener('mouseleave',()=>tip.style.opacity=0);});
document.getElementById('theme').addEventListener('click',()=>{const r=document.documentElement;
  const dark=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
  r.dataset.theme=dark?'light':'dark';});
"""

tiles = f"""
<div class="tiles">
  <div class="tile"><div class="k">Línea base · 5 tareas</div><div class="v">{pct(baseline['rate'])}</div><div class="d">{baseline['passed']}/{baseline['total']} · Haiku, agente original</div></div>
  <div class="tile"><div class="k">Final · 5 tareas</div><div class="v">{pct(final_det['rate'])}</div><div class="d">{final_det['passed']}/{final_det['total']} · mismo modelo</div></div>
  <div class="tile"><div class="k">Final · suite de 11 tareas</div><div class="v">{pct(final_full['rate'])}</div><div class="d">{final_full['passed']}/{final_full['total']} · con LLM-as-judge</div></div>
  {f'<div class="tile"><div class="k">¿Es el modelo? Opus 4.8</div><div class="v">{pct(opus["rate"])}</div><div class="d">agente original · {opus["passed"]}/{opus["total"]}</div></div>' if opus else ''}
</div>"""

doc = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Informe · Building an Eval (boutique)</title><style>{CSS}</style></head>
<body><div class="viz-root"><main>
<button class="toggle" id="theme" type="button">Claro / oscuro</button>
<h1>Building an Eval · agente <i>boutique</i></h1>
<p class="sub">Informe de los 6 pasos del ejercicio <code>day2/01_evals</code> y sus resultados. Datos: <code>eval_results/experimentos.jsonl</code>
({len(runs)} corridas medidas){f" y la ejecución final del notebook (<code>{nb_final['file']}</code>)" if nb_final else ""}.</p>
{tiles}

<h2>Los 6 pasos</h2>
{steps_html}
{judge_tbl}

<h2>Pendientes ejecutados</h2>
{pend_html}

<h2>Resultados</h2>
<div class="card">
  <h3>Tasa de aprobación por etapa · 5 tareas deterministas</h3>
  <div class="legend"><span><i class="sw" style="background:var(--series-1)"></i>Haiku 4.5</span><span><i class="sw" style="background:var(--series-2)"></i>Opus 4.8 (agente original)</span></div>
  {chart_det}
  <p class="caveat">Cada barra = ejecuciones aprobadas / (corridas × 5 tareas). Etapas acumulativas; M6 no forma parte de la versión final.</p>
</div>
<div class="card">
  <h3>Tasa de aprobación · suite completa de 11 tareas (deterministas + LLM-as-judge)</h3>
  {chart_full}
  <p class="caveat">Las 6 tareas con juez dependen de un LLM que también se equivoca (validación: {judge_ok}/{judge_n}); diferencias de 1 ejecución están dentro del ruido.</p>
</div>
<div class="card">
  <h3>Aprobaciones por tarea y etapa</h3>
  {chart_heat}
  <p class="caveat">Azul más oscuro = más ejecuciones aprobadas. Pasa el cursor por una celda para ver el detalle.</p>
  <details><summary>Ver como tabla</summary>{tbl_heat}</details>
</div>
<div class="card">
  <h3>Tokens por ejecución de tarea · 5 tareas deterministas</h3>
  <div class="legend"><span><i class="sw" style="background:var(--series-1)"></i>Haiku 4.5</span><span><i class="sw" style="background:var(--series-2)"></i>Opus 4.8</span></div>
  {chart_tok}
  <p class="caveat">Entrada + salida. Las mejoras duplican los tokens porque ahora el agente sí llama a las tools; con Haiku sigue costando mucho menos por token que Opus.</p>
</div>

<h2>Conclusiones y siguientes pasos</h2>
<div class="card"><ul>
<li><b>El problema estaba en lo que rodea al modelo:</b> las specs vacías y el prompt genérico, no Haiku. Describir bien una sola tool (M1) llevó la línea base de {pct(baseline['rate'])} a {pct(det[1]['rate'])}.</li>
<li><b>Un modelo más grande no lo compensa:</b> Opus 4.8 con el agente original se queda en {pct(opus['rate']) if opus else '—'}.</li>
<li><b>Cada regla nueva puede romper otra cosa:</b> la regla de alternativas de M5 hizo que el agente respondiera al «piano» con el precio de una chaqueta. Solo se vio porque existían tareas negativas.</li>
<li><b>El juez también hay que medirlo:</b> se validó con casos conocidos y falla en la aritmética. Aprobó dos recomendaciones que se pasaban del presupuesto, así que un 100 % anterior del notebook estaba inflado. Lo que se puede comprobar con código, se comprueba con código: la aritmética la lleva ahora <code>budget_grounded</code> y el juez solo valora lo que el código no puede (la coherencia).</li>
<li><b>Lo que queda:</b> <code>budget_100</code> es la única tarea que no pasa en todas las corridas (pass^k). Los fallos que quedan son una pregunta de aclaración en vez de recomendaciones y un falso negativo ocasional del criterio de coherencia del juez. Ya no hay errores de aritmética.</li>
</ul></div>

<h2>Todas las corridas</h2>
<div class="card">{tbl_runs}</div>
</main><div id="tip" role="tooltip"></div></div>
<script>{JS}</script></body></html>"""

OUT.write_text(doc, encoding="utf-8")
print(f"Informe generado: {OUT}")
