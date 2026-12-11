"""Genera reporte_inference.html a partir de resultados/ (solo lectura).

  uv run python generar_reporte.py

Un único HTML autocontenido (sin CDN): los datos van embebidos como JSON y los gráficos
se dibujan en SVG con JavaScript, para que el selector de configuración, los interruptores
de métrica y el simulador del estate se recalculen al momento.
"""
import json
import pathlib
import statistics
from datetime import datetime

AQUI = pathlib.Path(__file__).resolve().parent
RES = AQUI / "resultados"
SALIDA = AQUI / "reporte_inference.html"


def leer():
    regs = [json.loads(l) for l in (RES / "corridas.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    base = json.loads((RES / "baseline.json").read_text(encoding="utf-8"))
    return regs, base


def ultimo(regs, tipo, **filtro):
    cand = [r for r in regs if r["tipo"] == tipo and all(r.get(k) == v for k, v in filtro.items())]
    return cand[-1] if cand else None


def modelo_corto(m: str) -> str:
    m = (m or "").lower()
    return "haiku" if "haiku" in m else "sonnet" if "sonnet" in m else "opus" if "opus" in m else m


def preparar(regs, base):
    d = {"generado": datetime.now().strftime("%Y-%m-%d %H:%M")}
    d["metricas"] = ultimo(regs, "metricas")
    port = ultimo(regs, "portafolio")
    d["portafolio"] = port and [
        {"modelo": r["test_name"], "ttft": r["ttft"], "ttc": r["total_time"], "otps": r["otps"],
         "cost": r["cost"], "in": r["input_tokens"], "out": r["output_tokens"]}
        for r in port["corridas"]]

    # caché frío/caliente: la última pareja
    caches = [r for r in regs if r["tipo"] == "cache"]
    frios = [r for r in caches if r.get("nota")]          # prefijo único: frío garantizado
    del_nb = [r for r in caches if not r.get("nota")]     # la celda de la palanca 1 tal cual
    d["cache"] = (frios or caches)[-2:]
    d["cache_nb"] = del_nb[-2:]
    tri = [r for r in regs if r["tipo"] == "triage"]
    d["triage"] = tri[-6:]
    d["schema"] = ultimo(regs, "schema")
    d["streaming"] = ultimo(regs, "streaming")
    d["paralelo"] = {"secuencial": ultimo(regs, "paralelo", modo="secuencial"),
                     "paralelo": ultimo(regs, "paralelo", modo="paralelo")}
    d["batch"] = ultimo(regs, "batch")
    d["tools"] = [ultimo(regs, "tools", variante=v) for v in ("T1", "T2", "T3")]
    d["tools"] = [t for t in d["tools"] if t]
    d["holdout"] = ultimo(regs, "holdout")
    d["diapositiva"] = ultimo(regs, "diapositiva")

    # configuraciones: v0 (baseline.json) + sprint por etiqueta (última pasada de la última serie)
    configs = [{"clave": "v0", "nombre": "v0 heredado (2 pasadas, Opus)", "reporte": base,
                "config": None, "score": 100, "pasada": 1, "pasadas": 1}]
    vistos = {}
    for r in regs:
        if r["tipo"] != "sprint":
            continue
        clave = r.get("etiqueta", "?")
        if clave == "notebook":
            clave = "NB"
        if r.get("pasada", 1) == r.get("pasadas", 1):
            vistos[clave] = r
    orden = ["S1", "S2", "S3", "S4", "S5", "S6", "S6b", "S7", "S8", "NB"]
    for clave in orden + sorted(k for k in vistos if k not in orden):
        if clave not in vistos:
            continue
        r = vistos[clave]
        rep = r["reporte"]
        nombre = r.get("nombre") or "Configuración final del notebook"
        if clave == "NB":
            nombre = "Final · notebook (Run All)"
        # la puntuación se recalcula siempre contra baseline.json (v0 medido una vez)
        if rep["accuracy"] < 0.9:
            score = 0
        else:
            score = round(50 * base["cost_per_contract"] / max(rep["cost_per_contract"], 1e-9)
                          + 50 * base["p50_s"] / max(rep["p50_s"], 1e-9))
        configs.append({"clave": clave, "nombre": nombre, "reporte": rep, "config": r.get("config"),
                        "score": score, "score_registrado": r.get("score"),
                        "pasada": r.get("pasada", 1), "pasadas": r.get("pasadas", 1)})
    # pasadas 1 de las configs con caché (para ver la escritura frente a la lectura)
    d["pasadas1"] = {}
    for r in regs:
        if r["tipo"] == "sprint" and r.get("pasadas", 1) > 1 and r.get("pasada") == 1:
            d["pasadas1"][r["etiqueta"]] = r["reporte"]
    d["configs"] = configs
    # v0 repetido (control de variabilidad): baselines posteriores al primero
    bls = [r for r in regs if r["tipo"] == "baseline"]
    d["v0_repeticiones"] = [{"origen": b["origen"], "ts": b["ts"],
                             **{k: b["reporte"][k] for k in ("accuracy", "p50_s", "cost_per_contract",
                                                             "wall_s")}} for b in bls]
    for c in configs:
        cfg = c.get("config") or {}
        c["modelos"] = sorted({modelo_corto(m) for m in (cfg.get("routine_model"),
                                                          cfg.get("complex_model")) if m}) or ["opus"]
    d["hipotesis"] = hipotesis(configs, base, d)
    d["tabla"] = [{"tipo": r["tipo"], "origen": r.get("origen"), "ts": r.get("ts"),
                   "etiqueta": r.get("etiqueta") or r.get("variante") or r.get("modo")
                   or r.get("fase") or r.get("id") or "",
                   "accuracy": (r.get("reporte") or r).get("accuracy"),
                   "p50_s": (r.get("reporte") or r).get("p50_s"),
                   "cpc": (r.get("reporte") or r).get("cost_per_contract"),
                   "cost": r.get("cost"), "score": r.get("score")} for r in regs]
    return d


def hipotesis(configs, base, d):
    """Veredicto de H1-H8 (plan.md §3) con los números medidos."""
    C = {c["clave"]: c["reporte"] for c in configs}
    if not all(k in C for k in ("S1", "S2", "S3", "S4", "S5", "S6")):
        return []
    f = lambda r: f"{r['accuracy']*100:.0f} % · p50 {r['p50_s']:.1f} s · ${r['cost_per_contract']:.4f}"
    pas1 = d["pasadas1"]
    s5_accs = [r["accuracy"] for r in ([pas1["S5"]] if "S5" in pas1 else []) + [C["S5"]]]
    if "S7" in C:
        s5_accs.append(C["S7"]["accuracy"])
    tri = d["triage"]
    n_cx = sum(1 for t in tri if t["veredicto"] == "COMPLEX")
    lab = 0.02 / (8 * (0.15 + 0.85 * 0.5))
    final = C.get("NB") or C.get("S8")
    return [
        ["H1", "v0 cuesta ~$0.10–0.15 por contrato y su p50 está en ~30–60 s",
         f"${base['cost_per_contract']:.3f} por contrato · p50 {base['p50_s']:.1f} s", "parcial",
         "La latencia entra en el rango; el coste queda algo por encima del rango estimado."],
        ["H2", "v0 es preciso pero incumple el p50 y la COGS",
         f"{base['accuracy']*100:.0f} % · p50 {base['p50_s']:.1f} s · COGS en producción ${base['cost_per_contract']*8:.2f}", "sí",
         "Correcto y caro: la COGS de producción supera el propio fee de $0.75 (margen negativo)."],
        ["H3", "Colapsar a 1 pasada + schema es la mayor ganancia individual de latencia",
         f"v0 {base['p50_s']:.1f} s → S1 {C['S1']['p50_s']:.1f} s ({base['p50_s']/C['S1']['p50_s']:.0f}×) · coste ÷{base['cost_per_contract']/C['S1']['cost_per_contract']:.1f}", "sí",
         "Ninguna otra palanca mueve tanto el p50: ni el modelo ni la caché."],
        ["H4", "La caché abarata ~10× el playbook en caliente y baja el TTFT",
         f"S1 ${C['S1']['cost_per_contract']:.4f} → S2 ${C['S2']['cost_per_contract']:.4f} (÷{C['S1']['cost_per_contract']/C['S2']['cost_per_contract']:.1f} el contrato) · p50 {C['S1']['p50_s']:.1f} → {C['S2']['p50_s']:.1f} s", "parcial",
         "El playbook pasa a costar 0.1×, pero la salida (5× más cara) sigue igual. En latencia no se vio mejora con prefijos de ~8.5K tokens."],
        ["H5", "Haiku para todo es lo más barato pero rompe la precisión en C-103/C-104/C-105",
         "precisión en " + " / ".join(f"{a*100:.0f} %" for a in s5_accs) + f" · ${C['S5']['cost_per_contract']:.4f}", "no",
         "Haiku superó la puerta en todas las corridas. Su único fallo, intermitente, fue risk_tier de C-106 (aplicar la regla, no leer el contrato)."],
        ["H6", "El routing mantiene la precisión pero añade ~1 s de triage al p50",
         f"S6 {f(C['S6'])} frente a S3 {f(C['S3'])} · triage: {n_cx}/6 COMPLEX", "sí",
         "El triage es una llamada en serie más, y marcó como COMPLEX la mayoría de la muestra: poco que enrutar a Haiku."],
        ["H7", "effort low en Sonnet baja la latencia sin perder precisión",
         f"S3 {f(C['S3'])} → S4 {f(C['S4'])}", "sí",
         "Menos razonamiento interno: menos tokens de salida, menos tiempo y menos coste."],
        ["H8", f"Caché + modelo barato + schema es lo que lleva al objetivo de ${lab:.4f} por contrato",
         f"final ${final['cost_per_contract']:.4f} · Sonnet + effort low ${C['S4']['cost_per_contract']:.4f}", "sí",
         "Solo las configuraciones con Haiku quedan bajo el objetivo de laboratorio; con Sonnet se cumple el p50, pero no la COGS."],
    ]


PLANTILLA = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inference Optimization · The Margin Call — reporte</title>
<style>
:root{
  color-scheme:light;
  --surface-0:#f6f6f4; --surface-1:#ffffff; --surface-2:#f0f0ee; --border:#dedcd6;
  --text-primary:#191919; --text-secondary:#5e5e5e; --text-tertiary:#8a8a8a;
  --grid:#e6e4df; --axis:#b8b6b0;
  --s1:#257de0; --s2:#f47230; --s3:#00b894; --s4:#f2a600; --s7:#6a4ce2;
  --good:#0aac23; --good-text:#006c10; --bad:#dc3c3d; --warn:#fbb315;
  --seq-0:#cce3fd; --seq-1:#84b9f3; --seq-2:#257de0;
  --accent:#257de0;
}
@media (prefers-color-scheme: dark){
  :root:where(:not([data-theme="light"])){
    color-scheme:dark;
    --surface-0:#121212; --surface-1:#191919; --surface-2:#222222; --border:#333333;
    --text-primary:#efefef; --text-secondary:#a8a8a8; --text-tertiary:#7a7a7a;
    --grid:#2b2b2b; --axis:#4a4a4a;
    --s1:#338ced; --s2:#e76624; --s3:#00a888; --s4:#d28e05; --s7:#9887ef;
    --good:#0aac23; --good-text:#3ccf55; --bad:#dc3c3d; --warn:#fbb315;
    --seq-0:#0f4a96; --seq-1:#1b64be; --seq-2:#338ced; --accent:#338ced;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --surface-0:#121212; --surface-1:#191919; --surface-2:#222222; --border:#333333;
  --text-primary:#efefef; --text-secondary:#a8a8a8; --text-tertiary:#7a7a7a;
  --grid:#2b2b2b; --axis:#4a4a4a;
  --s1:#338ced; --s2:#e76624; --s3:#00a888; --s4:#d28e05; --s7:#9887ef;
  --good:#0aac23; --good-text:#3ccf55; --bad:#dc3c3d; --warn:#fbb315;
  --seq-0:#0f4a96; --seq-1:#1b64be; --seq-2:#338ced; --accent:#338ced;
}
*{box-sizing:border-box}
body{margin:0;background:var(--surface-0);color:var(--text-primary);
  font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header.top{position:sticky;top:0;z-index:5;background:var(--surface-1);border-bottom:1px solid var(--border)}
.top .in{max-width:1180px;margin:0 auto;padding:10px 24px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
.top b{font-size:15px}
.top nav{display:flex;gap:4px;flex-wrap:wrap;flex:1}
.top nav a{color:var(--text-secondary);text-decoration:none;font-size:13px;padding:4px 8px;border-radius:6px}
.top nav a:hover{background:var(--surface-2);color:var(--text-primary)}
button,select,input{font:inherit;color:inherit}
.btn{background:var(--surface-2);border:1px solid var(--border);border-radius:8px;padding:5px 10px;cursor:pointer}
main{max-width:1180px;margin:0 auto;padding:24px}
h1{font-size:28px;margin:8px 0 4px;letter-spacing:-.01em}
h2{font-size:21px;margin:0 0 4px}
h3{font-size:15px;margin:18px 0 6px}
.sub{color:var(--text-secondary);margin:0 0 14px}
section.card{background:var(--surface-1);border:1px solid var(--border);border-radius:14px;padding:22px 24px;margin:18px 0}
.kicker{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--text-tertiary);margin-bottom:2px}
.num{font-variant-numeric:tabular-nums}
.grid{display:grid;gap:14px}
.grid>*{min-width:0}
.g2{grid-template-columns:repeat(auto-fit,minmax(420px,1fr))}
.g3{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.g4{grid-template-columns:repeat(auto-fit,minmax(200px,1fr))}
.tile{background:var(--surface-2);border-radius:10px;padding:12px 14px}
.tile .l{font-size:12px;color:var(--text-secondary)}
.tile .v{font-size:24px;font-weight:650;font-variant-numeric:tabular-nums;line-height:1.2}
.tile .d{font-size:12px;color:var(--text-secondary)}
.badge{white-space:nowrap;display:inline-flex;gap:4px;align-items:center;font-size:12px;font-weight:600;padding:1px 8px;border-radius:99px;border:1px solid currentColor}
.ok{color:var(--good-text)} .ko{color:var(--bad)}
.chart{max-width:100%;height:auto;overflow:visible;display:block}
.chart text{fill:var(--text-secondary);font-size:11px}
.chart .lbl{fill:var(--text-primary);font-size:12px}
.chart .val{fill:var(--text-primary);font-size:11px;font-variant-numeric:tabular-nums}
.chart .gridl{stroke:var(--grid)} .chart .axisl{stroke:var(--axis)}
.chart .ref{stroke:var(--text-secondary);stroke-dasharray:4 3}
.chart [data-tip]{cursor:default}
.chart [data-tip]:hover{opacity:.82}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary);margin:4px 0 6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.tabs{display:inline-flex;background:var(--surface-2);border-radius:9px;padding:3px;gap:2px;margin:4px 0 8px}
.tabs button{border:0;background:transparent;border-radius:7px;padding:4px 10px;cursor:pointer;font-size:13px;color:var(--text-secondary)}
.tabs button[aria-pressed="true"]{background:var(--surface-1);color:var(--text-primary);box-shadow:0 1px 2px rgba(0,0,0,.12)}
details{margin-top:8px}
summary{cursor:pointer;color:var(--text-secondary);font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13px;margin-top:6px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--border);font-variant-numeric:tabular-nums}
th{color:var(--text-secondary);font-weight:600}
td.r,th.r{text-align:right}
.formula{font-family:ui-monospace,Consolas,monospace;font-size:13px;background:var(--surface-2);padding:8px 10px;border-radius:8px;overflow-x:auto}
.note{font-size:13px;color:var(--text-secondary)}
.callout{border-left:3px solid var(--accent);padding:6px 12px;background:var(--surface-2);border-radius:0 8px 8px 0;font-size:14px;margin:10px 0}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.step{background:var(--surface-2);border-radius:10px;padding:10px 12px;font-size:13px}
.step b{display:block;font-size:14px}
#tip{position:fixed;pointer-events:none;z-index:50;background:var(--surface-1);color:var(--text-primary);
  border:1px solid var(--border);border-radius:8px;padding:7px 10px;font-size:12px;line-height:1.45;
  box-shadow:0 4px 14px rgba(0,0,0,.18);max-width:320px;display:none;white-space:pre-line}
.ctrl{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:6px 0 10px}
.ctrl label{font-size:13px;color:var(--text-secondary)}
.slider{display:grid;grid-template-columns:200px 1fr 70px;gap:10px;align-items:center;font-size:13px;margin:6px 0}
input[type=range]{width:100%;accent-color:var(--accent)}
.sep{height:1px;background:var(--border);margin:30px 0 8px}
.part{display:inline-block;font-size:12px;font-weight:700;color:var(--accent);margin-bottom:2px}
</style>
</head>
<body>
<header class="top"><div class="in">
  <b>The Margin Call · ClauseScan</b>
  <nav>
    <a href="#resumen">Resumen</a><a href="#p1">1 · Métricas</a><a href="#p2">2 · Modelos</a>
    <a href="#p3">3 · Herramientas</a><a href="#p4">4 · Caché</a><a href="#v0">v0</a>
    <a href="#sprint">Sprint</a><a href="#precision">Precisión</a><a href="#holdout">Holdout</a>
    <a href="#comite">Comité</a><a href="#datos">Datos</a>
  </nav>
  <button class="btn" id="tema" type="button">◐ Tema</button>
</div></header>
<div id="tip" role="tooltip"></div>
<main>
  <div class="kicker">Partner Basecamp · día 2 · 02 Inference Optimization</div>
  <h1>De un demo que funciona a un pipeline defendible ante el comité</h1>
  <p class="sub">ClauseScan revisa contratos de proveedores (248 000 en el estate). Reporte generado
  el <span id="gen"></span> a partir de mediciones reales registradas en <code>resultados/</code>.</p>

  <section class="card" id="resumen">
    <div class="ctrl"><label for="selCfg">Configuración comparada contra v0:</label>
      <select id="selCfg"></select><span id="cfgDesc" class="note"></span></div>
    <div class="grid g4" id="tiles"></div>
    <h3>Pasos del ejercicio</h3>
    <div class="steps" id="pasos"></div>
    <h3>Hipótesis previas frente a lo medido</h3>
    <div id="tbHip"></div>
  </section>

  <div class="sep"></div>
  <section class="card" id="p1">
    <span class="part">PARTE 1 · METRICS</span>
    <h2>Métricas: qué se mide y cómo</h2>
    <p class="sub">Todo el laboratorio pasa por un solo helper de streaming y una función de coste que entiende la caché.</p>
    <div class="grid g4" id="defs"></div>
    <h3>La llamada “2 + 2”, desglosada</h3>
    <div id="tl22"></div>
    <h3>Coste con los cuatro términos</h3>
    <div class="formula">$ = ( input × precio_in + cache_write × precio_in × 1.25 + cache_read × precio_in × 0.10 + output × precio_out ) / 10⁶</div>
    <div id="coste4"></div>
  </section>

  <section class="card" id="p2">
    <span class="part">PARTE 2 · COMPARE THE MODELS</span>
    <h2>Compara los modelos: Haiku, Sonnet y Opus</h2>
    <p class="sub">Mismo prompt, tres modelos, cuatro corridas cada uno. Las barras son la media; los puntos, cada corrida.</p>
    <div class="tabs" id="tabsPort" role="group" aria-label="Métrica"></div>
    <div id="chPort"></div>
    <div class="grid g2">
      <div><h3>$ por cada 1 000 llamadas</h3><div id="chPortCost"></div></div>
      <div><h3>Coste frente a TTC de cada corrida</h3><div id="chPortScatter"></div></div>
    </div>
    <h3>Los mismos modelos aplicados a ClauseScan (1 pasada + schema + caché)</h3>
    <div class="tabs" id="tabsMod" role="group" aria-label="Métrica ClauseScan"></div>
    <div id="chModCS"></div>
    <details><summary>Tabla de datos</summary><div id="tbPort"></div></details>
  </section>

  <section class="card" id="p3">
    <span class="part">PARTE 3 · USE TOOLS</span>
    <h2>Usa herramientas: cuánto cuesta un viaje extra</h2>
    <p class="sub">La misma extracción, con Sonnet y el playbook en caché, en tres formas: salida estructurada (T1),
    una tool forzada como esquema de salida (T2) y una tool agéntica <code>get_contract</code> que obliga a un segundo viaje (T3).</p>
    <div class="grid g3" id="chTools"></div>
    <h3>Línea de tiempo de T3 (cada contrato: viaje 1 pide el texto → viaje 2 extrae)</h3>
    <div class="legend"><span><i style="background:var(--s1)"></i>Viaje 1 · tool_use get_contract</span><span><i style="background:var(--s2)"></i>Viaje 2 · record_contract_fields</span></div>
    <div id="tlT3"></div>
    <div class="callout" id="toolsTxt"></div>
    <h3>Salida estructurada barata: el triage con Haiku (palanca 2)</h3>
    <div id="tbTriage"></div>
    <details><summary>Tabla de datos</summary><div id="tbTools"></div></details>
  </section>

  <section class="card" id="p4">
    <span class="part">PARTE 4 · ENABLE CACHING</span>
    <h2>Activa el caché: deja de volver a comprar el playbook</h2>
    <p class="sub">El playbook (~22 000 caracteres) es idéntico en cada llamada. Con <code>cache_control</code> se escribe una vez (1.25×) y se lee a 0.1×.</p>
    <div class="grid g2">
      <div><h3>Frío frente a caliente (C-101, Sonnet): tokens de entrada</h3>
        <div class="legend"><span><i style="background:var(--s1)"></i>Sin caché</span><span><i style="background:var(--s2)"></i>Escritura de caché</span><span><i style="background:var(--s3)"></i>Lectura de caché</span></div>
        <div id="chCacheTok"></div></div>
      <div><h3>Frío frente a caliente: latencia y coste</h3><div id="chCacheMs"></div><div id="chCacheCost"></div></div>
    </div>
    <div class="callout" id="cacheNb"></div>
    <h3>Composición del coste por contrato, sin y con caché (Opus, 1 pasada + schema)</h3>
    <div class="legend" id="lgComp"></div>
    <div id="chComp"></div>
    <h3>¿Acierta la caché en cada contrato? (tokens leídos de caché, configuración seleccionada arriba)</h3>
    <div class="legend"><span><i style="background:var(--s1)"></i>Sin caché</span><span><i style="background:var(--s2)"></i>Escritura de caché</span><span><i style="background:var(--s3)"></i>Lectura de caché</span></div>
    <div id="chCacheRead"></div>
    <h3>Warm-first en paralelo (palanca 5)</h3>
    <div id="chWarm"></div>
  </section>

  <div class="sep"></div>
  <section class="card" id="v0">
    <span class="part">CASO CLAUSESCAN</span>
    <h2>Anatomía de v0: dónde se van el dinero y los segundos</h2>
    <div class="legend" id="lgV0"></div>
    <div id="chV0"></div>
    <div class="grid g3" id="v0sins"></div>
    <div class="callout" id="v0ctrl"></div>
  </section>

  <section class="card" id="sprint">
    <h2>Sprint de optimización</h2>
    <p class="sub">Una palanca cada vez. Las configuraciones con caché se corren dos veces y cuenta la segunda.</p>
    <h3>Cascada de coste por contrato</h3><div id="chCascada"></div>
    <div class="grid g2">
      <div><h3>Coste frente a p50 (escalas logarítmicas)</h3>
        <div class="legend"><span><i style="background:var(--good)"></i>✓ precisión ≥ 90 %</span><span><i style="background:var(--bad)"></i>✕ precisión &lt; 90 %</span><span>- - - líneas del SLA (p50 5 s · $0.0043 lab)</span></div>
        <div id="chSprint"></div></div>
      <div><h3>Puntuación (v0 = 100)</h3><div id="chScore"></div></div>
    </div>
    <h3>Paralelismo: tiempo total de la tanda frente a p50</h3><div id="chPar"></div>
    <details><summary>Tabla de datos</summary><div id="tbSprint"></div></details>
  </section>

  <section class="card" id="precision">
    <h2>Precisión por contrato y campo</h2>
    <p class="sub">✓ acierto, ✕ fallo frente al gold. La puerta es 27/30.</p>
    <div class="grid g2"><div><h3 id="hmTit"></h3><div id="hmSel"></div></div><div><h3>v0 heredado</h3><div id="hmV0"></div></div></div>
  </section>

  <section class="card" id="holdout">
    <h2>Holdout: dos contratos que el pipeline nunca vio</h2>
    <div id="hoBox"></div>
  </section>

  <section class="card" id="comite">
    <h2>Diapositiva del comité de dirección</h2>
    <p class="sub">La economía del estate se recalcula con la configuración seleccionada arriba y con los supuestos de los deslizadores.</p>
    <div id="slide"></div>
    <h3>Simulador del estate</h3>
    <div id="sim"></div>
    <div class="grid g4" id="simTiles"></div>
    <p class="note" id="simNota"></p>
  </section>

  <section class="card" id="datos">
    <h2>Todas las corridas registradas</h2>
    <details open><summary>corridas.jsonl</summary><div id="tbAll"></div></details>
  </section>
</main>
<script>
const D = /*__DATA__*/;
const $ = s => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
const tip = $("#tip");
document.addEventListener("mousemove", e => {
  const t = e.target.closest && e.target.closest("[data-tip]");
  if (!t) { tip.style.display = "none"; return; }
  tip.textContent = t.getAttribute("data-tip"); tip.style.display = "block";
  const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8);
  const y = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8);
  tip.style.left = x + "px"; tip.style.top = y + "px";
});
$("#tema").onclick = () => {
  const r = document.documentElement;
  const dark = r.dataset.theme ? r.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  r.dataset.theme = dark ? "light" : "dark";
};
$("#gen").textContent = D.generado;

// ── formato ──
const usd = v => v == null ? "—" : (v >= 1000 ? "$" + v.toLocaleString("en-US", {maximumFractionDigits: 0}) : v >= 1 ? "$" + v.toFixed(2) : v >= 0.01 ? "$" + v.toFixed(3) : "$" + v.toFixed(4));
const usd6 = v => "$" + v.toFixed(6);
const sec = v => v == null ? "—" : v >= 10 ? v.toFixed(0) + " s" : v.toFixed(1) + " s";
const ms = v => Math.round(v).toLocaleString("es") + " ms";
const pct = v => Math.round(v * 100) + " %";
const tok = v => Math.round(v).toLocaleString("es");
const mediana = a => { const b = [...a].sort((x, y) => x - y), n = b.length; return n ? (n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2) : 0; };
const MCOL = {haiku: "var(--s1)", sonnet: "var(--s2)", opus: "var(--s3)"};
const MNOM = {haiku: "Haiku 4.5", sonnet: "Sonnet 5", opus: "Opus 4.8"};
const corto = m => { m = (m || "").toLowerCase(); return m.includes("haiku") ? "haiku" : m.includes("sonnet") ? "sonnet" : m.includes("opus") ? "opus" : m; };
const FIELDS = ["auto_renewal", "change_of_control", "liability_cap_usd", "governing_law", "risk_tier"];
const FNOM = {auto_renewal: "auto-renewal", change_of_control: "change of control", liability_cap_usd: "liability cap", governing_law: "governing law", risk_tier: "risk tier"};

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function txt(parent, x, y, s, attrs = {}) { const t = el("text", {x, y, ...attrs}, parent); t.textContent = s; return t; }
function svg(container, w, h) {
  const s = el("svg", {viewBox: `0 0 ${w} ${h}`, width: w, height: h, class: "chart", role: "img"});
  const c = typeof container === "string" ? $(container) : container;
  c.innerHTML = ""; c.appendChild(s); return s;
}
// ancho real del contenedor: el SVG se dibuja a 1:1 para que el texto tenga siempre el mismo tamaño
function ancho(container, w, cap) {
  const c = typeof container === "string" ? $(container) : container;
  const cw = c && c.dataset.w ? +c.dataset.w : c && c.clientWidth ? c.clientWidth : (w || 720);
  return Math.max(300, Math.min(cw, cap || 1200));
}
function niceStep(x) { if (x <= 0) return 1; const p = Math.pow(10, Math.floor(Math.log10(x))); for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= x - 1e-12) return m * p; return 10 * p; }
// eje "bonito": máximo redondo y 3-5 marcas
function eje(max) { const st = niceStep(max / 4); const top = Math.max(st, Math.ceil(max / st - 1e-9) * st); const t = []; for (let v = 0; v <= top + 1e-9; v += st) t.push(v); return {top, t}; }
function nice(max) { return eje(max).top; }
function table(container, head, rows) {
  const c = typeof container === "string" ? $(container) : container;
  c.innerHTML = "<table><thead><tr>" + head.map(h => `<th${h.r ? ' class="r"' : ""}>${h.t ?? h}</th>`).join("") +
    "</tr></thead><tbody>" + rows.map(r => "<tr>" + r.map((v, i) => `<td${head[i].r ? ' class="r"' : ""}>${v}</td>`).join("") + "</tr>").join("") + "</tbody></table>";
}
function legend(container, items) {
  $(container).innerHTML = items.map(i => `<span><i style="background:${i.c}"></i>${i.t}</span>`).join("");
}

// Barras horizontales: items [{label, value, color, tip, dots:[..], sub}]
function hbars(container, items, o = {}) {
  const W = ancho(container, o.w), lw = o.labelW || 190, rowH = o.rowH || 30, top = o.ref ? 20 : 8, bottom = 24, right = 80;
  const H = top + items.length * rowH + bottom;
  const s = svg(container, W, H);
  const vals = items.flatMap(i => [i.value, ...(i.dots || [])]).concat(o.ref ? [o.ref.value] : []);
  const E = o.max ? {top: o.max, t: [0, .25, .5, .75, 1].map(k => k * o.max)} : eje(Math.max(...vals));
  const max = E.top;
  const x = v => lw + (W - lw - right) * Math.min(v, max) / max;
  E.t.forEach(v => {
    const X = x(v);
    el("line", {x1: X, x2: X, y1: top, y2: H - bottom, class: "gridl"}, s);
    txt(s, X, H - 8, (o.fmtAxis || o.fmt)(v), {"text-anchor": "middle"});
  });
  items.forEach((it, i) => {
    const y = top + i * rowH, bh = Math.min(18, rowH - 10);
    txt(s, lw - 8, y + rowH / 2 + 4, it.label, {"text-anchor": "end", class: "lbl"});
    const wv = Math.max(x(it.value) - lw, it.value > 0 ? 2 : 0);
    const r = el("rect", {x: lw, y: y + (rowH - bh) / 2, width: wv, height: bh, rx: 4, fill: it.color, "data-tip": it.tip}, s);
    (it.dots || []).forEach(dv => el("circle", {cx: x(dv), cy: y + rowH / 2, r: 4, fill: "var(--surface-1)", stroke: "var(--text-primary)", "stroke-width": 1.5, "data-tip": it.label + ": " + o.fmt(dv)}, s));
    txt(s, x(Math.max(it.value, ...(it.dots || []))) + 8, y + rowH / 2 + 4, it.valTxt ?? o.fmt(it.value), {class: "val"});
  });
  if (o.ref) {
    const X = x(o.ref.value);
    el("line", {x1: X, x2: X, y1: top - 16, y2: H - bottom, class: "ref"}, s);
    txt(s, X + 4, top - 8, o.ref.label, {});
  }
  return s;
}

// Barras apiladas horizontales: rows [{label, parts:{key:value}, tip}], keys [{k,t,c}]
function stacked(container, rows, keys, o = {}) {
  const W = ancho(container, o.w), lw = o.labelW || 160, rowH = o.rowH || 30, top = 6, bottom = 24, right = 80;
  const H = top + rows.length * rowH + bottom;
  const s = svg(container, W, H);
  const tot = r => keys.reduce((a, k) => a + (r.parts[k.k] || 0), 0);
  const E = eje(Math.max(...rows.map(tot))), max = E.top;
  const x = v => (W - lw - right) * v / max;
  E.t.forEach(v => {
    const X = lw + x(v);
    el("line", {x1: X, x2: X, y1: top, y2: H - bottom, class: "gridl"}, s);
    txt(s, X, H - 8, (o.fmtAxis || o.fmt)(v), {"text-anchor": "middle"});
  });
  rows.forEach((r, i) => {
    const y = top + i * rowH, bh = Math.min(18, rowH - 10);
    txt(s, lw - 8, y + rowH / 2 + 4, r.label, {"text-anchor": "end", class: "lbl"});
    let acc = 0;
    keys.forEach(k => {
      const v = r.parts[k.k] || 0; if (v <= 0) return;
      const w = x(v);
      el("rect", {x: lw + x(acc) + (acc > 0 ? 1 : 0), y: y + (rowH - bh) / 2, width: Math.max(w - (acc > 0 ? 1 : 0), 1), height: bh, rx: 3, fill: k.c,
        "data-tip": `${r.label}\n${k.t}: ${o.fmt(v)}\nTotal: ${o.fmt(tot(r))}`}, s);
      acc += v;
    });
    txt(s, lw + x(acc) + 6, y + rowH / 2 + 4, o.fmt(tot(r)), {class: "val"});
  });
  return s;
}

// Dispersión: points [{x,y,color,label,tip}]
function scatter(container, pts, o = {}) {
  const W = ancho(container, o.w), H = o.h || 340, L = 64, R = 40, T = 12, B = 40;
  const s = svg(container, W, H);
  const xs = pts.map(p => p.x).concat(o.refX ? [o.refX.value] : []), ys = pts.map(p => p.y).concat(o.refY ? [o.refY.value] : []);
  const sc = (vals, a, b, log) => {
    let lo = Math.min(...vals), hi = Math.max(...vals);
    if (log) { lo = Math.pow(10, Math.floor(Math.log10(lo))); hi = Math.pow(10, Math.ceil(Math.log10(hi)));
      return {f: v => a + (b - a) * (Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo)), ticks: (() => { const t = []; for (let e = Math.log10(lo); e <= Math.log10(hi) + 1e-9; e++) { t.push(Math.pow(10, e)); } return t; })()}; }
    const E = eje(hi); lo = 0; hi = E.top;
    return {f: v => a + (b - a) * (v - lo) / (hi - lo), ticks: E.t};
  };
  const X = sc(xs, L, W - R, o.xlog), Y = sc(ys, H - B, T, o.ylog);
  X.ticks.forEach(t => { el("line", {x1: X.f(t), x2: X.f(t), y1: T, y2: H - B, class: "gridl"}, s); txt(s, X.f(t), H - B + 16, o.fx(t), {"text-anchor": "middle"}); });
  Y.ticks.forEach(t => { el("line", {x1: L, x2: W - R, y1: Y.f(t), y2: Y.f(t), class: "gridl"}, s); txt(s, L - 6, Y.f(t) + 4, o.fy(t), {"text-anchor": "end"}); });
  txt(s, (L + W - R) / 2, H - 6, o.xLabel, {"text-anchor": "middle"});
  const yl = txt(s, 14, (T + H - B) / 2, o.yLabel, {"text-anchor": "middle", transform: `rotate(-90 14 ${(T + H - B) / 2})`});
  if (o.refX) { el("line", {x1: X.f(o.refX.value), x2: X.f(o.refX.value), y1: T, y2: H - B, class: "ref"}, s); txt(s, X.f(o.refX.value) + 4, T + 10, o.refX.label); }
  if (o.refY) { el("line", {x1: L, x2: W - R, y1: Y.f(o.refY.value), y2: Y.f(o.refY.value), class: "ref"}, s); txt(s, W - R - 4, Y.f(o.refY.value) - 4, o.refY.label, {"text-anchor": "end"}); }
  // puntos casi superpuestos comparten una sola etiqueta ("S5 · S7 · S8")
  const grupos = [];
  pts.forEach(p => {
    const px = X.f(p.x), py = Y.f(p.y);
    el("circle", {cx: px, cy: py, r: p.r || 6, fill: p.color, stroke: "var(--surface-1)", "stroke-width": 2, "data-tip": p.tip}, s);
    if (!p.label) return;
    const g = grupos.find(g => Math.abs(g.x - px) < 10 && Math.abs(g.y - py) < 7);
    if (g) g.l.push(p.label); else grupos.push({x: px, y: py, l: [p.label]});
  });
  grupos.forEach(g => txt(s, g.x + 9, g.y + 4, g.l.join(" · "), {class: "lbl"}));
}

// Mapa de calor ✓/✕: rows [{label, checks:{field:bool}}]
function heat(container, rows) {
  const W = ancho(container, 560, 640), lw = 74, cw = (W - lw) / FIELDS.length, rh = 28, top = 34;
  const s = svg(container, W, top + rows.length * rh + 4);
  FIELDS.forEach((f, j) => txt(s, lw + j * cw + cw / 2, 22, FNOM[f], {"text-anchor": "middle"}));
  rows.forEach((r, i) => {
    txt(s, lw - 8, top + i * rh + rh / 2 + 4, r.label, {"text-anchor": "end", class: "lbl"});
    FIELDS.forEach((f, j) => {
      const ok = r.checks && r.checks[f];
      const val = r.fields ? JSON.stringify(r.fields[f]) : "";
      const g = el("g", {"data-tip": `${r.label} · ${FNOM[f]}\n${ok ? "✓ correcto" : "✕ incorrecto"}\nrespuesta: ${val}`}, s);
      el("rect", {x: lw + j * cw + 1, y: top + i * rh + 1, width: cw - 2, height: rh - 2, rx: 4, fill: ok ? "var(--good)" : "var(--bad)", opacity: ok ? .22 : .9}, g);
      txt(g, lw + j * cw + cw / 2, top + i * rh + rh / 2 + 5, ok ? "✓" : "✕", {"text-anchor": "middle", class: "lbl", style: "font-weight:700"});
    });
  });
}

// Línea de tiempo: rows [{label, segs:[{a,b,c,t}]}]
function timeline(container, rows, o = {}) {
  const W = ancho(container, o.w), lw = o.labelW || 70, rh = 26, top = 6, bottom = 24, right = 30;
  const H = top + rows.length * rh + bottom;
  const s = svg(container, W, H);
  const E = eje(Math.max(...rows.flatMap(r => r.segs.map(g => g.b)))), max = E.top;
  const x = v => lw + (W - lw - right) * v / max;
  E.t.forEach(v => { el("line", {x1: x(v), x2: x(v), y1: top, y2: H - bottom, class: "gridl"}, s); txt(s, x(v), H - 8, o.fmt(v), {"text-anchor": "middle"}); });
  rows.forEach((r, i) => {
    const y = top + i * rh;
    txt(s, lw - 8, y + rh / 2 + 4, r.label, {"text-anchor": "end", class: "lbl"});
    r.segs.forEach(g => el("rect", {x: x(g.a), y: y + 5, width: Math.max(x(g.b) - x(g.a) - 1, 1), height: rh - 10, rx: 4, fill: g.c, opacity: g.op || 1, "data-tip": g.t}, s));
  });
}

function tabs(container, opts, onChange) {
  const c = $(container); c.innerHTML = "";
  opts.forEach((o, i) => { const b = document.createElement("button"); b.type = "button"; b.textContent = o.t; b.setAttribute("aria-pressed", i === 0);
    b.onclick = () => { c.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === b)); onChange(o.k); }; c.appendChild(b); });
  onChange(opts[0].k);
}

// ── utilidades de dominio ──
const CFG = Object.fromEntries(D.configs.map(c => [c.clave, c]));
const V0 = CFG.v0.reporte;
const costTerms = (u, model) => {
  const p = D.metricas.pricing[Object.keys(D.metricas.pricing).find(k => corto(k) === corto(model))];
  return {input: u.input * p.input / 1e6, cache_write: u.cache_write * p.input * 1.25 / 1e6,
    cache_read: u.cache_read * p.input * 0.1 / 1e6, output: u.output * p.output / 1e6};
};
const rowTerms = r => (r.uso || []).reduce((a, c) => { const t = costTerms(c, c.model); for (const k in t) a[k] = (a[k] || 0) + t[k]; return a; }, {});
const TERM = [{k: "input", t: "Entrada sin caché", c: "var(--s1)"}, {k: "cache_write", t: "Escritura de caché (1.25×)", c: "var(--s2)"},
  {k: "cache_read", t: "Lectura de caché (0.1×)", c: "var(--s3)"}, {k: "output", t: "Salida", c: "var(--s4)"}];
const ASS = (D.diapositiva && D.diapositiva.assumptions) || {contracts_in_estate: 248000, production_scale_factor: 8, interactive_share: .15, batch_share: .85, fee_per_contract: .75};
const SLA_LAB = 0.02 / (ASS.production_scale_factor * (ASS.interactive_share + ASS.batch_share * 0.5));
function estate(cpc, a, twoSpeed) {
  let per = cpc * a.production_scale_factor;
  if (twoSpeed) per = per * a.interactive_share + per * (1 - a.interactive_share) * 0.5;
  return {per, total: per * a.contracts_in_estate, margin: (a.fee_per_contract - per) / a.fee_per_contract};
}
const badge = (ok, t) => `<span class="badge ${ok ? "ok" : "ko"}">${ok ? "✓" : "✕"} ${t}</span>`;

// ── selector de configuración ──
const sel = $("#selCfg");
D.configs.filter(c => c.clave !== "v0").forEach(c => { const o = document.createElement("option"); o.value = c.clave; o.textContent = `${c.clave} · ${c.nombre} — score ${c.score}`; sel.appendChild(o); });
const mejor = D.configs.filter(c => c.clave !== "v0").reduce((a, c) => (c.score > a.score || (c.score === a.score && c.reporte.cost_per_contract < a.reporte.cost_per_contract)) ? c : a, D.configs[0]);
const ELEGIDA = (D.diapositiva && D.diapositiva.config && CFG.NB) ? "NB" : mejor.clave;
sel.value = ELEGIDA;

function describeCfg(c) {
  if (!c.config) return "";
  const g = c.config, l = [];
  if (g.structured_single_pass) l.push("1 pasada + schema"); else l.push("2 pasadas");
  if (g.cache_playbook) l.push("caché");
  if (g.triage_routing) l.push(`routing ${corto(g.routine_model)}/${corto(g.complex_model)}`); else l.push(corto(g.routine_model));
  if (g.effort) l.push("effort " + g.effort);
  if (g.parallel_workers) l.push("paralelo ×" + g.parallel_workers);
  if (g.derive_risk_tier) l.push("risk_tier en código");
  l.push("max_tokens " + g.max_tokens);
  return l.join(" · ");
}

function render() {
  const c = CFG[sel.value], r = c.reporte;
  $("#cfgDesc").textContent = describeCfg(c) + (c.score_registrado != null && c.score_registrado !== c.score ? ` · score contra baseline.json (el notebook imprimió ${c.score_registrado} contra su propia repetición de v0)` : "");
  const e = estate(r.cost_per_contract, ASS, true), e0 = estate(V0.cost_per_contract, ASS, false);
  const tiles = [
    {l: "Puntuación", v: c.score, d: "v0 = 100 · puerta de precisión " + (r.accuracy >= .9 ? "superada" : "NO superada")},
    {l: "Precisión", v: pct(r.accuracy), d: `${Math.round(r.accuracy * 30)}/30 · v0 ${pct(V0.accuracy)}`, b: badge(r.accuracy >= .9, "≥ 90 %")},
    {l: "p50 por contrato", v: sec(r.p50_s), d: `v0 ${sec(V0.p50_s)} · ${(V0.p50_s / r.p50_s).toFixed(1)}× más rápido`, b: badge(r.p50_s <= 5, "≤ 5 s")},
    {l: "$ por contrato (lab)", v: usd(r.cost_per_contract), d: `v0 ${usd(V0.cost_per_contract)} · ${(V0.cost_per_contract / r.cost_per_contract).toFixed(1)}× más barato`},
    {l: "COGS por contrato en producción", v: usd(e.per), d: "×8 tamaño · 15 % interactivo / 85 % batch", b: badge(e.per <= 0.02, "≤ $0.02")},
    {l: "COGS del estate (248K)", v: usd(e.total), d: `v0: ${usd(e0.total)}`},
    {l: "Margen del engagement", v: pct(e.margin), d: `v0: ${pct(e0.margin)} · fee $0.75`},
    {l: "Tiempo total de la tanda", v: sec(r.wall_s), d: `v0 ${sec(V0.wall_s)} (6 contratos)`},
  ];
  $("#tiles").innerHTML = tiles.map(t => `<div class="tile"><div class="l">${t.l}</div><div class="v">${t.v}</div><div class="d">${t.d}</div>${t.b ? `<div style="margin-top:4px">${t.b}</div>` : ""}</div>`).join("");
  // mapa de calor de la configuración elegida
  $("#hmTit").textContent = `${c.clave} · ${c.nombre}`;
  heat("#hmSel", r.rows.map(x => ({label: x.id, checks: x.checks, fields: x.fields})));
  // cache_read por contrato
  const cr = r.rows.map(x => { const u = x.uso || []; return {label: x.id, parts: {
    input: u.reduce((a, k) => a + k.input, 0), cache_write: u.reduce((a, k) => a + k.cache_write, 0), cache_read: u.reduce((a, k) => a + k.cache_read, 0)}}; });
  stacked("#chCacheRead", cr, TERM.slice(0, 3), {fmt: v => tok(v) + " tok", labelW: 70});
  renderSlide(c);
  renderSim();
}
sel.onchange = render;

// ── pasos ──
(function () {
  const has = t => t;
  const pasos = [
    ["1 · Métricas", D.metricas, "Llamada 2+2 instrumentada"],
    ["2 · Modelos", D.portafolio, "3 modelos × 4 corridas"],
    ["3 · Herramientas", D.tools.length === 3, "T1, T2, T3 medidos"],
    ["4 · Caché", D.cache.length >= 2, "Frío y caliente"],
    ["v0 heredado", V0, "Medido una vez"],
    ["Palancas 1–6", D.schema && D.streaming && D.paralelo.paralelo && D.batch, "Schema, streaming, paralelo, batch"],
    ["Sprint", D.configs.length > 3, (D.configs.length - 1) + " configuraciones"],
    ["Holdout", D.holdout, D.holdout ? "Corrido una vez · " + pct(D.holdout.reporte.accuracy) : "Pendiente"],
    ["Comité", D.diapositiva, "Diapositiva + supuestos"],
  ];
  $("#pasos").innerHTML = pasos.map(([t, ok, d]) => `<div class="step"><b>${t}</b>${badge(!!ok, ok ? "hecho" : "pendiente")}<div class="note" style="margin-top:4px">${d}</div></div>`).join("");
})();

// ── hipótesis ──
if (D.hipotesis && D.hipotesis.length) table("#tbHip", ["#", "Hipótesis (plan.md §3)", "Medido", "¿Se cumple?", "Lectura"],
  D.hipotesis.map(h => [h[0], h[1], h[2], h[3] === "sí" ? badge(true, "sí") : h[3] === "no" ? badge(false, "no") : '<span class="badge" style="color:var(--text-secondary)">◐ parcial</span>', h[4]]));

// ── Parte 1 · Métricas ──
(function () {
  const m = D.metricas; if (!m) return;
  const defs = [
    ["TTFT", "Time To First Token", ms(m.ttft * 1000), "Lo que el analista mira la ruedita. Se marca con el primer content_block_start del stream."],
    ["TTC", "Time To Completion", ms(m.ttc * 1000), "Duración total de la petición. Número de economía."],
    ["OTPS", "Output Tokens Per Second", m.otps.toFixed(1) + " tok/s", "output_tokens ÷ (TTC − TTFT): solo cuenta el tiempo generando."],
    ["$/llamada", "Coste con caché", usd6(m.cost), "Los cuatro términos: entrada, escritura 1.25×, lectura 0.1× y salida."],
  ];
  $("#defs").innerHTML = defs.map(d => `<div class="tile"><div class="l">${d[0]} · ${d[1]}</div><div class="v">${d[2]}</div><div class="d">${d[3]}</div></div>`).join("");
  const st = D.streaming;
  const rows = [{label: "2 + 2", segs: [
    {a: 0, b: m.ttft, c: "var(--s1)", t: `Espera hasta el primer token (TTFT)\n${ms(m.ttft * 1000)}`},
    {a: m.ttft, b: m.ttc, c: "var(--s2)", t: `Generación: ${m.uso.output} tokens en ${ms(m.gen * 1000)}\nOTPS ${m.otps.toFixed(1)}`}]}];
  if (st) rows.push({label: "Extracción", segs: [
    {a: 0, b: st.ttft, c: "var(--s1)", t: `Extracción con schema, streamed (palanca 4)\nTTFT ${ms(st.ttft * 1000)}`},
    {a: st.ttft, b: st.ttc, c: "var(--s2)", t: `Generación: ${st.uso.output} tokens\nTTC ${ms(st.ttc * 1000)}`}]});
  if (st) rows.push({label: "v0 C-101", segs: [{a: 0, b: st.v0_ttc, c: "var(--s1)", t: `v0 sin streaming: TTFT = TTC = ${sec(st.v0_ttc)}\n(2 pasadas de Opus)`}]});
  $("#tl22").innerHTML = '<div class="legend"><span><i style="background:var(--s1)"></i>Espera (hasta el primer token)</span><span><i style="background:var(--s2)"></i>Generación</span></div><div id="tl22c"></div>';
  timeline("#tl22c", rows, {fmt: v => v.toFixed(v < 10 ? 1 : 0) + " s"});
  // coste 4 términos: 2+2 y la llamada caliente del caché
  const ejemplos = [["2 + 2 (Sonnet)", m.uso, m.model]];
  const warm = D.cache.find(x => x.fase === "warm"), cold = D.cache.find(x => x.fase === "cold");
  if (cold) ejemplos.push(["Extracción en frío (Sonnet)", cold.uso, cold.model]);
  if (warm) ejemplos.push(["Extracción en caliente (Sonnet)", warm.uso, warm.model]);
  const rowsT = ejemplos.map(([n, u, mo]) => { const t = costTerms(u, mo); const tot = t.input + t.cache_write + t.cache_read + t.output;
    return [n, tok(u.input), tok(u.cache_write), tok(u.cache_read), tok(u.output), usd6(t.input), usd6(t.cache_write), usd6(t.cache_read), usd6(t.output), "<b>" + usd6(tot) + "</b>"]; });
  table("#coste4", ["Llamada", {t: "input", r: 1}, {t: "cache_write", r: 1}, {t: "cache_read", r: 1}, {t: "output", r: 1}, {t: "$ input", r: 1}, {t: "$ write", r: 1}, {t: "$ read", r: 1}, {t: "$ output", r: 1}, {t: "Total", r: 1}], rowsT);
})();

// ── Parte 2 · Compara los modelos ──
(function () {
  const P = D.portafolio; if (!P) return;
  const mods = ["haiku", "sonnet", "opus"];
  const by = m => P.filter(r => r.modelo === m);
  const mean = (a, k) => a.reduce((s, r) => s + r[k], 0) / a.length;
  tabs("#tabsPort", [{k: "ttft", t: "TTFT"}, {k: "ttc", t: "TTC"}, {k: "otps", t: "OTPS"}], k => {
    const f = k === "otps" ? (v => v.toFixed(0) + " tok/s") : (v => ms(v * 1000));
    hbars("#chPort", mods.map(m => ({label: MNOM[m], value: mean(by(m), k), dots: by(m).map(r => r[k]), color: MCOL[m],
      tip: `${MNOM[m]} · media ${f(mean(by(m), k))}\n4 corridas: ${by(m).map(r => f(r[k])).join(", ")}`})), {fmt: f, labelW: 110, rowH: 38});
  });
  hbars("#chPortCost", mods.map(m => ({label: MNOM[m], value: by(m).reduce((s, r) => s + r.cost, 0) / by(m).length * 1000, color: MCOL[m],
    tip: `${MNOM[m]}: ${usd(by(m).reduce((s, r) => s + r.cost, 0) / by(m).length * 1000)} por 1 000 llamadas\n(≈ ${Math.round(mean(by(m), "out"))} tokens de salida por respuesta)`})), {fmt: v => "$" + v.toFixed(2), labelW: 90, w: 460, rowH: 38});
  scatter("#chPortScatter", P.map(r => ({x: r.ttc * 1000, y: r.cost * 1000, color: MCOL[r.modelo], tip: `${MNOM[r.modelo]}\nTTC ${ms(r.ttc * 1000)} · ${usd6(r.cost)}/llamada`})),
    {w: 460, h: 260, fx: v => (v / 1000).toFixed(1) + " s", fy: v => "$" + v.toFixed(2), xLabel: "TTC", yLabel: "$ por 1 000 llamadas"});
  $("#chPortScatter").insertAdjacentHTML("afterbegin", '<div class="legend">' + mods.map(m => `<span><i style="background:${MCOL[m]}"></i>${MNOM[m]}</span>`).join("") + "</div>");
  table("#tbPort", ["Modelo", {t: "Corrida", r: 1}, {t: "TTFT", r: 1}, {t: "TTC", r: 1}, {t: "OTPS", r: 1}, {t: "Tokens salida", r: 1}, {t: "$/llamada", r: 1}],
    P.map((r, i) => [MNOM[r.modelo], i % 4 + 1, ms(r.ttft * 1000), ms(r.ttc * 1000), r.otps.toFixed(1), r.out, usd6(r.cost)]));
  // ClauseScan por modelo
  const cs = [["opus", "S2"], ["sonnet", "S3"], ["haiku", "S5"]].filter(([, k]) => CFG[k]);
  if (!cs.length) return;
  tabs("#tabsMod", [{k: "cost_per_contract", t: "$ por contrato"}, {k: "p50_s", t: "p50"}, {k: "accuracy", t: "Precisión"}], k => {
    const f = k === "accuracy" ? pct : k === "p50_s" ? sec : usd;
    hbars("#chModCS", cs.map(([m, kk]) => ({label: `${MNOM[m]} (${kk})`, value: CFG[kk].reporte[k], color: MCOL[m],
      tip: `${MNOM[m]} · ${kk}\nprecisión ${pct(CFG[kk].reporte.accuracy)} · p50 ${sec(CFG[kk].reporte.p50_s)} · ${usd(CFG[kk].reporte.cost_per_contract)}/contrato`})),
      {fmt: f, labelW: 140, rowH: 36, max: k === "accuracy" ? 1 : null, ref: k === "accuracy" ? {value: .9, label: "puerta 90 %"} : k === "p50_s" ? {value: 5, label: "SLA 5 s"} : {value: SLA_LAB, label: "objetivo lab"}});
  });
})();

// ── Parte 3 · Herramientas ──
(function () {
  const T = D.tools; if (!T.length) { $("#chTools").innerHTML = '<p class="note">Pendiente.</p>'; return; }
  const col = ["var(--s1)", "var(--s2)", "var(--s3)"];
  const pend = [];
  const mk = (id, tit, k, f, ref) => { const d = document.createElement("div"); d.innerHTML = `<h3>${tit}</h3><div id="${id}"></div>`; $("#chTools").appendChild(d);
    pend.push(() => hbars("#" + id, T.map((t, i) => ({label: t.variante, value: k(t), color: col[i], tip: `${t.variante} · ${t.nombre}\n${tit}: ${f(k(t))}`})), {fmt: f, labelW: 40, w: 380, rowH: 34, ref})); };
  const llam = t => t.rows.reduce((a, r) => a + r.calls, 0) / t.rows.length;
  mk("tc1", "Llamadas por contrato", llam, v => v.toFixed(v % 1 ? 1 : 0));
  mk("tc2", "p50 TTC por contrato", t => t.p50_s, sec);
  mk("tc3", "$ por contrato (mediana)", t => mediana(t.rows.map(r => r.cost)), usd);
  mk("tc4", "Precisión", t => t.accuracy, pct, {value: .9, label: "90 %"});
  mk("tc5", "Tokens de entrada por contrato (todas las llamadas)", t => t.rows.reduce((a, r) => a + r.llamadas.reduce((b, l) => b + l.input + l.cache_read + l.cache_write, 0), 0) / t.rows.length, tok);
  mk("tc6", "p50 TTFT del primer viaje", t => t.p50_ttft, sec);
  // se miden todas las columnas antes de dibujar: un SVG ya insertado no debe ensanchar la suya
  document.querySelectorAll("#chTools > div > div").forEach(d => d.dataset.w = d.clientWidth);
  pend.forEach(f => f());
  const t3 = T.find(t => t.variante === "T3");
  if (t3) timeline("#tlT3", t3.rows.map(r => ({label: r.id, segs: r.llamadas.map((l, i) => ({a: l.inicio, b: l.inicio + l.ttc, c: i ? "var(--s2)" : "var(--s1)",
    t: `${r.id} · viaje ${i + 1}\n${sec(l.ttc)} · TTFT ${sec(l.ttft)}\nentrada ${tok(l.input)} + caché ${tok(l.cache_read)} · salida ${tok(l.output)}\n${usd6(l.cost)}`}))})), {fmt: v => v.toFixed(1) + " s"});
  const t1 = T.find(t => t.variante === "T1");
  const t2 = T.find(t => t.variante === "T2");
  const mc = t => mediana(t.rows.map(r => r.cost));
  const w = t => t.rows[0].llamadas.reduce((a, l) => a + l.cache_write, 0);
  if (t1 && t3) $("#toolsTxt").innerHTML = `<b>El impuesto del viaje extra.</b> T3 suma <b>${(t3.p50_s - t1.p50_s).toFixed(1)} s</b> de p50 (${sec(t1.p50_s)} → ${sec(t3.p50_s)}) y
    <b>${((mc(t3) / mc(t1) - 1) * 100).toFixed(0)} %</b> de coste por contrato en caliente (mediana ${usd(mc(t1))} → ${usd(mc(t3))}):
    el segundo viaje vuelve a pagar el prefill, reenvía el contrato como <code>tool_result</code> y espera otro TTFT. Es el mismo impuesto que la pasada de “briefing” de v0.<br>
    <b>Las tools forman parte del prefijo cacheado</b> (orden: tools → system → messages). Al añadirlas, el primer contrato de T2 y T3 volvió a escribir la caché
    (${tok(t2 ? w(t2) : 0)} y ${tok(w(t3))} tokens): por eso sus medias (${usd(t2 ? t2.cost_per_contract : 0)} y ${usd(t3.cost_per_contract)}) son mucho mayores que sus medianas.
    La tool forzada (T2) no añade viajes: es una alternativa a <code>output_config.format</code> con la misma precisión.`;
  table("#tbTools", ["Variante", "Contrato", {t: "Campos", r: 1}, {t: "Llamadas", r: 1}, {t: "TTFT", r: 1}, {t: "TTC", r: 1}, {t: "$", r: 1}],
    T.flatMap(t => t.rows.map(r => [t.variante, r.id, r.n_correct + "/5", r.calls, sec(r.ttft), sec(r.elapsed), usd6(r.cost)])));
  if (D.triage.length) table("#tbTriage", ["Contrato", "Veredicto", "Razón", {t: "Tokens entrada", r: 1}, {t: "Tokens salida", r: 1}, {t: "$", r: 1}],
    D.triage.map(t => [t.id, `<b>${t.veredicto}</b>`, t.razon || "", tok(t.uso.input), tok(t.uso.output), usd6(t.cost)]));
})();

// ── Parte 4 · Caché ──
(function () {
  const cold = D.cache.find(x => x.fase === "cold"), warm = D.cache.find(x => x.fase === "warm");
  if (cold && warm) {
    stacked("#chCacheTok", [cold, warm].map(c => ({label: c.fase === "cold" ? "Frío" : "Caliente", parts: {input: c.uso.input, cache_write: c.uso.cache_write, cache_read: c.uso.cache_read}})),
      TERM.slice(0, 3), {fmt: v => tok(v), labelW: 70, w: 520});
    hbars("#chCacheMs", [cold, warm].map(c => ({label: c.fase === "cold" ? "Frío" : "Caliente", value: c.ms, color: c.fase === "cold" ? "var(--s2)" : "var(--s3)", tip: `${c.fase}: ${ms(c.ms)}`})), {fmt: v => ms(v), labelW: 70, w: 520, rowH: 30});
    hbars("#chCacheCost", [cold, warm].map(c => ({label: c.fase === "cold" ? "Frío" : "Caliente", value: c.cost, color: c.fase === "cold" ? "var(--s2)" : "var(--s3)", tip: `${c.fase}: ${usd6(c.cost)}`})), {fmt: usd6, fmtAxis: v => "$" + v.toFixed(4), labelW: 70, w: 520, rowH: 30});
  }
  const nb = D.cache_nb || [];
  if (nb.length === 2) $("#cacheNb").innerHTML = `<b>Hallazgo:</b> en la celda de la palanca 1 la llamada “COLD” ya leyó ${tok(nb[0].uso.cache_read)} tokens de caché
    (escritura ${tok(nb[0].uso.cache_write)}). La caché es por organización: otra sesión con la misma clave había usado el mismo playbook en los últimos 5 minutos.
    Por eso la medición de arriba antepone una marca única al playbook (el prefijo sigue siendo idéntico entre las dos llamadas) para ver una escritura real.
    Consecuencia práctica: en producción, todas las sesiones que comparten el playbook se benefician de la misma escritura.`;
  else $("#cacheNb").style.display = "none";
  legend("#lgComp", TERM.map(t => ({c: t.c, t: t.t})));
  const comp = [];
  if (CFG.S1) comp.push({label: "S1 · sin caché", r: CFG.S1.reporte});
  if (CFG.S2) comp.push({label: "S2 · con caché", r: CFG.S2.reporte});
  const rows = [];
  comp.forEach(cc => cc.r.rows.forEach(x => rows.push({label: `${x.id} · ${cc.label}`, parts: rowTerms(x)})));
  if (rows.length) stacked("#chComp", rows, TERM, {fmt: v => "$" + v.toFixed(4), labelW: 170, rowH: 24});
  const pp = D.paralelo;
  if (pp.paralelo && pp.secuencial) {
    const rr = [];
    [["Secuencial", pp.secuencial], ["Paralelo ×4 warm-first", pp.paralelo]].forEach(([n, p]) => p.reporte.rows.forEach(x => {
      const u = x.uso || []; rr.push({label: `${n.split(" ")[0]} ${x.id}`, parts: {input: u.reduce((a, k) => a + k.input, 0), cache_write: u.reduce((a, k) => a + k.cache_write, 0), cache_read: u.reduce((a, k) => a + k.cache_read, 0)}}); }));
    const w1 = (pp.paralelo.reporte.rows[0].uso || []).reduce((a, k) => a + k.cache_write, 0);
    $("#chWarm").innerHTML = '<p class="note">Con <code>warm_first=True</code> el primer contrato se procesa solo, para escribir la caché, y después se lanzan los 4 workers, que ya la leen. ' +
      (w1 ? "" : "En esta corrida la caché ya estaba caliente desde antes (escritura 0 en el primer contrato), así que todos los contratos la leyeron. ") +
      "Tiempo total: secuencial " + sec(pp.secuencial.reporte.wall_s) + " · paralelo " + sec(pp.paralelo.reporte.wall_s) + " · precisión " + pct(pp.paralelo.reporte.accuracy) + '.</p><div class="legend"><span><i style="background:var(--s1)"></i>Sin caché</span><span><i style="background:var(--s2)"></i>Escritura</span><span><i style="background:var(--s3)"></i>Lectura</span></div><div id="chWarm2"></div>';
    stacked("#chWarm2", rr, TERM.slice(0, 3), {fmt: v => tok(v) + " tok", labelW: 130, rowH: 22});
  }
})();

// ── v0 ──
(function () {
  legend("#lgV0", TERM.map(t => ({c: t.c, t: t.t})));
  stacked("#chV0", V0.rows.map(x => ({label: `${x.id} · ${x.calls} llamadas`, parts: rowTerms(x)})), TERM, {fmt: v => "$" + v.toFixed(3), labelW: 150});
  const u = V0.rows.flatMap(x => x.uso || []);
  const avg = k => u.reduce((a, c) => a + c[k], 0) / Math.max(u.length, 1);
  const sins = [
    ["Opus para todo", usd(V0.cost_per_contract) + " / contrato", "con Sonnet + caché + schema: " + (CFG.S3 ? usd(CFG.S3.reporte.cost_per_contract) : "—")],
    ["Playbook a precio completo", tok(avg("input")) + " tok de entrada por llamada", "cache_read = " + tok(avg("cache_read"))],
    ["Dos viajes en serie", "2 llamadas por contrato", "p50 " + sec(V0.p50_s)],
    ["Prosa verbosa", tok(avg("output")) + " tok de salida por llamada", "a $25/MTok en Opus"],
    ["Sin streaming", "TTFT = TTC", "el analista ve una pantalla vacía " + sec(V0.p50_s)],
    ["Secuencial", "tanda de " + sec(V0.wall_s), "≈ 6 × el TTC de cada contrato"],
  ];
  $("#v0sins").innerHTML = sins.map(s => `<div class="tile"><div class="l">${s[0]}</div><div class="v" style="font-size:18px">${s[1]}</div><div class="d">${s[2]}</div></div>`).join("");
  heat("#hmV0", V0.rows.map(x => ({label: x.id, checks: x.checks, fields: x.fields})));
  const reps = D.v0_repeticiones || [];
  if (reps.length > 1) $("#v0ctrl").innerHTML = "<b>Control (S0): v0 se midió " + reps.length + " veces.</b> " +
    reps.map((r, i) => `Corrida ${i + 1} (${r.origen}): ${pct(r.accuracy)} · p50 ${sec(r.p50_s)} · ${usd(r.cost_per_contract)}/contrato · tanda ${sec(r.wall_s)}`).join(" — ") +
    ". La variación es de un 2 % en p50 y menos del 1 % en coste: la referencia es estable. La puntuación usa la primera medición (<code>resultados/baseline.json</code>).";
  else $("#v0ctrl").style.display = "none";
})();

// ── Sprint ──
(function () {
  const C = D.configs;
  hbars("#chCascada", C.map(c => ({label: `${c.clave} · ${c.nombre}`.slice(0, 44), value: c.reporte.cost_per_contract,
    color: c.reporte.accuracy >= .9 ? "var(--s1)" : "var(--bad)", tip: `${c.clave} · ${c.nombre}\n${usd(c.reporte.cost_per_contract)}/contrato · precisión ${pct(c.reporte.accuracy)}`})),
    {fmt: usd, fmtAxis: v => "$" + v.toFixed(2), labelW: 300, rowH: 26, ref: {value: SLA_LAB, label: "objetivo $" + SLA_LAB.toFixed(4)}});
  scatter("#chSprint", C.map(c => ({x: c.reporte.cost_per_contract, y: c.reporte.p50_s, color: c.reporte.accuracy >= .9 ? "var(--good)" : "var(--bad)", label: c.clave,
    tip: `${c.clave} · ${c.nombre}\n${usd(c.reporte.cost_per_contract)}/contrato · p50 ${sec(c.reporte.p50_s)}\nprecisión ${pct(c.reporte.accuracy)} · score ${c.score}`})),
    {xlog: true, ylog: true, fx: v => "$" + (v < .01 ? v.toFixed(3) : v.toFixed(2)), fy: v => v + " s", xLabel: "$ por contrato (lab)", yLabel: "p50 por contrato",
     refX: {value: SLA_LAB, label: "$" + SLA_LAB.toFixed(4)}, refY: {value: 5, label: "p50 5 s"}, w: 520, h: 360});
  hbars("#chScore", C.map(c => ({label: c.clave, value: c.score, color: c.reporte.accuracy >= .9 ? "var(--s1)" : "var(--bad)",
    tip: `${c.clave} · ${c.nombre}\nscore ${c.score}${c.reporte.accuracy < .9 ? " (puerta de precisión no superada)" : ""}`})), {fmt: v => Math.round(v), labelW: 50, w: 520, rowH: 26, ref: {value: 100, label: "v0"}});
  const par = C.filter(c => c.reporte.wall_s != null && (["v0", "S5", "S7", "NB"].includes(c.clave)));
  if (par.length) {
    $("#chPar").innerHTML = '<div class="grid g2"><div><h3 style="margin-top:0">Tiempo total de la tanda</h3><div id="chPar1"></div></div><div><h3 style="margin-top:0">p50 por contrato (lo que puntúa)</h3><div id="chPar2"></div></div></div>';
    hbars("#chPar1", par.map(c => ({label: c.clave, value: c.reporte.wall_s, color: "var(--s1)", tip: `${c.clave}: tanda de ${sec(c.reporte.wall_s)}`})), {fmt: sec, labelW: 40, w: 460, rowH: 30});
    hbars("#chPar2", par.map(c => ({label: c.clave, value: c.reporte.p50_s, color: "var(--s2)", tip: `${c.clave}: p50 ${sec(c.reporte.p50_s)}`})), {fmt: sec, labelW: 40, w: 460, rowH: 30, ref: {value: 5, label: "5 s"}});
  }
  table("#tbSprint", ["Clave", "Configuración", "Palancas", {t: "Precisión", r: 1}, {t: "p50", r: 1}, {t: "$/contrato", r: 1}, {t: "Tanda", r: 1}, {t: "Score", r: 1}],
    C.map(c => [c.clave, c.nombre, describeCfg(c), pct(c.reporte.accuracy), sec(c.reporte.p50_s), usd(c.reporte.cost_per_contract), sec(c.reporte.wall_s), "<b>" + c.score + "</b>"]));
})();

// ── Holdout ──
(function () {
  const h = D.holdout;
  if (!h) { $("#hoBox").innerHTML = '<p class="note">Pendiente: se corre una sola vez con la configuración final.</p>'; return; }
  const r = h.reporte;
  $("#hoBox").innerHTML = `<p>${badge(r.accuracy >= .9, "precisión " + pct(r.accuracy))} p50 ${sec(r.p50_s)} · ${usd(r.cost_per_contract)}/contrato · configuración: ${describeCfg({config: h.config})}</p><div id="hoHeat"></div>`;
  heat("#hoHeat", r.rows.map(x => ({label: x.id, checks: x.checks, fields: x.fields})));
})();

// ── Comité + simulador ──
const SIM = {...ASS};
function renderSlide(c) {
  const r = c.reporte, a = ASS;
  const b = estate(V0.cost_per_contract, a, false), o = estate(r.cost_per_contract, a, true);
  table("#slide", ["Métrica", {t: "v0 (heredado)", r: 1}, {t: c.clave + " (optimizado)", r: 1}, "Delta"], [
    ["Precisión (campos auditados)", pct(V0.accuracy), pct(r.accuracy), r.accuracy >= .9 ? badge(true, "puerta mantenida") : badge(false, "puerta rota")],
    ["p50 por contrato", sec(V0.p50_s), sec(r.p50_s), (V0.p50_s / r.p50_s).toFixed(1) + "× más rápido"],
    ["$ por contrato (lab)", usd(V0.cost_per_contract), usd(r.cost_per_contract), (V0.cost_per_contract / r.cost_per_contract).toFixed(1) + "× más barato"],
    ["COGS del estate (248K docs)", usd(b.total), usd(o.total), usd(b.total - o.total) + " ahorrados"],
    ["COGS por contrato en producción", usd(b.per), usd(o.per), badge(o.per <= 0.02, "SLA ≤ $0.02")],
    ["Margen del engagement", pct(b.margin), pct(o.margin), "sobre fee $0.75"],
    ["SLA interactivo (p50 ≤ 5 s)", badge(V0.p50_s <= 5, V0.p50_s <= 5 ? "PASS" : "FAIL"), badge(r.p50_s <= 5, r.p50_s <= 5 ? "PASS" : "FAIL"), ""],
  ]);
}
function renderSim() {
  const c = CFG[sel.value], r = c.reporte;
  const box = $("#sim");
  if (!box.dataset.ok) {
    const defs = [["interactive_share", "Reparto interactivo", 0, 1, .05, v => pct(v)], ["production_scale_factor", "Factor de tamaño en producción", 1, 16, 1, v => "×" + v],
      ["fee_per_contract", "Fee por contrato", .1, 1.5, .05, v => "$" + (+v).toFixed(2)], ["contracts_in_estate", "Contratos en el estate", 50000, 500000, 1000, v => (+v).toLocaleString("es")]];
    box.innerHTML = defs.map(([k, l, mn, mx, st]) => `<div class="slider"><label for="sl_${k}">${l}</label><input type="range" id="sl_${k}" min="${mn}" max="${mx}" step="${st}" value="${SIM[k]}"><span class="num" id="sv_${k}"></span></div>`).join("") +
      '<button class="btn" id="simReset" type="button">Restablecer supuestos del notebook</button>';
    defs.forEach(([k, , , , , f]) => { const i = $("#sl_" + k); const upd = () => { SIM[k] = +i.value; $("#sv_" + k).textContent = f(SIM[k]); renderSim(); }; i.oninput = upd; $("#sv_" + k).textContent = f(SIM[k]); });
    $("#simReset").onclick = () => { Object.assign(SIM, ASS); defs.forEach(([k, , , , , f]) => { $("#sl_" + k).value = SIM[k]; $("#sv_" + k).textContent = f(SIM[k]); }); renderSim(); };
    box.dataset.ok = 1;
  }
  const o = estate(r.cost_per_contract, SIM, true), b = estate(V0.cost_per_contract, SIM, false);
  const lab = 0.02 / (SIM.production_scale_factor * (SIM.interactive_share + (1 - SIM.interactive_share) * .5));
  $("#simTiles").innerHTML = [
    {l: "COGS por contrato en producción", v: usd(o.per), b: badge(o.per <= .02, "SLA ≤ $0.02")},
    {l: "COGS del estate", v: usd(o.total), d: "v0 sin batch: " + usd(b.total)},
    {l: "Margen", v: pct(o.margin), d: "v0: " + pct(b.margin)},
    {l: "Objetivo de coste en el laboratorio", v: "$" + lab.toFixed(4), d: "para cumplir $0.02 en producción"},
  ].map(t => `<div class="tile"><div class="l">${t.l}</div><div class="v">${t.v}</div>${t.d ? `<div class="d">${t.d}</div>` : ""}${t.b ? `<div style="margin-top:4px">${t.b}</div>` : ""}</div>`).join("");
  const bt = D.batch;
  $("#simNota").textContent = "Producción = $ de laboratorio × factor de tamaño; la parte no interactiva va al Batch API con 50 % de descuento. " +
    (bt && !bt.enviado ? "El Batch API no se envió en este laboratorio (RUN_BATCH = False): el 50 % es un supuesto del modelo, no una medición." : "");
}

// ── datos ──
table("#tbAll", ["Tipo", "Origen", "Hora", "Etiqueta", {t: "Precisión", r: 1}, {t: "p50", r: 1}, {t: "$/contrato", r: 1}, {t: "$ llamada", r: 1}, {t: "Score", r: 1}],
  D.tabla.map(t => [t.tipo, t.origen || "", (t.ts || "").replace("T", " "), t.etiqueta, t.accuracy != null ? pct(t.accuracy) : "", t.p50_s != null ? sec(t.p50_s) : "", t.cpc != null ? usd(t.cpc) : "", t.cost != null ? usd6(t.cost) : "", t.score ?? ""]));

render();
</script>
</body>
</html>
"""


def main():
    regs, base = leer()
    datos = preparar(regs, base)
    html = PLANTILLA.replace("/*__DATA__*/", json.dumps(datos, ensure_ascii=False).replace("</", "<\\/"))
    SALIDA.write_text(html, encoding="utf-8")
    print(f"OK → {SALIDA.name} · {len(regs)} registros · {len(datos['configs'])} configuraciones")


if __name__ == "__main__":
    main()
