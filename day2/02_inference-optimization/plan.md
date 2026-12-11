# Plan de trabajo: Inference Optimization · *The Margin Call* (ClauseScan)

> Plan para trabajar `day2/02_inference-optimization`. Sigue los tres actos del notebook:
> **medir** (Partes 1–2) → **diagnosticar y aprender las palancas** (Partes 3–4) → **sprint de
> optimización** con holdout y diapositiva del comité (Partes 5–6). Al final, un **reporte HTML
> interactivo** con los resultados medidos (sección 9).

---

## 0. Inventario

| Archivo | Qué es |
|---------|--------|
| `README.md` | Contexto, cómo ejecutar, fórmula de puntuación |
| `Inference_Optimization.py` | **Fuente canónica** (formato jupytext *percent*, 1 235 líneas). El notebook se genera a partir de él |
| `Inference_Optimization.ipynb` | El notebook (se ejecuta este o el `.py`, que da lo mismo) |

Mapa del código:

| Parte | Contenido | Funciones / objetos clave | Coste aprox. |
|-------|-----------|---------------------------|--------------|
| 0 Setup | `connect()`; portafolio `MODEL_HAIKU/SONNET/OPUS` = `FAST/MODEL/BIG_MODEL` | — | ~0 |
| 1 Instrumentación | Streaming con TTFT, OTPS, coste con caché (escritura 1.25×, lectura 0.1×) | `_stream_request`, `compute_otps`, `calculate_cost`, `measure`, `BenchmarkSuite` | ~0 |
| 2 Portafolio | Mismo prompt, 3 modelos × 4 corridas | `suite.summary()` | céntimos |
| 3 ClauseScan v0 | 6 contratos, *playbook* de ~22 000 caracteres (~5.5K tokens), gold, grader de 5 campos, **v0** (2 pasadas Opus, sin caché, prosa, sin streaming, secuencial) | `CONTRACTS`, `GOLD`, `PLAYBOOK`, `grade_fields`, `clausescan_v0`, `run_portfolio`, `BASELINE` | **la mayor parte** del presupuesto de $2–4 |
| 4 Las 6 palancas | Colapsar round trip · L1 caché · L2 routing (triage Haiku) · L3 schema + `max_tokens` + `effort` · L4 streaming · L5 paralelo con *warm-first* · L6 Batch API | `CACHED_SYSTEM`, `triage`, `EXTRACTION_SCHEMA`, `extract_structured`, `build_batch_requests` | céntimos |
| 5 Sprint | `CONFIG` + `clausescan_v1` + puntuación + holdout (C-201, C-202) | `CONFIG`, `run_scorecard`, `engagement_score`, `RUN_HOLDOUT` | céntimos por config |
| 6 Diapositiva | Economía del estate (248K docs, ×8 tamaño, 15 % interactivo / 85 % batch, $0.75 de fee) | `steering_committee_slide`, `ASSUMPTIONS` | 0 |

**Prerequisito:** repo configurado (`py basecamp_setup.py` desde la raíz, en una terminal propia).
Verificación: `uv run --no-sync python -c "import basecamp_setup; basecamp_setup.connect()"` → ✓.

---

## 1. Reglas del juego

- **La precisión es la puerta de entrada:** con menos de 90 % (27/30 campos), **SCORE = 0**. No sirve de nada ser rápido si las respuestas son incorrectas.
- **El pipeline tiene que leer los contratos.** Prohibido escribir las respuestas a mano. El holdout se corre **una sola vez**, con la `CONFIG` final y sin ajustar nada contra él.
- **Un cambio de `CONFIG` cada vez**, y se anota el resultado. Si el cambio toca la caché, hay que correrlo **dos veces**: la primera escribe la caché y la segunda muestra la economía en caliente.
- **No se tocan el grader, `GOLD` ni `engagement_score`.**
- **El v0 se ejecuta una sola vez** (es lo caro) y su resultado (`BASELINE`) se guarda para no repetirlo.
- **Presupuesto:** unos $2–4 para el notebook completo. El sprint con Sonnet o Haiku cuesta unos céntimos por configuración.

---

## 2. El SLA, traducido a números del laboratorio

| Término del SLA | Compromiso | Qué significa en el laboratorio |
|-----------------|------------|---------------------------------|
| Precisión | ≥ 90 % | ≥ 27 de 30 checks (5 campos × 6 contratos) |
| Latencia interactiva | p50 ≤ 5 s por contrato | Mediana de `elapsed` por contrato, **incluido el triage** si lo hay |
| COGS | ≤ $0.02 por contrato *a escala de producción* | Producción = laboratorio × 8, con el reparto 15 % interactivo + 85 % batch al 50 % → factor 8 × (0.15 + 0.85 × 0.5) = **4.6** → **coste de laboratorio ≤ $0.0043 por contrato** |
| Fee | $0.75 por contrato | Margen = (0.75 − COGS) / 0.75 |

**Puntuación:** `SCORE = 50 × (baseline_$ / tu_$) + 50 × (baseline_p50 / tu_p50)`, y 0 si la precisión es menor de 90 %. v0 = 100.

> ⚠ **El paralelismo no suma puntos:** el p50 se calcula sobre el tiempo **de cada contrato**, no
> sobre el tiempo total de la tanda. `parallel_workers` reduce el tiempo total de la sesión, pero no
> la puntuación. Incluso puede **subir** el p50 si se llega al límite de peticiones (429 y reintentos).

---

## 3. Hipótesis previas (antes de ejecutar)

Estimaciones con la tabla de precios del notebook. Son órdenes de magnitud para contrastar luego con lo medido.

| # | Hipótesis | Por qué | Cómo se comprueba |
|---|-----------|---------|-------------------|
| H1 | v0 cuesta **~$0.10–0.15 por contrato** y su p50 está en **~30–60 s** | 2 llamadas a Opus con ~5.8K y ~7.5K tokens de entrada (el playbook cada vez, a precio completo) y ~1–2K tokens de prosa a $25/MTok | Tabla de v0 en la Parte 3 |
| H2 | v0 es **preciso (≥ 90 %)** pero **incumple** el p50 y el COGS | Opus lee bien; el problema es la arquitectura | Comprobación del SLA tras `BASELINE` |
| H3 | **Colapsar las dos pasadas en una + schema** es la mayor ganancia individual en latencia | Desaparece una llamada entera y la salida baja de miles de tokens a ~150 | `structured_single_pass=True` |
| H4 | La **caché** reduce el coste del playbook ~10× en caliente y baja el TTFT | Lectura a 0.1×; el prefijo de ~5.5K tokens supera los mínimos (4 096 en Opus/Haiku, 2 048 en Sonnet) | `cache_read_input_tokens` > 0 en la segunda corrida |
| H5 | **Haiku para todo** es lo más barato (~$0.002 por contrato) pero puede **romper la precisión** en C-105 (la enmienda elimina el límite), C-103 (límite con "whichever is greater… no event exceed") y C-104 (derecho de terminación por cambio de control) | Son los contratos con trampa del playbook | Precisión por contrato en el mapa de calor |
| H6 | El **routing** (triage con Haiku → ROUTINE a Haiku, COMPLEX a Sonnet) mantiene la precisión, pero **añade ~1 s de triage al p50** | El triage es una llamada en serie más | Comparar p50 con y sin routing |
| H7 | `effort="low"` en Sonnet baja la latencia sin perder precisión en contratos de este tamaño | Menos razonamiento interno | Matriz del sprint |
| H8 | Lo que lleva al objetivo de **$0.0043** es la combinación **caché + Haiku/Sonnet + schema**. El Batch API solo actúa en el modelo del estate (Parte 6), no en la puntuación | La puntuación mide el laboratorio interactivo | Diapositiva del comité |

---

## 4. Instrumentar y medir el portafolio (Partes 1–2)

1. Ejecutar el setup y la Parte 1: comprobar la llamada "2+2" (TTFT, TTC, OTPS y coste).
2. Parte 2: tabla de Haiku, Sonnet y Opus con 4 corridas cada uno. Anotar TTFT, TTC, OTPS y $ por cada mil llamadas.
3. **Guardar los números** (ver sección 9): alimentan el gráfico "Portafolio de modelos".

---

## 5. Diagnóstico de v0 (Parte 3)

1. Ejecutar `BASELINE = run_portfolio(clausescan_v0)`, **una sola vez**: tarda de 2 a 4 minutos y es el gasto principal.
2. Anotar por contrato: campos correctos, TTC, coste y número de llamadas. En conjunto: precisión, p50, $ por contrato y tiempo total de la tanda.
3. Comprobar los 6 problemas que nombra el notebook, con evidencia medida:

| Problema | Evidencia que se busca |
|----------|------------------------|
| Opus para todo | Coste por contrato frente a la tabla de la Parte 2 |
| Playbook a precio completo en cada llamada | `input_tokens` ~5.8K por llamada y `cache_read` = 0 |
| Dos viajes en serie | `calls = 2`; TTC ≈ suma de los dos |
| Prosa verbosa | `output_tokens` en miles |
| Sin streaming | TTFT = TTC |
| Procesamiento secuencial | Tiempo total ≈ 6 × TTC |

4. **Persistir `BASELINE`** en `resultados/baseline.json`, para que el sprint y el reporte no tengan que repetir v0.

---

## 6. Las 6 palancas, una a una (Parte 4)

| Palanca | Celda | Qué se mide | Resultado esperado |
|---------|-------|-------------|--------------------|
| Colapsar el viaje extra | (implícito en L3) | Llamadas por contrato 2 → 1 | TTC ÷ ~2 o más |
| L1 Caché | Frío frente a caliente sobre C-101 | `cache_write` / `cache_read`, ms, $ | La lectura ≈ tamaño del playbook; $ baja con fuerza |
| L2 Routing | `triage()` en los 6 contratos | Veredicto y coste del triage | C-104 y C-105 (y posiblemente C-103) como COMPLEX |
| L3 Schema | `extract_structured(effort="low")` | Tokens de salida, s, $ y JSON válido | ~100–200 tokens de salida, JSON sin regex |
| L4 Streaming | `_stream_request` con schema | TTFT frente a TTC | TTFT de 1–2 s; en v0, TTFT = TTC |
| L5 Paralelo | `seq` frente a `par` (4 workers, warm-first) | Tiempo total y precisión | Tiempo total ÷ ~3–4, misma precisión |
| L6 Batch | `build_batch_requests` (`RUN_BATCH=False`) | $ interactivo frente a batch | 50 % del coste (en Bedrock o gateway no hay Batch API: solo el modelo económico) |

### 6.1 Experimento añadido: *Use tools* (punto 3 del reporte)

El notebook no tiene una sección de *tool use*. Solo cita su coste: cada `tool_use` es un viaje
de ida y vuelta más (petición → `tool_use` → ejecución → resultado → respuesta). Para medirlo,
`experimentos.py` añade tres variantes de la misma extracción, con Sonnet y el playbook en caché, sobre los 6 contratos:

| Variante | Cómo | Qué demuestra |
|----------|------|---------------|
| T1 · Structured output | `output_config.format` = `EXTRACTION_SCHEMA` (lo que ya usa el sprint) | Referencia: 1 llamada |
| T2 · Tool forzada | `tools=[record_contract_fields]` con el mismo esquema y `tool_choice={"type":"tool","name":…}` | La tool como esquema de salida: 1 llamada, coste y precisión frente a T1 |
| T3 · Tool agéntica | El modelo recibe solo el ID y una tool `get_contract(id)`; necesita **2 llamadas** (pide el texto → extrae) | El impuesto del viaje extra: +latencia, +tokens reenviados, +$ |

Se mide en cada una: llamadas, TTFT y TTC, tokens de entrada, salida y caché, $ por contrato y
precisión (con el mismo grader). Hipótesis: T1 ≈ T2 en coste y precisión; T3 suma aproximadamente un TTFT
completo y reenvía el contrato como `tool_result`, lo que confirma por qué v0 debía colapsar su segunda pasada.
Coste estimado: menos de $0.10.

---

## 7. Sprint de optimización (Parte 5)

Matriz de configuraciones, en orden. Las que llevan caché se corren dos veces y cuenta la segunda.

| # | Configuración | Palancas | Hipótesis |
|---|---------------|----------|-----------|
| S0 | `CONFIG` inicial (copia de v0) | ninguna | SCORE ≈ 100 (control) |
| S1 | `structured_single_pass=True, max_tokens=1000` con Opus | schema de 1 pasada | H3 |
| S2 | S1 + `cache_playbook=True` | + caché | H4 |
| S3 | S2 con `routine_model = complex_model = MODEL_SONNET` | + Sonnet | Coste ÷ ~2–3 frente a Opus |
| S4 | S3 + `effort="low"` | + effort | H7 |
| S5 | S2 con Haiku para todo | Haiku | H5: ¿cae la puerta de precisión? |
| S6 | `triage_routing=True`, ROUTINE → Haiku, COMPLEX → Sonnet, + caché + schema | routing | H6 |
| S7 | Mejor de S4–S6 + `parallel_workers=4` | + paralelo | Tiempo total menor, **misma puntuación** (sección 2) |
| S8 | Variante libre (prompt de extracción recortado, precalentar la caché con `max_tokens=0`…) | a criterio | — |

Criterio de elección: **máxima puntuación con precisión ≥ 90 %**. Si hay empate, menor coste, que es lo que acerca a la COGS del SLA.
Después: `RUN_HOLDOUT = True` **una sola vez** con la configuración elegida (C-201 Ontario LOW, C-202 Singapore MEDIUM).
Si el holdout baja del 90 %, la configuración está sobreajustada: volver a la matriz.

---

## 8. Diapositiva del comité de dirección (Parte 6)

`steering_committee_slide(BASELINE, mejor_reporte)`. Comprobar y anotar:
- Precisión antes y después (la puerta se mantiene).
- p50 y "×N más rápido". Interactivo ≤ 5 s: PASS.
- $ por contrato en el laboratorio y "×N más barato".
- **COGS del estate** (248K docs, ×8, dos velocidades) y **margen** sobre $0.75 por contrato.
- Comparar con el objetivo de **$0.02 por contrato en producción**: ¿se cumple el SLA de COGS? Ni la función de la diapositiva ni la puntuación lo comprueban; **se añade al reporte**.
- Supuestos impresos. Si no se usa el Batch API, anotar que el 85 % en batch es un supuesto, no algo medido.

---

## 9. Reporte HTML interactivo con gráficos (entregable final)

### 9.1 Captura de datos (sin tocar la lógica del ejercicio)

- `registro.py` (nuevo): `guardar(tipo, datos)` añade una línea JSON a `resultados/corridas.jsonl`
  con marca de tiempo. Tipos de registro:
  - `metricas` (Parte 1: llamada "2+2")
  - `portafolio` (Parte 2)
  - `baseline` (v0, por contrato)
  - `cache` (frío/caliente)
  - `triage`
  - `schema`
  - `streaming`
  - `paralelo` (secuencial/paralelo)
  - `sprint` (cada configuración, con `CONFIG`, filas por contrato y puntuación)
  - `holdout`
  - `diapositiva` (economía del estate)
  - `tools` (T1/T2/T3, sección 6.1)
- Añadir llamadas a `registro.guardar(...)` al final de cada celda de medición en el `.py` y
  regenerar el `.ipynb` (jupytext). El grader, `GOLD`, `engagement_score` y los pipelines no cambian.
- `experimentos.py` (nuevo): corre la matriz S0–S8 del sprint y el experimento de tools T1–T3,
  leyendo `resultados/baseline.json`, sin repetir v0.
  Carga las definiciones del propio `.py`, sin duplicarlas.

### 9.2 Generador

`uv run python generar_reporte.py` → `reporte_inference.html`: un único archivo autocontenido (sin
CDN, funciona sin conexión), en modo claro y oscuro, que **solo lee** `resultados/`.

**Interactividad ("dinámico"):**
- Selector de configuración del sprint: compara cualquier configuración contra v0. Las tarjetas y la diapositiva se recalculan al momento.
- Interruptores de métrica (coste, p50, TTFT, precisión) y de modelo en el gráfico del portafolio.
- Tooltips en barras, puntos y celdas; tablas de datos plegables bajo cada gráfico.
- Simulador del estate: deslizadores para `interactive_share`, `production_scale_factor` y fee. Recalculan la COGS, el margen y el PASS/FAIL del SLA de $0.02.

**Estructura: los 4 puntos del ejercicio van primero, y después el caso ClauseScan.**

| # | Punto (ES · EN) | Gráficos y contenido | Datos |
|---|-----------------|----------------------|-------|
| 1 | **Métricas** · *Metrics* | Qué mide cada métrica (TTFT, TTC, OTPS, $ con caché) y su fórmula; la llamada "2+2" desglosada en una línea de tiempo (espera hasta el 1.er token → generación); fórmula del coste con los 4 términos (entrada, escritura de caché a 1.25×, lectura a 0.1× y salida) aplicada a una llamada real | `metricas` (Parte 1) |
| 2 | **Compara los modelos** · *Compare the models* | Barras de TTFT, TTC y OTPS por modelo, con interruptor de métrica; $ por cada mil llamadas en un gráfico **aparte** (nunca dos ejes); dispersión coste frente a latencia de las 12 corridas; los mismos modelos aplicados a ClauseScan (S2/S3/S5: precisión, p50 y $) | `portafolio`, `sprint` |
| 3 | **Usa herramientas** · *Use tools* | T1 frente a T2 frente a T3 (sección 6.1): barras de llamadas, TTC y $ por contrato; línea de tiempo de T3 con los dos viajes; precisión por variante; triage (L2) como ejemplo de salida estructurada barata | `tools`, `triage`, `schema` |
| 4 | **Activa el caché** · *Enable caching* | Frío frente a caliente: tokens sin caché, escritos y leídos, ms y $; composición del coste por contrato con y sin caché (barras apiladas por término); `cache_read` por contrato en el sprint (¿cuándo acierta y cuándo no?); efecto del *warm-first* en el paralelo | `cache`, `sprint` S1/S2, `paralelo` |

**Después, el caso ClauseScan:**

| Sección | Gráfico | Datos |
|---------|---------|-------|
| Resumen | Tarjetas: puntuación, precisión, p50, $ por contrato, COGS del estate, margen y PASS/FAIL de los 3 SLA | `sprint` elegido + `baseline` |
| Pasos del ejercicio | Los 4 puntos + v0, sprint, holdout y diapositiva, con su estado (hecho / pendiente) calculado a partir de los registros | todos |
| Anatomía de v0 | Barras apiladas por contrato: tokens de entrada, salida y caché, y llamadas | `baseline` |
| Palancas | "Cascada" de coste por contrato: v0 → 1 pasada → +caché → +Sonnet/Haiku → +effort | `sprint` S0–S6 |
| Sprint | Dispersión coste frente a p50 por configuración, con las líneas del SLA (p50 = 5 s y $0.0043 en laboratorio) y el color según la puerta de precisión | `sprint` |
| Puntuación | Barras de puntuación por configuración, con la línea de v0 = 100 | `sprint` |
| Precisión | Mapa de calor contrato × campo (S-elegida, v0 y holdout) | filas por contrato |
| Paralelismo | Tiempo total secuencial frente a paralelo (p50 aparte) | `paralelo`, S7 |
| Holdout | Precisión por campo, C-201 y C-202 | `holdout` |
| Comité de dirección | La diapositiva antes/después + supuestos + simulador | `diapositiva` |
| Datos | Tabla de todas las corridas | `corridas.jsonl` |

Validar la paleta con el script de la skill `dataviz` y revisar el HTML renderizado en claro y oscuro antes de darlo por terminado.

---

## 10. Registro de corridas

Medido el 2026-12-11. Puntuación contra `resultados/baseline.json` (v0, primera medición). En las
configuraciones con caché cuenta la última pasada (entre paréntesis, la primera).

| # | Configuración | Modelo(s) | Precisión | p50 | $ por contrato | Puntuación | Nota |
|---|---------------|-----------|-----------|-----|----------------|------------|------|
| v0 | Baseline (2 pasadas, Opus) | opus | 100 % | 34.0 s | $0.1579 | 100 | Tanda de 205 s; ~1 340 tokens de prosa por llamada |
| S0 | Control = v0 repetido (en el notebook final) | opus | 100 % | 33.3 s | $0.1568 | ≈100 | Variación de ~2 % en p50 y < 1 % en coste: la referencia es estable |
| S1 | 1 pasada + schema | opus | 100 % | 2.4 s | $0.0490 | 857 | La mayor ganancia de latencia (×14) |
| S2 | + caché | opus | 100 % (100 %) | 2.7 s | $0.0107 | 1 370 (1 433) | La caché ya estaba caliente en la pasada 1 (es por organización) |
| S3 | + Sonnet | sonnet | 100 % (100 %) | 3.2 s | $0.0087 | 1 441 (1 561) | Sonnet escribe el doble de salida que Opus (~280 tokens frente a ~150) |
| S4 | + effort low | sonnet | 100 % (100 %) | 2.0 s | $0.0063 | 2 113 (2 167) | La salida baja a ~140 tokens |
| S5 | Haiku para todo | haiku | 100 % (**97 %**) | 1.6 s | $0.0016 | 6 109 (6 121) | Pasada 1: risk_tier de C-106 = LOW (debía ser MEDIUM) |
| S6 | Routing Haiku/Sonnet | haiku+sonnet | 100 % (100 %) | 3.7 s | $0.0068 | 1 618 (1 352) | El triage marca 4/6 como COMPLEX y añade una llamada en serie |
| S6b | Routing + effort low | haiku+sonnet | 100 % (100 %) | 2.9 s | $0.0057 | 1 965 (2 064) | Mejor que S6, pero peor que Haiku solo |
| S7 | S5 + paralelo ×4 | haiku | **97 %** | 1.6 s | $0.0016 | 6 101 | Tanda de 5.9 s (frente a 9.7 s): misma puntuación. Otra vez C-106 risk_tier |
| S8 | Haiku + `risk_tier` calculado en código | haiku | 100 % ×3 pasadas | 1.5 s | $0.0015 | 6 197 (5 959 / 6 115) | La regla del playbook se aplica en código; el modelo solo lee los dos campos |
| **NB** | **Final = S8 + paralelo ×4 (notebook, Run All)** | haiku | **100 %** | **1.5 s** | **$0.0016** | **6 045** (5 988 contra el v0 repetido) | Tanda de 3.6 s |
| HO | Holdout con la configuración final (una vez) | haiku | **100 %** (10/10) | 3.0 s | $0.0023 | — | C-201 Ontario LOW y C-202 Singapore MEDIUM sin fallos: no hay sobreajuste |
| T1 | Tools · structured output | sonnet | 100 % | 3.1 s | $0.0086 (mediana) | — | 1 llamada, TTFT 0.67 s |
| T2 | Tools · tool forzada | sonnet | 100 % | 2.7 s | $0.0091 (mediana) | — | 1 llamada. El primer contrato volvió a escribir la caché (las tools forman parte del prefijo) |
| T3 | Tools · `get_contract` agéntica | sonnet | 100 % | 3.6 s | $0.0130 (mediana) | — | 2 llamadas: +0.5 s de p50 y +53 % de coste por el viaje extra |

**Diapositiva del comité (configuración final):** 21.7× más rápido, 98× más barato; COGS del estate
de $313 203 a $1 825; COGS en producción **$0.0074 por contrato ≤ $0.02 → SLA de COGS cumplido**
(v0: $1.26 por contrato, por encima del propio fee: margen −68 %); margen del 99 %. El 85 % en batch
es un supuesto del modelo: `RUN_BATCH = False`, no se envió ningún batch.

**Hipótesis:** H2, H3, H6, H7 y H8 se cumplen; H1 y H4, en parte (v0 cuesta algo más de lo estimado;
la caché divide el coste, pero no mejora la latencia de forma visible); **H5 no**: Haiku superó la
puerta en todas las corridas, y su único fallo fue al aplicar la regla de `risk_tier`, no al leer el contrato.

**Hallazgos que no estaban en el plan:**
- La caché es **por organización**: la "COLD" de la palanca 1 ya leyó 7 882 tokens, porque otra sesión había usado el mismo playbook. Para ver una escritura real se midió con un prefijo único (8 518 tokens escritos → 8 518 leídos; $0.039 → $0.009).
- Haiku tokeniza el playbook en ~5 836 tokens; Sonnet y Opus, en ~8 485.
- No pidas al modelo una cuenta que el código hace sin errores (S8).

**Gasto total registrado:** ≈ $3.35 (v0 dos veces ≈ $1.90).

---

## Checklist

- [x] Setup verificado (✓ en `connect()`)
- [x] Parte 2: portafolio medido y registrado
- [x] Parte 3: v0 ejecutado **una vez** para la referencia (`resultados/baseline.json`), 6 problemas con evidencia.
      La ejecución final del notebook lo repite por diseño, y esa corrida sirve de control S0
- [x] Parte 4: las 6 palancas medidas y registradas (+ caché en frío real con prefijo único)
- [x] Experimento de tools T1–T3 (punto 3 del reporte) medido y registrado
- [x] Parte 5: matriz S1–S8 (+ S6b) anotada; configuración final (S8 + paralelo) con 100 % de precisión
- [x] Holdout ejecutado una vez y aprobado (10/10)
- [x] Parte 6: diapositiva con la COGS comparada contra el SLA de $0.02 ($0.0074: cumple)
- [x] `registro.py` + llamadas de registro en `.py` e `.ipynb` (parcheados en los dos, sin jupytext); notebook ejecutado de punta a punta
- [x] `reporte_inference.html` generado con datos reales, estructurado en los 4 puntos (Métricas · Compara los
      modelos · Usa herramientas · Activa el caché) + caso ClauseScan, y revisado en claro y oscuro

**Cómo reproducir:** `uv run python experimentos.py base` (solo si no existe `baseline.json`) →
`experimentos.py cache` → `experimentos.py sprint S1 S2 S3 S4 S5 S6 S6b S7 S8` → `experimentos.py tools` →
ejecutar el notebook (CONFIG final + holdout) → `uv run python generar_reporte.py`.
