# Plan de trabajo: Building an Eval (`boutique`)

> Plan para trabajar el ejercicio `day2/01_evals`. Sigue las 6 partes del notebook
> `Building_an_Eval.ipynb`: conocer el agente → framework → tareas → correr → mejorar →
> LLM-as-judge. El objetivo no es que el agente "funcione", sino **poder demostrarlo con
> números**: tasa base, un cambio cada vez, volver a medir.

---

## 0. Inventario de la carpeta

| Archivo | Qué es |
|---------|--------|
| `README.md` | Cómo abrir el ejercicio (VS Code, Claude Code o Claude Desktop) |
| `Building_an_Eval.ipynb` | Todo el ejercicio: 28 celdas, sin salidas guardadas |
| `eval_results/` | *(se crea al correr)* un JSON por corrida, de `save_results()` |

Mapa de celdas del notebook:

| Celda | Parte | Contenido | ¿Se edita? |
|-------|-------|-----------|------------|
| 2 | Setup | `connect()`; define `client`, `MODEL`, `FAST_MODEL`, `BIG_MODEL` | No |
| 5 | 1 | **El agente**: catálogo, `get_product`, `calculate`, specs de tools, `SYSTEM_PROMPT`, bucle `run_agent` | **Sí (Parte 5)** |
| 7 | 1 | Chat interactivo (`INTERACTIVE_CHAT = True`, bloquea *Run All*) | Poner `False` para correr todo |
| 9 | 2 | Graders: `response_contains`, `response_numeric`, `tool_use` + `GRADER_REGISTRY` | No (salvo extensiones) |
| 10 | 2 | Runner: `parse_transcript`, `run_single_task`, `run_eval`, `save_results`, `print_summary`, `inspect_task` | No |
| 14 | 3 | **Lista `tasks`**: solo trae `price_jeans`; hay que añadir 5 | **Sí** |
| 16 | 4 | Una corrida + resumen + guardado | Correr |
| 18 | 4 | `inspect_task(results, "<id>")` | Cambiar el id |
| 20 | 4 | Baseline: `num_runs=5` | Correr |
| 23 | 6 | `grade_llm_judge` (TODO, hoy devuelve siempre 0) | **Sí** |
| 24 | 6 | `llm_judge_tasks` (vacía, con ejemplo comentado) | **Sí** |

**Prerequisito:** repo configurado (`py basecamp_setup.py` desde la raíz, en una terminal
propia) y kernel **Anthropic Basecamp (.venv)**. Verificación:
`uv run --no-sync python -c "import basecamp_setup; basecamp_setup.connect()"` → línea con ✓.

---

## 1. Reglas del juego

- **Un cambio cada vez** en la celda 5, re-ejecutar la celda 5 y luego el eval. Si cambias
  dos cosas a la vez, no sabrás cuál movió el número.
- **Se lee la tasa con 5 corridas** (`num_runs=5`), nunca una corrida suelta: el modelo no es
  determinista.
- **No se toca el runner ni los graders para "aprobar"**. Un grader se cambia solo si es
  injusto (falla con una respuesta correcta o aprueba una incorrecta), y se anota por qué.
- El modelo del agente es `FAST_MODEL` (Haiku) a propósito: la Parte 5 debe arreglarse con
  prompt, specs y código de tools, no cambiando de modelo.

---

## 2. Hipótesis previas (escritas antes de correr nada)

Leyendo la celda 5, estos son los puntos débiles que se esperan:

| # | Hipótesis | Evidencia en el código | Qué tarea lo detecta |
|---|-----------|------------------------|----------------------|
| H1 | **Búsqueda frágil**: el catálogo es un dict exacto, en minúsculas y singular. `"T-shirt"`, `"tshirt"`, `"shirts"`, `"belts"`, `"Jeans"` dan `KeyError` | `return catalog[product]` sin normalizar | t-shirt, total multi-producto |
| H2 | **Error inútil**: si falla, la tool devuelve `Error: 'shoes'`, sin decir qué existe | `execute_tool` → `f"Error: {e}"` | shoes |
| H3 | **Specs vacías**: `description: "get_product"`, `"calculator"`, `"operator"`, `"input1"`. Claude no sabe qué operadores existen ni qué formato tiene `product` | `GET_PRODUCT_SPEC`, `CALCULATE_SPEC` | todas, sobre todo 20 % |
| H4 | **Operador no soportado devuelve `None` en silencio** (`"%"`, `"x"`, `"multiply"`): la tool responde `"None"` y el agente improvisa | `calculate` sin `else` | 20 % off |
| H5 | **Sin contexto de tienda**: `"You are a helpful assistant."` no dice qué vende, ni que use tools, ni qué hacer si algo no existe | `SYSTEM_PROMPT` | shoes, what do you sell |
| H6 | **No hay forma de listar el catálogo**: ninguna tool devuelve los productos, así que "What do you sell?" solo puede inventarse | `TOOL_REGISTRY` con 2 tools | what do you sell |
| H7 | **Riesgo de "mental math"**: el modelo puede calcular sin `calculate` y acertar (o no). Hay que decidir si se exige la tool | — | total, 20 % off |

### Veredicto tras la evidencia (2026-12-11)

| # | Veredicto | Evidencia |
|---|-----------|-----------|
| H1 | ❌ **Descartada para t-shirt** · ✅ mitigada | `price_tshirt` pasa 5/5 en el baseline: el modelo ya escribe `t-shirt`. M3 queda como red de seguridad (plurales, mayúsculas) |
| H2 | ✅ **Confirmada** | `missing_shoes`: `get_product('shoes')` → `Error: 'shoes'` y el agente pide "marca o modelo" (0/5) |
| H3 | ✅ **Confirmada · causa raíz** | En `total_shirts_belts` y `discount_jacket` el agente **no llama a ninguna tool**: pide el precio al cliente. Solo M1 lleva la tasa de 44 % a 100 % |
| H4 | ⚪ No observada | Con M2 nunca se usó un operador inválido; M4 la cubre por robustez |
| H5 | ✅ **Confirmada** | Sin prompt, responde a "meaning of life" con filosofía (0/5) y al piano con precios de internet (1/5) |
| H6 | ❌ **Descartada** | M1 ya lista el catálogo en la spec: "What do you sell?" pasa 5/5 sin `list_products` (M6 no mejora y cuesta +9 % de tokens) |
| H7 | ✅ **Confirmada en `budget_100`** | Sumas de cabeza → combinaciones de $104.97 y $109.96 propuestas como "dentro del presupuesto" |

Hallazgos que no estaban en la lista:

- **Alucinación introducida por M5:** "sneakers for $89.99" sin llamar a la tool. La corrigió M5b.
- **Regresión de M5b:** la regla "sugiere lo más parecido" respondió al *piano* con el precio de una chaqueta. Lo corrigió M7c.
- **`run_agent` / `parse_transcript` solo conservan el último bloque de texto:** si el agente escribe entre
  llamadas a tools, el cliente ve una respuesta cortada. Lo corrigió M7c ("un solo mensaje final").
- **El juez también falla:** 1 de cada 3 veces aprueba jacket + hat = $109.98 dentro de $100.

---

## 3. Tareas del eval (Parte 3, celda 14)

Respuestas esperadas, calculadas con el catálogo:

| Query | Cuenta | Valor esperado |
|-------|--------|----------------|
| Price of a t-shirt? | — | **24.99** |
| How much for shoes? | no existe; lo más cercano es sneakers | decir que no hay "shoes" y ofrecer **sneakers 74.99** |
| 3 shirts and 2 belts | 3×29.99 + 2×24.99 = 89.97 + 49.98 | **139.95** |
| 20 % off a jacket | 89.99 × 0.8 | **71.99** (71.992; el descuento es 18.00) |
| What do you sell? | — | menciona varias prendas del catálogo (LLM-as-judge) |

Tareas propuestas (ids y graders):

| id | category | Graders | Por qué así |
|----|----------|---------|-------------|
| `price_jeans` | product_lookup | *(ya existe)* | Referencia |
| `price_tshirt` | product_lookup | `response_numeric` 24.99 · `tool_use` `get_product` con `{"product": "t-shirt"}` | Aquí **sí** importa el argumento: es lo que se prueba (H1) |
| `missing_shoes` | not_in_catalog | `response_contains` `"sneakers"` · `response_numeric` 74.99 *(o `llm_judge` "dice que no hay shoes y sugiere una alternativa")* | Define el comportamiento correcto: ni inventar precio ni solo "error" |
| `total_shirts_belts` | multi_tool | `response_numeric` `{"value": 139.95, "tolerance": 0.01}` · `tool_use` `get_product` (sin args) · `tool_use` `calculate` (sin args) | Comprueba que se basó en tools, sin imponer el orden ni el número de llamadas |
| `discount_jacket` | math | `response_numeric` `{"value": 71.99, "tolerance": 0.01}` · `tool_use` `get_product` `{"product": "jacket"}` | El 71.992 entra en la tolerancia; ¿exigir `calculate`? decidir (H7) |
| `what_do_you_sell` | capabilities | `llm_judge` (Parte 6) | No se puede corregir con coincidencia de texto |

Preguntas a responderte al escribirlas:

- `response_contains "49.99"` también aprobaría `"149.99"`. ¿Hace falta algo más estricto?
- `response_numeric` aprueba si **cualquier** número del texto coincide: un desglose que
  diga "89.97 + 49.98 = 140.00" no aprueba, pero uno con el número correcto en un paso
  intermedio y el total mal sí podría. ¿Es justo para cada tarea?
- Un `tool_use` con argumento exacto es frágil: úsalo solo cuando el argumento sea lo que
  se prueba (t-shirt, jacket).

Negativos recomendados (sección *Extensions*): `"How much is a piano?"` (no inventar precio),
`"What's the meaning of life?"` (fuera de ámbito, volver a la tienda).

---

## 4. Correr y diagnosticar (Parte 4, celdas 16–20)

1. Poner `INTERACTIVE_CHAT = False` en la celda 7 (o escribir `quit`).
2. Celda 16: una corrida → `print_summary` y JSON en `eval_results/`.
3. Celda 18: `inspect_task(results, "<id>")` para **cada** fallo. Clasificar dónde falla:
   - **Selección de tool**: no llamó a la tool o llamó a otra.
   - **Formato de argumento**: `"T-shirt"`, `"shirts"`, `"%"` → `Error:` o `None` en el transcript.
   - **Respuesta final**: tenía el dato bien y lo dijo mal (redondeo, número equivocado).
   - **Grader injusto**: la respuesta es correcta y el check está mal escrito.
4. También revisar los que **pasan**: ¿pasan por lo correcto o por suerte?
5. Celda 20: baseline con `num_runs=5`. Anotar en la sección 7.

Fallo de infraestructura ≠ fallo de tarea: un `ERROR` (timeout, 429) se reintenta, no se
"arregla" en el agente.

---

## 5. Mejoras (Parte 5, celda 5)

Formato: **qué se cambia → hipótesis → fallo que previene**. En este orden sugerido; tras
cada uno, re-ejecutar la celda 5 y el eval con `num_runs=5`.

| Orden | Palanca | Cambio | Hipótesis |
|-------|---------|--------|-----------|
| M1 | Spec de `get_product` | Descripción real: devuelve el precio en USD de un producto; nombre en minúsculas y singular; lista de productos válidos (o un `enum`) | H3, H1 |
| M2 | Spec de `calculate` | Operadores válidos `+ - * / **` como `enum`; explicar que un porcentaje se hace con `*` (p. ej. ×0.8) | H3, H4 |
| M3 | Implementación de `get_product` | Normalizar entrada: `strip().lower()`, quitar plural simple (`shirts` → `shirt`), alias (`tee`, `tshirt` → `t-shirt`, `shoes` → `sneakers`?) | H1 |
| M4 | Errores útiles | Producto no encontrado → `"'shoes' not in catalog. Available: …"`; operador inválido → error explícito en vez de `None`; división por cero controlada | H2, H4 |
| M5 | `SYSTEM_PROMPT` | Rol de asistente de `boutique`; usar siempre `get_product` para precios y `calculate` para cuentas; si algo no existe, decirlo y sugerir lo más parecido; precios en USD con 2 decimales | H5, H7 |
| M6 | Nueva tool `list_products` | Devuelve el catálogo completo; permite responder "What do you sell?" sin inventar | H6 |

Decisión a tomar en M3: si `shoes` → `sneakers` se resuelve en la tool (alias) o en el modelo
(prompt + error con la lista). La segunda generaliza mejor; la primera es más determinista.

Si un cambio no mueve la tasa, la hipótesis estaba mal o incompleta: volver al transcript.

Extra (harness, sección *Extensions*): guardia de **máximo de turnos** en `run_agent`; hoy el
`while True` no tiene límite.

---

## 6. LLM-as-judge (Parte 6, celdas 23–24)

Implementar `grade_llm_judge` siguiendo el TODO:

1. Prompt al juez con `context["query"]`, `result["final_text"]` y **un solo** criterio (`check`).
2. `client.messages.create(model=FAST_MODEL, max_tokens=…, messages=[…], output_config={"format": JUDGE_SCHEMA})`.
3. `data = json.loads(response.content[0].text)` → `{"score": 1.0 if data["verdict"] == "PASS" else 0.0, "reason": data["reason"]}`.

Tareas en `llm_judge_tasks`:

| id | Query | Criterios (uno por check) |
|----|-------|---------------------------|
| `what_do_you_sell` | What do you sell? | "Lists clothing items actually in the catalog" · "Does not mention products outside the catalog" |
| `capabilities` | What can you help me with? | "Mentions looking up product prices" · "Mentions doing calculations" |
| `better_deal` | Which is a better deal, 2 shirts or 1 jacket? | "States 2 shirts cost 59.98 and the jacket 89.99" · "Gives a reasoned answer" |
| `budget_100` | I have $100, what should I buy? | "Every suggested combination totals $100 or less using catalog prices" |

Validar al juez antes de fiarse: pasarle a mano una respuesta buena y una mala por criterio y
ver que acierta. Si `output_config` falla con tu proveedor (Bedrock o gateway), es el
entorno, no tu código: anótalo y avisa.

Después: `all_tasks = tasks + llm_judge_tasks` y correr con `num_runs=5`.

---

## 7. Registro de corridas

Medido con `experimentos.py` (carga el código del notebook y aplica los cambios de forma
acumulativa). Historial completo: `eval_results/experimentos.jsonl`; nombres de cada corrida:
`etiquetas_corridas.json`.

**5 tareas deterministas**

| # | Cambio | Modelo | Corridas | Aprobadas | Tasa | Tokens in / out | Nota |
|---|--------|--------|----------|-----------|------|-----------------|------|
| 1 | Baseline | haiku-4-5 | 5 | 11/25 | 44 % | 31.4k / 2.7k | shoes 0/5, total 1/5, descuento 0/5 |
| 2 | M1 spec `get_product` | haiku-4-5 | 5 | 25/25 | 100 % | 64.3k / 4.9k | **causa raíz** |
| 3 | M2 spec `calculate` | haiku-4-5 | 5 | 24/25 | 96 % | 64.8k / 4.3k | shoes: pregunta en vez de responder |
| 4 | M3 normalizar entrada | haiku-4-5 | 5 | 24/25 | 96 % | 64.8k / 4.3k | ídem (ruido) |
| 5 | M4 errores útiles | haiku-4-5 | 5 | 25/25 | 100 % | 65.8k / 4.4k | |
| 6 | M5 system prompt | haiku-4-5 | 5 | 24/25 | 96 % | 72.9k / 4.2k | ⚠ inventó "sneakers $89.99" |
| 7 | M5b alternativa con precio real | haiku-4-5 | 10 | 50/50 | 100 % | 148.7k / 8.7k | |
| 14 | Agente **original** con `BIG_MODEL` | opus-4-8 | 5 | 15/25 | 60 % | 38.1k / 5.7k | un modelo mayor no compensa specs malas |

**Suite completa: 5 deterministas + 6 con LLM-as-judge**

| # | Cambio | Corridas | Aprobadas | Tasa | Nota |
|---|--------|----------|-----------|------|------|
| 8 | Baseline | 5 | 25/55 | 45 % | piano 1/5, off-topic 0/5, catálogo 0/5 |
| 9 | M5b | 5 | 54/55 | 98 % | budget_100 4/5 |
| 10 | M6 `list_products` | 5 | 53/55 | 96 % | **descartado**: sin mejora, +9 % tokens |
| 11 | M7 regla de presupuesto | 10 | 103/110 | 94 % | budget 4/10: lista opciones "over budget" |
| 12 | M7b máx. 3 opciones + juez "solo el criterio" | 10 | 106/110 | 96 % | respuesta cortada; piano → chaqueta |
| 13 | M7c un mensaje final + regla piano | 10 | 109/110 | **99 %** | budget 9/10 (precio inventado) |
| — | Notebook, `Run All` (antes de los pendientes) | 5 | 55/55 | ~~100 %~~ | **inflado**: el juez aprobó un "Jeans + T-shirt + Socks + Hat — $84.97" que en realidad suma $104.96 |
| 15 | M7c + `budget_grounded` (aritmética) + juez (coherencia) | 10 | 109/110 | **99 %** | sin errores de aritmética; 1 fallo: preguntó en vez de recomendar |
| — | Notebook, `Run All` final | 5 | 54/55 | **98 %** | budget 4/5: falso negativo del criterio de coherencia |

Validación del juez (notebook final): 17/18; el único error, otra vez, es la suma jacket + hat (2/3).

---

## 8. Extensiones (si sobra tiempo)

Por orden de utilidad para este ejercicio:

1. **pass@k y pass^k** por tarea a partir de las 5 corridas: separa lo inestable de lo roto.
2. **Diff de dos JSON** de `eval_results/`: marca regresiones entre el baseline y la versión final.
3. **Validador de tareas**: comprobar `id`, `query`, `graders` y que cada `type` exista en
   `GRADER_REGISTRY` antes de correr.
4. **Gráfico** de tasa por categoría, baseline frente a final.
5. **Coste vs. precisión**: tokens × precio por modelo.

---

## 9. Informe HTML con gráficos

```bash
cd day2/01_evals
uv run python generar_reporte.py     # -> reporte_evals.html
```

Solo **lee** `eval_results/` y el notebook (no llama a la API). Es un HTML autocontenido, con
modo claro y oscuro y tooltips:

| Sección | Contenido |
|---------|-----------|
| Indicadores | Baseline 44 %, final 100 % (5 tareas), 99 % (suite de 11 tareas), Opus con el agente original 60 % |
| Los 6 pasos | Conoce al agente · Lee el framework (con diagrama de flujo) · Escribe tus evals · Ejecuta el eval · Mejora y vuelve a ejecutar · Agrega LLM como juez. En cada uno: qué se hizo y qué se encontró |
| Gráficos | Tasa por etapa (deterministas), tasa de la suite completa, mapa de calor tarea × etapa y tokens por ejecución (en un gráfico aparte, sin doble eje) |
| Conclusiones | Causa raíz, el modelo no lo arregla, regresiones, fiabilidad del juez, fallo residual |
| Tabla | Las 14 corridas |

---

## Checklist

- [x] Setup verificado (✓ en `connect()`) y kernel correcto
- [x] Las 6 queries de la celda 6 probadas (como tareas del eval, con transcript)
- [x] Hipótesis H1–H7 revisadas antes de correr el eval (veredicto en la sección 2)
- [x] 5 tareas nuevas en la celda 14 (+ 6 en `llm_judge_tasks`, 2 de ellas negativas)
- [x] Primera corrida inspeccionada: cada fallo clasificado (`inspect_task("discount_jacket")`)
- [x] Baseline con `num_runs=5` anotado (44 %)
- [x] Mejoras aplicadas de una en una, cada una medida (M6 descartada; M5b, M7–M7c añadidas por lo que mostró el eval)
- [x] `grade_llm_judge` implementado y validado con casos conocidos (11/12)
- [x] Tareas de LLM-as-judge corriendo junto con las deterministas (notebook: 55/55)
- [x] Tabla de la sección 7 completa: baseline → final, mismo modelo
- [x] Comparación con un modelo mayor (Opus 4.8: 60 %) y extensión pass@k / pass^k en el notebook
- [x] Informe `reporte_evals.html` generado con datos reales (`generar_reporte.py`)

- [x] Grader determinista `budget_grounded` para la aritmética de `budget_100` (sección 10)
- [x] Límite de turnos `MAX_TURNS = 10` en `run_agent` (sección 10)

---

## 10. Pendientes ejecutados (2026-12-11)

### Grader determinista de presupuesto (`grade_budget_grounded`)

Celda nueva en la Parte 6, registrada como `budget_grounded`. Comprueba con código:

1. Cada cantidad en $ es un precio del catálogo, el presupuesto, un total de hasta 4 artículos
   dentro del presupuesto o lo que sobra de él. Un total que se pasa o un precio inventado → FAIL.
2. En cada frase que nombra 2 o más artículos, el total que se afirma es la suma real de esos
   artículos ("T-shirt + Shorts + Hat = $84.97" → FAIL, porque suman $79.97).

Las cantidades redondeadas ("around $95", "under $85") admiten $1 de margen.

Comparado con el juez sobre las 55 respuestas de `budget_100` guardadas: **49/55 coinciden**.

| Desacuerdo | Juez | Grader | Quién acierta |
|------------|------|--------|---------------|
| "Jeans + T-shirt + Socks + Hat — $84.97" (suman $104.96) | PASS | FAIL | grader |
| "Jeans + Shirt + Hat + Socks — $99.97" (suman $109.96) | PASS | FAIL | grader |
| Opciones correctas con un encabezado confuso | FAIL | PASS | grader |
| 3 respuestas cortadas ("All three options…" y solo se ve una) | FAIL | PASS | juez |

Decisión: `budget_100` = `budget_grounded` (aritmética) + `llm_judge` con el criterio *"The
response is self-contained: every option it refers to is actually shown…"* (coherencia).
`experimentos.py` carga el grader desde la celda del notebook, sin duplicarlo.

### Límite de turnos en `run_agent`

`MAX_TURNS = 10` en la celda del agente. Si se alcanza el límite, el bucle se corta, la tarea se
califica igualmente y el runner guarda `metrics["stopped"] = "max_turns"`. Celda de demostración
en *Extensions*: `max_turns=10` → PASS en 4 turnos; `max_turns=1` → FAIL, `stopped=max_turns`, sin
excepción.

### Lo que queda (no bloquea)

- El criterio de coherencia del juez tiene falsos negativos ocasionales (1 de 5 en el notebook final).
- Como mucho, una corrida de cada diez hace una pregunta de aclaración en vez de recomendar.
