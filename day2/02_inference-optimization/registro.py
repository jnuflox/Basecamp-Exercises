"""Registro de corridas del laboratorio de Inference Optimization.

Cada medición del notebook (y de experimentos.py) se añade como una línea JSON a
resultados/corridas.jsonl. generar_reporte.py lee solo ese archivo (y baseline.json)
para construir reporte_inference.html. No cambia la lógica del ejercicio: solo observa.
"""
import json
import pathlib
import time
from datetime import datetime

CARPETA = pathlib.Path(__file__).resolve().parent / "resultados"
CORRIDAS = CARPETA / "corridas.jsonl"
BASELINE_JSON = CARPETA / "baseline.json"

ACTIVO = True          # experimentos.py lo apaga mientras carga las definiciones
ORIGEN = "notebook"    # "notebook" | "experimentos"


def uso(usage) -> dict:
    """Los 4 términos de tokens de un objeto usage del SDK (o de un dict)."""
    g = (usage.get if isinstance(usage, dict) else lambda k, d=0: getattr(usage, k, d))
    return {
        "input": g("input_tokens", 0) or 0,
        "output": g("output_tokens", 0) or 0,
        "cache_write": g("cache_creation_input_tokens", 0) or 0,
        "cache_read": g("cache_read_input_tokens", 0) or 0,
    }


def _limpio(obj):
    """Convierte a algo serializable en JSON (usage del SDK, dataclasses, tuplas)."""
    if isinstance(obj, dict):
        return {str(k): _limpio(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_limpio(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _limpio(getattr(obj, k)) for k in obj.__dataclass_fields__}
    return str(obj)


def guardar(tipo: str, datos: dict) -> None:
    if not ACTIVO:
        return
    CARPETA.mkdir(exist_ok=True)
    linea = {"tipo": tipo, "origen": ORIGEN,
             "ts": datetime.now().isoformat(timespec="seconds"), **_limpio(datos)}
    with CORRIDAS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(linea, ensure_ascii=False) + "\n")


class capturar:
    """Envuelve un pipeline (contract -> {fields, calls, elapsed}) y guarda, por contrato,
    el uso de tokens de cada llamada. run_portfolio solo conserva el coste y el número de
    llamadas; el reporte necesita además los tokens. El resultado del pipeline no cambia."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.por_contrato = {}

    def __call__(self, contract):
        out = self.pipeline(contract)
        self.por_contrato[contract["id"]] = [
            {"model": m, **uso(u)} for m, u in out["calls"]]
        return out


def resumen_reporte(report: dict, captura: "capturar" = None) -> dict:
    filas = []
    for r in report["rows"]:
        fila = dict(r)
        if captura is not None:
            fila["uso"] = captura.por_contrato.get(r["id"], [])
        filas.append(fila)
    return {k: v for k, v in report.items() if k != "rows"} | {"rows": filas}


def guardar_reporte(tipo: str, report: dict, captura: "capturar" = None, **extra) -> None:
    guardar(tipo, {**extra, "reporte": resumen_reporte(report, captura)})


def guardar_baseline(report: dict, captura: "capturar" = None) -> None:
    """Persiste BASELINE para que el sprint y el reporte no repitan v0 (lo caro).
    Solo la primera medición fija la referencia: las siguientes corridas de v0 quedan en
    corridas.jsonl (sirven de control de variabilidad) pero no cambian la base del sprint."""
    if not ACTIVO or BASELINE_JSON.exists():
        return
    CARPETA.mkdir(exist_ok=True)
    BASELINE_JSON.write_text(
        json.dumps(_limpio(resumen_reporte(report, captura)), ensure_ascii=False, indent=1),
        encoding="utf-8")


def cargar_baseline() -> dict:
    return json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
