"""API REST FastAPI para el motor SaaS B2B de análisis energético (Zeia Energy AI).

Endpoints principales:
- POST /upload-and-analyze : Recibe CSV de sensores y PDF de boleta, ejecuta el pipeline completo
                             (ingesta -> parser_recibo -> motor_ml) y devuelve el nuevo diagnóstico.
- GET  /diagnostico        : Devuelve data/processed/diagnostico_empresa.json (Gerente / Bot).
- GET  /series-tiempo      : Devuelve datos horarios agrupados por sensor desde Parquet (Ingeniero).
"""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import polars as pl
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from backend.app.ingesta import DEFAULT_OUTPUT_PATH as PARQUET_PATH
from backend.app.ingesta import run_ingesta
from backend.app.motor_ml import DEFAULT_OUTPUT_PATH as DIAGNOSTICO_PATH
from backend.app.motor_ml import run_motor_ml
from backend.app.parser_recibo import DEFAULT_FX_PEN_PER_USD
from backend.app.parser_recibo import DEFAULT_OUTPUT_PATH as TARIFA_PATH
from backend.app.parser_recibo import run_parser_recibos

UPLOADS_DIR = Path("data/uploads")
CHUNK_SIZE = 1024 * 1024  # 1 MB streaming chunks para soportar CSVs pesados (>500 MB)

app = FastAPI(
    title="Zeia Energy AI - B2B Energy Analytics Engine",
    description=(
        "Motor SaaS B2B 100% open-source de análisis energético, detección de anomalías "
        "(IsolationForest), pronóstico de demanda (LightGBM) y auditoría tarifaria."
    ),
    version="1.0.0",
)

# CORS habilitado para conectar con frontend (React/Next/Vite) y bot conversacional
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _save_upload_streaming(upload: UploadFile, dest_path: Path) -> int:
    """Guarda un archivo subido en disco por bloques para evitar alto uso de RAM."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    with open(dest_path, "wb") as out_file:
        while True:
            chunk = await upload.read(CHUNK_SIZE)
            if not chunk:
                break
            out_file.write(chunk)
            total_bytes += len(chunk)
    await upload.close()
    return total_bytes


def _execute_full_pipeline(
    csv_path: Path,
    pdf_path: Path,
    fx_pen_per_usd: float,
) -> dict[str, Any]:
    """Ejecuta el pipeline síncrono completo (Polars + PyMuPDF + Sklearn/LightGBM)."""
    run_ingesta(source_path=csv_path, output_path=PARQUET_PATH)
    run_parser_recibos(
        source_path=pdf_path,
        output_path=TARIFA_PATH,
        fx_pen_per_usd=fx_pen_per_usd,
    )
    return run_motor_ml(
        parquet_path=PARQUET_PATH,
        tarifa_path=TARIFA_PATH,
        output_path=DIAGNOSTICO_PATH,
    )


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirige la raíz directamente a la documentación interactiva Swagger UI (/docs)."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Sistema"])
def health_check() -> dict[str, Any]:
    """Verifica el estado del servicio y la disponibilidad de artefactos procesados."""
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "artefactos_listos": {
            "consumo_horario_parquet": PARQUET_PATH.exists(),
            "tarifa_actual_json": TARIFA_PATH.exists(),
            "diagnostico_empresa_json": DIAGNOSTICO_PATH.exists(),
        },
    }


@app.post("/upload-and-analyze", tags=["Pipeline"])
async def upload_and_analyze(
    csv_file: UploadFile = File(..., description="Archivo CSV de telemetría energética por sensor"),
    pdf_file: UploadFile = File(..., description="Archivo PDF de boleta/factura eléctrica"),
    tipo_cambio_pen_usd: float = Form(
        DEFAULT_FX_PEN_PER_USD,
        description="Tipo de cambio referencial S/ por USD para consolidación financiera",
    ),
) -> dict[str, Any]:
    """Recibe un CSV de sensores y un PDF de boleta, ejecuta el pipeline completo y devuelve el diagnóstico."""
    csv_name = csv_file.filename or "telemetria.csv"
    pdf_name = pdf_file.filename or "boleta.pdf"

    if not csv_name.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="El archivo de telemetría debe tener extensión .csv")
    if not pdf_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="El archivo de boleta debe tener extensión .pdf")
    if tipo_cambio_pen_usd <= 0:
        raise HTTPException(status_code=400, detail="tipo_cambio_pen_usd debe ser mayor a 0")

    job_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    job_dir = UPLOADS_DIR / job_id
    saved_csv = job_dir / Path(csv_name).name
    saved_pdf = job_dir / Path(pdf_name).name

    try:
        csv_bytes = await _save_upload_streaming(csv_file, saved_csv)
        pdf_bytes = await _save_upload_streaming(pdf_file, saved_pdf)

        if csv_bytes == 0:
            raise HTTPException(status_code=400, detail="El archivo CSV está vacío.")
        if pdf_bytes == 0:
            raise HTTPException(status_code=400, detail="El archivo PDF está vacío.")

        diagnostico = await run_in_threadpool(
            _execute_full_pipeline,
            saved_csv,
            saved_pdf,
            tipo_cambio_pen_usd,
        )
        return diagnostico
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Error al procesar la estructura de los archivos: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error interno ejecutando el pipeline: {exc}") from exc
    finally:
        # Limpieza del directorio temporal del upload para no acumular archivos pesados en disco
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)


@app.get("/diagnostico", tags=["Gerente y Bot"])
def get_diagnostico() -> dict[str, Any]:
    """Devuelve el diagnóstico ejecutivo generado en data/processed/diagnostico_empresa.json."""
    if not DIAGNOSTICO_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No existe un diagnóstico procesado todavía. Suba archivos en POST /upload-and-analyze.",
        )
    try:
        return json.loads(DIAGNOSTICO_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo leer diagnostico_empresa.json: {exc}") from exc


def _build_series_tiempo_payload(
    tablero: str | None,
    sensor: str | None,
    fecha_inicio: str | None,
    fecha_fin: str | None,
    ultimos_dias: int | None,
    agregacion: Literal["horaria", "diaria"],
) -> dict[str, Any]:
    """Lee consumo_horario.parquet con Polars y devuelve las series agrupadas por sensor."""
    lf = pl.scan_parquet(PARQUET_PATH)

    if tablero:
        lf = lf.filter(pl.col("tablero") == tablero)
    if sensor:
        lf = lf.filter(pl.col("sensor") == sensor)

    if fecha_inicio:
        try:
            dt_ini = datetime.fromisoformat(fecha_inicio)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="fecha_inicio debe usar formato ISO (YYYY-MM-DD)") from exc
        lf = lf.filter(pl.col("fecha_hora") >= dt_ini)

    if fecha_fin:
        try:
            dt_fin = datetime.fromisoformat(fecha_fin)
            if len(fecha_fin) == 10:
                dt_fin = dt_fin + timedelta(days=1) - timedelta(seconds=1)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="fecha_fin debe usar formato ISO (YYYY-MM-DD)") from exc
        lf = lf.filter(pl.col("fecha_hora") <= dt_fin)

    df = lf.collect()
    if df.is_empty():
        return {
            "agregacion": agregacion,
            "total_sensores": 0,
            "total_registros": 0,
            "rango_fechas": {"inicio": None, "fin": None},
            "sensores": [],
        }

    if ultimos_dias is not None and ultimos_dias > 0:
        max_dt = df["fecha_hora"].max()
        cutoff = max_dt - timedelta(days=ultimos_dias)
        df = df.filter(pl.col("fecha_hora") >= cutoff)

    if agregacion == "diaria":
        df = (
            df.with_columns(pl.col("fecha_hora").dt.truncate("1d").alias("fecha_hora"))
            .group_by(["tablero", "sensor", "fecha_hora"])
            .agg(
                pl.col("dispositivo").first().alias("dispositivo"),
                pl.col("consumo_kwh").sum().alias("consumo_kwh"),
                pl.col("potencia_kw_promedio").mean().alias("potencia_kw_promedio"),
                pl.col("potencia_kw_max").max().alias("potencia_kw_max"),
                pl.col("potencia_reactiva_kvar_promedio").mean().alias("potencia_reactiva_kvar_promedio"),
                pl.col("voltaje_promedio_v").mean().alias("voltaje_promedio_v"),
                pl.col("corriente_promedio_a").mean().alias("corriente_promedio_a"),
                pl.col("factor_potencia_estimado").median().alias("factor_potencia_estimado"),
            )
        )

    df = df.sort(["tablero", "sensor", "fecha_hora"])

    def _round_list(series: pl.Series, decimals: int = 2) -> list[float | None]:
        return [round(float(v), decimals) if v is not None else None for v in series.to_list()]

    sensores_out: list[dict[str, Any]] = []
    for key, grp in df.group_by(["tablero", "sensor"], maintain_order=True):
        tab_name, sen_name = key
        consumo_total = float(grp["consumo_kwh"].sum() or 0.0)
        prom_kw = float(grp["potencia_kw_promedio"].mean() or 0.0)
        pico_kw = float(grp["potencia_kw_max"].max() or 0.0)
        v_prom = grp["voltaje_promedio_v"].mean()
        i_prom = grp["corriente_promedio_a"].mean()
        fp_med = grp["factor_potencia_estimado"].median()
        ultimo_kw = float(grp["potencia_kw_promedio"].tail(1).item() or 0.0)

        sensores_out.append(
            {
                "tablero": tab_name,
                "sensor": sen_name,
                "dispositivo": grp["dispositivo"][0] if "dispositivo" in grp.columns else None,
                "total_puntos": grp.height,
                "resumen_unifilar": {
                    "consumo_total_kwh": round(consumo_total, 2),
                    "potencia_promedio_kw": round(prom_kw, 2),
                    "potencia_pico_max_kw": round(pico_kw, 2),
                    "ultima_lectura_kw": round(ultimo_kw, 2),
                    "voltaje_promedio_v": round(float(v_prom), 2) if v_prom is not None else None,
                    "corriente_promedio_a": round(float(i_prom), 2) if i_prom is not None else None,
                    "factor_potencia_mediano": round(float(fp_med), 3) if fp_med is not None else None,
                },
                "series": {
                    "timestamps": grp["fecha_hora"].dt.strftime("%Y-%m-%dT%H:%M:%S").to_list(),
                    "consumo_kwh": _round_list(grp["consumo_kwh"], 2),
                    "potencia_kw_max": _round_list(grp["potencia_kw_max"], 2),
                    "potencia_reactiva_kvar": _round_list(grp["potencia_reactiva_kvar_promedio"], 2),
                    "voltaje_v": _round_list(grp["voltaje_promedio_v"], 2),
                    "corriente_a": _round_list(grp["corriente_promedio_a"], 2),
                    "factor_potencia": _round_list(grp["factor_potencia_estimado"], 3),
                },
            }
        )

    return {
        "agregacion": agregacion,
        "total_sensores": len(sensores_out),
        "total_registros": df.height,
        "rango_fechas": {
            "inicio": str(df["fecha_hora"].min()),
            "fin": str(df["fecha_hora"].max()),
        },
        "sensores": sensores_out,
    }


@app.get("/series-tiempo", tags=["Ingeniero"])
async def get_series_tiempo(
    tablero: str | None = Query(None, description="Filtrar por tablero/área exacta"),
    sensor: str | None = Query(None, description="Filtrar por nombre de sensor/punto de medición"),
    fecha_inicio: str | None = Query(None, description="Fecha inicial ISO (YYYY-MM-DD)"),
    fecha_fin: str | None = Query(None, description="Fecha final ISO (YYYY-MM-DD)"),
    ultimos_dias: int | None = Query(None, ge=1, le=365, description="Devolver solo los últimos N días"),
    agregacion: Literal["horaria", "diaria"] = Query("horaria", description="Granularidad de la serie"),
) -> dict[str, Any]:
    """Devuelve los datos horarios (o diarios) agrupados por sensor para gráficos y diagrama unifilar."""
    if not PARQUET_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No existen series procesadas todavía. Suba archivos en POST /upload-and-analyze.",
        )
    return await run_in_threadpool(
        _build_series_tiempo_payload,
        tablero,
        sensor,
        fecha_inicio,
        fecha_fin,
        ultimos_dias,
        agregacion,
    )
