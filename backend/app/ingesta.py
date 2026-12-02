"""Módulo genérico de ingesta y normalización horaria de telemetría energética con Polars.

Diseñado para procesar archivos CSV de cualquier empresa cliente sin nombres fijos de sensores:
- Auto-detecta separador y mapea columnas de forma tolerante a mayúsculas y tildes.
- Limpia nulos, outliers no físicos de voltaje y ruido negativo en potencia.
- Normaliza automáticamente escalas de potencia activa (W / kW / MW -> kW) y reactiva
  usando verificación física (potencia aparente trifásica S = sqrt(3) * V_LL * I / 1000).
- Agrupa el consumo por hora y por sensor y exporta a Parquet optimizado.
"""

from __future__ import annotations

import math
import unicodedata
from pathlib import Path
from typing import Any

import polars as pl

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_OUTPUT_PATH = Path("data/processed/consumo_horario.parquet")

# Horario de Horas Punta estándar (18:00 - 22:59) y nocturno (00:00 - 05:59)
PEAK_HOURS = (18, 22)
NIGHT_HOURS = (0, 5)


def _norm(text: str) -> str:
    """Normaliza un nombre de columna a minúsculas sin tildes ni espacios extras."""
    nfkd = unicodedata.normalize("NFKD", text.strip().lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _detect_separator(csv_path: Path) -> str:
    """Detecta el separador de columnas inspeccionando la primera línea del CSV."""
    with open(csv_path, "rb") as f:
        header_bytes = f.readline()
    header = header_bytes.decode("utf-8", errors="replace")
    candidates = {",": header.count(","), ";": header.count(";"), "\t": header.count("\t")}
    best = max(candidates, key=candidates.get)
    return best if candidates[best] > 0 else ","


def _resolve_columns(raw_columns: list[str]) -> dict[str, str | None]:
    """Mapea de manera genérica las columnas del CSV al esquema canónico interno."""
    norm_map = {_norm(c): c for c in raw_columns}

    def find_first(patterns: list[tuple[str, ...]]) -> str | None:
        for req_tokens in patterns:
            for norm_col, orig_col in norm_map.items():
                if all(tok in norm_col for tok in req_tokens):
                    return orig_col
        return None

    mapping: dict[str, str | None] = {
        "fecha": find_first([("fecha",), ("date",)]),
        "hora": find_first([("hora",), ("time",)]),
        "timestamp": find_first([("timestamp",), ("fecha_hora",), ("datetime",)]),
        "tablero": find_first([("tablero",), ("area",), ("zona",), ("panel",), ("seccion",)]),
        "sensor": find_first([
            ("punto", "medicion"),
            ("sensor",),
            ("medidor",),
            ("equipo",),
            ("circuito",),
            ("carga",),
        ]),
        "dispositivo": find_first([("dispositivo",), ("device",), ("modelo",), ("analizador",)]),
        "potencia_activa": find_first([
            ("potencia", "activa"),
            ("active", "power"),
            ("kw",),
        ]),
        "potencia_reactiva": find_first([
            ("potencia", "reactiva"),
            ("reactive", "power"),
            ("kvar",),
        ]),
        "energia_activa_fwd": find_first([
            ("energia", "activa", "adelante"),
            ("energia", "activa", "import"),
            ("energia", "activa"),
            ("kwh",),
        ]),
        "energia_reactiva_fwd": find_first([
            ("energia", "reactiva", "adelante"),
            ("energia", "reactiva"),
            ("kvarh",),
        ]),
        "voltaje_rs": find_first([("voltaje", "rs"), ("voltaje", "ab"), ("v_rs",), ("voltage", "a")]),
        "voltaje_st": find_first([("voltaje", "st"), ("voltaje", "bc"), ("v_st",), ("voltage", "b")]),
        "voltaje_rt": find_first([("voltaje", "rt"), ("voltaje", "ca"), ("v_rt",), ("voltage", "c")]),
        "corriente_r": find_first([("corriente", "fase r"), ("corriente", "fase a"), ("i_r",), ("current", "a")]),
        "corriente_s": find_first([("corriente", "fase s"), ("corriente", "fase b"), ("i_s",), ("current", "b")]),
        "corriente_t": find_first([("corriente", "fase t"), ("corriente", "fase c"), ("i_t",), ("current", "c")]),
        "thd_v_a": find_first([("distorsion", "voltaje", "fase a"), ("thd", "v", "a")]),
        "thd_v_b": find_first([("distorsion", "voltaje", "fase b"), ("thd", "v", "b")]),
        "thd_v_c": find_first([("distorsion", "voltaje", "fase c"), ("thd", "v", "c")]),
        "thd_i_a": find_first([("distorsion", "corriente", "fase a"), ("thd", "i", "a")]),
        "thd_i_b": find_first([("distorsion", "corriente", "fase b"), ("thd", "i", "b")]),
        "thd_i_c": find_first([("distorsion", "corriente", "fase c"), ("thd", "i", "c")]),
    }

    if mapping["sensor"] is None:
        raise ValueError(f"No se pudo identificar la columna de sensor/punto de medición en: {raw_columns}")
    if mapping["potencia_activa"] is None and mapping["energia_activa_fwd"] is None:
        raise ValueError(f"No se encontró columna de potencia activa ni energía activa en: {raw_columns}")
    if mapping["timestamp"] is None and mapping["fecha"] is None:
        raise ValueError(f"No se encontró columna de fecha o timestamp en: {raw_columns}")

    return mapping


def _find_csv_files(source: Path) -> list[Path]:
    """Localiza uno o varios archivos CSV a ingerir."""
    if source.is_file():
        return [source]
    files = sorted(source.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No se encontraron archivos CSV en {source}")
    return files


def _build_base_lazyframe(csv_path: Path) -> tuple[pl.LazyFrame, dict[str, str | None]]:
    """Construye el LazyFrame estandarizado con limpieza de tipos y timestamps."""
    sep = _detect_separator(csv_path)
    lf_raw = pl.scan_csv(
        csv_path,
        separator=sep,
        infer_schema_length=10_000,
        try_parse_dates=True,
        ignore_errors=True,
    )
    raw_schema = lf_raw.collect_schema()
    colmap = _resolve_columns(raw_schema.names())

    # Construcción de columna timestamp unificada
    if colmap["timestamp"] is not None:
        ts_col = colmap["timestamp"]
        ts_dtype = raw_schema[ts_col]
        if isinstance(ts_dtype, pl.Datetime):
            ts_expr = pl.col(ts_col).cast(pl.Datetime("us"))
        else:
            ts_expr = pl.col(ts_col).cast(pl.String).str.to_datetime(strict=False)
    else:
        f_col = colmap["fecha"]
        h_col = colmap["hora"]
        f_dtype = raw_schema[f_col]
        fecha_expr = (
            pl.col(f_col)
            if f_dtype == pl.Date
            else pl.col(f_col).cast(pl.String).str.to_date(strict=False)
        )
        if h_col is not None:
            h_dtype = raw_schema[h_col]
            hora_expr = (
                pl.col(h_col)
                if h_dtype == pl.Time
                else pl.col(h_col).cast(pl.String).str.to_time(strict=False)
            )
            ts_expr = fecha_expr.dt.combine(hora_expr).cast(pl.Datetime("us"))
        else:
            ts_expr = fecha_expr.cast(pl.Datetime("us"))

    def float_col(key: str) -> pl.Expr:
        c = colmap[key]
        if c is None:
            return pl.lit(None, dtype=pl.Float64)
        return pl.col(c).cast(pl.Float64, strict=False)

    def str_col(key: str, default: str) -> pl.Expr:
        c = colmap[key]
        if c is None:
            return pl.lit(default, dtype=pl.String)
        return pl.col(c).cast(pl.String).str.strip_chars().fill_null(default)

    lf = lf_raw.select(
        ts_expr.alias("timestamp"),
        str_col("tablero", "General").alias("tablero"),
        str_col("sensor", "Sin_Nombre").alias("sensor"),
        str_col("dispositivo", "Desconocido").alias("dispositivo"),
        float_col("potencia_activa").alias("p_raw"),
        float_col("potencia_reactiva").alias("q_raw"),
        float_col("energia_activa_fwd").alias("e_activa_acum"),
        float_col("energia_reactiva_fwd").alias("e_reactiva_acum"),
        float_col("voltaje_rs").alias("v_rs"),
        float_col("voltaje_st").alias("v_st"),
        float_col("voltaje_rt").alias("v_rt"),
        float_col("corriente_r").alias("i_r"),
        float_col("corriente_s").alias("i_s"),
        float_col("corriente_t").alias("i_t"),
        float_col("thd_v_a").alias("thd_v_a"),
        float_col("thd_v_b").alias("thd_v_b"),
        float_col("thd_v_c").alias("thd_v_c"),
        float_col("thd_i_a").alias("thd_i_a"),
        float_col("thd_i_b").alias("thd_i_b"),
        float_col("thd_i_c").alias("thd_i_c"),
    ).filter(
        pl.col("timestamp").is_not_null()
        & pl.col("sensor").is_not_null()
        & (pl.col("sensor") != "")
        & pl.col("p_raw").is_not_null()
    )

    return lf, colmap


def _infer_sensor_calibration(lf: pl.LazyFrame) -> pl.DataFrame:
    """Infiere automáticamente por sensor:
    - Mediana de voltaje línea-línea (para filtrar outliers no físicos de voltaje).
    - Factor de escala de potencia activa (MW -> kW: x1000, W -> kW: /1000, kW -> x1)
      comparando P_raw contra la potencia aparente trifásica física S = sqrt(3)*V_LL*I/1000.
    - Factor de escala de potencia reactiva (VAr -> kVAr si excede 20x S_kVA).
    """
    sqrt3 = math.sqrt(3.0)

    stats = (
        lf.group_by(["tablero", "sensor"])
        .agg(
            pl.col("p_raw").abs().mean().alias("mean_abs_p"),
            pl.col("q_raw").abs().mean().alias("mean_abs_q"),
            pl.col("v_rs").median().alias("med_v_rs"),
            pl.col("v_st").median().alias("med_v_st"),
            pl.col("v_rt").median().alias("med_v_rt"),
            pl.col("i_r").abs().mean().alias("mean_i_r"),
            pl.col("i_s").abs().mean().alias("mean_i_s"),
            pl.col("i_t").abs().mean().alias("mean_i_t"),
        )
        .collect()
    )

    rows_out: list[dict[str, Any]] = []
    for r in stats.to_dicts():
        vs = [v for v in (r["med_v_rs"], r["med_v_st"], r["med_v_rt"]) if v is not None and v > 0]
        med_v = sum(vs) / len(vs) if vs else 0.0

        currents = [c for c in (r["mean_i_r"], r["mean_i_s"], r["mean_i_t"]) if c is not None and c >= 0]
        mean_i = sum(currents) / len(currents) if currents else 0.0

        s_kva = (sqrt3 * med_v * mean_i) / 1000.0 if (med_v > 0 and mean_i > 0) else 0.0
        mean_p = r["mean_abs_p"] or 0.0
        mean_q = r["mean_abs_q"] or 0.0

        # Auto-detección física de escala de potencia activa -> kW
        factor_p = 1.0
        unidad_p_detectada = "kW"
        if s_kva > 0.5 and mean_p > 0:
            ratio_p = mean_p / s_kva
            if ratio_p < 0.01:
                factor_p = 1000.0
                unidad_p_detectada = "MW"
            elif ratio_p > 50.0:
                factor_p = 0.001
                unidad_p_detectada = "W"

        # Auto-detección física de escala de potencia reactiva -> kVAr
        factor_q = 1.0
        unidad_q_detectada = "kVAr"
        if s_kva > 0.5 and mean_q > 0:
            ratio_q = mean_q / s_kva
            if ratio_q < 0.005:
                factor_q = 1000.0
                unidad_q_detectada = "MVAr"
            elif ratio_q > 20.0:
                factor_q = 0.001
                unidad_q_detectada = "VAr"

        # Techo de voltaje para descartar picos espurios (ej. 15,480 V en red 400 V)
        v_max_valido = med_v * 2.5 if med_v > 0 else 100_000.0

        rows_out.append(
            {
                "tablero": r["tablero"],
                "sensor": r["sensor"],
                "factor_escala_p": factor_p,
                "unidad_p_detectada": unidad_p_detectada,
                "factor_escala_q": factor_q,
                "unidad_q_detectada": unidad_q_detectada,
                "v_max_valido": v_max_valido,
            }
        )

    return pl.DataFrame(rows_out)


def run_ingesta(
    source_path: str | Path = DEFAULT_RAW_DIR,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Ejecuta el pipeline de ingesta completo y guarda consumo_horario.parquet."""
    source = Path(source_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    csv_files = _find_csv_files(source)
    lazy_frames: list[pl.LazyFrame] = []
    for csv_path in csv_files:
        lf_file, _ = _build_base_lazyframe(csv_path)
        lazy_frames.append(lf_file)

    lf_all = pl.concat(lazy_frames, how="vertical_relaxed")

    # 1. Calibración física automática por sensor (sin hardcodear nombres)
    cal_df = _infer_sensor_calibration(lf_all)
    cal_lf = cal_df.lazy()

    # 2. Normalización de unidades, limpieza de outliers y agregación horaria
    v_clean_rs = pl.when((pl.col("v_rs") > 0) & (pl.col("v_rs") <= pl.col("v_max_valido"))).then(pl.col("v_rs"))
    v_clean_st = pl.when((pl.col("v_st") > 0) & (pl.col("v_st") <= pl.col("v_max_valido"))).then(pl.col("v_st"))
    v_clean_rt = pl.when((pl.col("v_rt") > 0) & (pl.col("v_rt") <= pl.col("v_max_valido"))).then(pl.col("v_rt"))

    # Potencia activa normalizada en kW (clamping ruido negativo mínimo a 0)
    p_kw = pl.max_horizontal(pl.lit(0.0), pl.col("p_raw") * pl.col("factor_escala_p"))
    q_kvar = pl.col("q_raw") * pl.col("factor_escala_q")

    lf_clean = (
        lf_all.join(cal_lf, on=["tablero", "sensor"], how="left")
        .with_columns(
            pl.col("timestamp").dt.truncate("1h").alias("fecha_hora"),
            p_kw.alias("potencia_activa_kw"),
            q_kvar.alias("potencia_reactiva_kvar"),
            pl.mean_horizontal(v_clean_rs, v_clean_st, v_clean_rt).alias("voltaje_v"),
            pl.mean_horizontal(
                pl.col("i_r").abs(),
                pl.col("i_s").abs(),
                pl.col("i_t").abs(),
            ).alias("corriente_a"),
            pl.mean_horizontal(
                pl.when(pl.col("thd_v_a") > 0).then(pl.col("thd_v_a")),
                pl.when(pl.col("thd_v_b") > 0).then(pl.col("thd_v_b")),
                pl.when(pl.col("thd_v_c") > 0).then(pl.col("thd_v_c")),
            ).alias("thd_v"),
            pl.mean_horizontal(
                pl.when(pl.col("thd_i_a") > 0).then(pl.col("thd_i_a")),
                pl.when(pl.col("thd_i_b") > 0).then(pl.col("thd_i_b")),
                pl.when(pl.col("thd_i_c") > 0).then(pl.col("thd_i_c")),
            ).alias("thd_i"),
        )
    )

    # Agregación por hora y sensor
    # En una ventana de 1 hora, promedio(kW) * 1h = kWh (robusto ante minutos perdidos)
    df_hourly = (
        lf_clean.group_by(["fecha_hora", "tablero", "sensor"])
        .agg(
            pl.col("dispositivo").first().alias("dispositivo"),
            pl.col("unidad_p_detectada").first().alias("unidad_origen_p"),
            pl.col("factor_escala_p").first().alias("factor_escala_p"),
            pl.len().alias("lecturas_en_hora"),
            pl.col("potencia_activa_kw").mean().alias("consumo_kwh"),
            pl.col("potencia_activa_kw").mean().alias("potencia_kw_promedio"),
            pl.col("potencia_activa_kw").max().alias("potencia_kw_max"),
            pl.col("potencia_activa_kw").min().alias("potencia_kw_min"),
            pl.col("potencia_reactiva_kvar").median().alias("potencia_reactiva_kvar_promedio"),
            pl.col("voltaje_v").mean().alias("voltaje_promedio_v"),
            pl.col("corriente_a").mean().alias("corriente_promedio_a"),
            pl.col("thd_v").mean().alias("thd_voltaje_promedio"),
            pl.col("thd_i").mean().alias("thd_corriente_promedio"),
        )
        .with_columns(
            # Factor de potencia estimado = P / sqrt(P^2 + Q^2)
            pl.when(
                (pl.col("potencia_kw_promedio") > 0.01)
                & pl.col("potencia_reactiva_kvar_promedio").is_not_null()
            )
            .then(
                (
                    pl.col("potencia_kw_promedio")
                    / (
                        pl.col("potencia_kw_promedio").pow(2)
                        + pl.col("potencia_reactiva_kvar_promedio").pow(2)
                    ).sqrt()
                ).clip(0.0, 1.0)
            )
            .otherwise(None)
            .alias("factor_potencia_estimado"),
            pl.col("fecha_hora").dt.year().alias("anio"),
            pl.col("fecha_hora").dt.month().alias("mes"),
            pl.col("fecha_hora").dt.weekday().alias("dia_semana"),  # 1=Lunes .. 7=Domingo
            pl.col("fecha_hora").dt.hour().alias("hora"),
        )
        .with_columns(
            (pl.col("dia_semana") >= 6).alias("es_fin_de_semana"),
            pl.col("hora").is_between(PEAK_HOURS[0], PEAK_HOURS[1]).alias("es_hora_punta"),
            pl.col("hora").is_between(NIGHT_HOURS[0], NIGHT_HOURS[1]).alias("es_nocturno"),
        )
        .sort(["tablero", "sensor", "fecha_hora"])
        .collect()
    )

    df_hourly.write_parquet(output, compression="zstd")

    summary = {
        "archivos_procesados": [p.name for p in csv_files],
        "output_parquet": str(output),
        "filas_horarias": df_hourly.height,
        "tableros_detectados": df_hourly["tablero"].n_unique(),
        "sensores_detectados": df_hourly["sensor"].n_unique(),
        "fecha_min": str(df_hourly["fecha_hora"].min()),
        "fecha_max": str(df_hourly["fecha_hora"].max()),
        "calibracion_sensores": cal_df.select(
            ["tablero", "sensor", "unidad_p_detectada", "factor_escala_p", "unidad_q_detectada", "factor_escala_q"]
        ).to_dicts(),
    }
    return summary


if __name__ == "__main__":
    res = run_ingesta()
    print(f"[INGESTA OK] {res['filas_horarias']:,} filas horarias guardadas en {res['output_parquet']}")
    print(f"  Rango: {res['fecha_min']} -> {res['fecha_max']}")
    print(f"  Tableros: {res['tableros_detectados']} | Sensores: {res['sensores_detectados']}")
