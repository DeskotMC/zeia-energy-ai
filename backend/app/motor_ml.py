"""Motor genérico de Machine Learning y Diagnóstico Financiero Energético.

Combina:
1. Inferencia automática de jerarquía eléctrica por tablero (evita doble conteo sin hardcodear nombres).
2. Detección de anomalías con Scikit-Learn (IsolationForest) por sensor:
   - Consumo fantasma nocturno (00:00 - 05:59)
   - Picos atípicos (con foco en Horas Punta 18:00 - 22:59)
   - Caídas operativas anómalas
3. Pronóstico de consumo horario para los próximos 7 días (168 horas) con LightGBM.
4. Cruce financiero con tarifa_actual.json y exportación de data/processed/diagnostico_empresa.json.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

DEFAULT_PARQUET_PATH = Path("data/processed/consumo_horario.parquet")
DEFAULT_TARIFA_PATH = Path("data/processed/tarifa_actual.json")
DEFAULT_OUTPUT_PATH = Path("data/processed/diagnostico_empresa.json")

DIAS_SEMANA_ES = {
    1: "Lunes",
    2: "Martes",
    3: "Miércoles",
    4: "Jueves",
    5: "Viernes",
    6: "Sábado",
    7: "Domingo",
}


def _infer_meter_hierarchy(df: pl.DataFrame) -> pl.DataFrame:
    """Infiere automáticamente sensores activos y jerarquía padre/hijo por tablero.

    Heurística genérica (sin nombres fijos):
    - Un sensor es activo si su consumo total en el periodo > 1 kWh.
    - Dentro de cada tablero con >= 2 sensores activos, si el sensor de mayor consumo
      concentra >= 75% de la suma de los demás sensores del mismo tablero, se marca como
      medidor agregado (alimentador principal del tablero) y los demás como submedidores.
    - Los medidores top-level (no solapados) se usan para totales de planta, pronóstico
      y ahorro financiero sin doble conteo.
    """
    sensor_totals = (
        df.group_by(["tablero", "sensor"])
        .agg(
            pl.col("consumo_kwh").sum().alias("total_kwh"),
            pl.col("consumo_kwh").mean().alias("promedio_kw"),
            pl.col("potencia_kw_max").max().alias("pico_max_kw"),
            pl.col("factor_potencia_estimado").median().alias("fp_mediano"),
            pl.len().alias("horas_registradas"),
        )
        .sort(["tablero", "total_kwh"], descending=[False, True])
    )

    records: list[dict[str, Any]] = []
    for tablero, grp in sensor_totals.group_by("tablero", maintain_order=True):
        tablero_name = tablero[0] if isinstance(tablero, tuple) else tablero
        rows = grp.sort("total_kwh", descending=True).to_dicts()
        active_rows = [r for r in rows if (r["total_kwh"] or 0.0) > 1.0]

        has_parent = False
        parent_sensor = None
        if len(active_rows) >= 2:
            top = active_rows[0]
            others_sum = sum(r["total_kwh"] for r in active_rows[1:])
            if others_sum > 0 and (top["total_kwh"] / others_sum) >= 0.75:
                has_parent = True
                parent_sensor = top["sensor"]

        for r in rows:
            is_active = (r["total_kwh"] or 0.0) > 1.0
            if not is_active:
                rol = "inactivo_respaldo"
                is_top_level = False
            elif has_parent:
                if r["sensor"] == parent_sensor:
                    rol = "alimentador_principal_tablero"
                    is_top_level = True
                else:
                    rol = "submedidor_circuito"
                    is_top_level = False
            else:
                rol = "circuito_independiente"
                is_top_level = True

            records.append(
                {
                    "tablero": tablero_name,
                    "sensor": r["sensor"],
                    "activo": is_active,
                    "rol_inferido": rol,
                    "es_top_level": is_top_level,
                    "total_kwh": round(float(r["total_kwh"] or 0.0), 2),
                    "promedio_kw": round(float(r["promedio_kw"] or 0.0), 2),
                    "pico_max_kw": round(float(r["pico_max_kw"] or 0.0), 2),
                    "fp_mediano": round(float(r["fp_mediano"]), 3) if r["fp_mediano"] is not None else None,
                    "horas_registradas": int(r["horas_registradas"]),
                }
            )

    return pl.DataFrame(records)


def _detect_anomalies_per_sensor(
    df: pl.DataFrame,
    hierarchy_df: pl.DataFrame,
    contamination: float = 0.03,
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """Entrena un IsolationForest por cada sensor activo y clasifica las anomalías."""
    active_keys = hierarchy_df.filter(pl.col("activo")).select(["tablero", "sensor", "es_top_level", "rol_inferido"]).to_dicts()

    anomaly_frames: list[pl.DataFrame] = []
    sensor_summaries: list[dict[str, Any]] = []

    for meta in active_keys:
        tablero = meta["tablero"]
        sensor = meta["sensor"]
        es_top = bool(meta["es_top_level"])

        sub = df.filter((pl.col("tablero") == tablero) & (pl.col("sensor") == sensor)).sort("fecha_hora")
        if sub.height < 48:
            continue

        # Baseline robusto por (hora, es_fin_de_semana) para este sensor
        baseline = sub.group_by(["hora", "es_fin_de_semana"]).agg(
            pl.col("consumo_kwh").median().alias("base_kwh"),
            (pl.col("consumo_kwh").quantile(0.75) - pl.col("consumo_kwh").quantile(0.25)).alias("iqr_kwh"),
            pl.col("potencia_kw_max").median().alias("base_max_kw"),
            pl.col("potencia_kw_max").quantile(0.90).alias("p90_max_kw"),
        )

        # Piso nocturno típico (percentil 25 entre 00:00 y 05:59)
        night_series = sub.filter(pl.col("es_nocturno"))["consumo_kwh"]
        p25_nocturno = float(night_series.quantile(0.25)) if night_series.len() > 0 else 0.0
        med_nocturno = float(night_series.median()) if night_series.len() > 0 else 0.0
        day_series = sub.filter(~pl.col("es_nocturno"))["consumo_kwh"]
        med_diurno = float(day_series.median()) if day_series.len() > 0 else 0.0

        sub_feat = (
            sub.join(baseline, on=["hora", "es_fin_de_semana"], how="left")
            .with_columns(
                (
                    (pl.col("consumo_kwh") - pl.col("base_kwh"))
                    / pl.max_horizontal(pl.col("iqr_kwh"), pl.lit(0.5))
                ).alias("z_robusto"),
                (
                    pl.col("consumo_kwh") / pl.max_horizontal(pl.col("base_kwh"), pl.lit(0.5))
                ).alias("ratio_base"),
                (pl.col("hora") * (2.0 * math.pi / 24.0)).sin().alias("sin_hora"),
                (pl.col("hora") * (2.0 * math.pi / 24.0)).cos().alias("cos_hora"),
                (pl.col("dia_semana") * (2.0 * math.pi / 7.0)).sin().alias("sin_dia"),
                (pl.col("dia_semana") * (2.0 * math.pi / 7.0)).cos().alias("cos_dia"),
                pl.col("es_fin_de_semana").cast(pl.Float64).alias("fin_sem_num"),
                pl.col("potencia_reactiva_kvar_promedio").fill_null(0.0).alias("q_clean"),
            )
        )

        feature_cols = [
            "consumo_kwh",
            "potencia_kw_max",
            "q_clean",
            "z_robusto",
            "ratio_base",
            "sin_hora",
            "cos_hora",
            "sin_dia",
            "cos_dia",
            "fin_sem_num",
        ]
        X = sub_feat.select(feature_cols).to_numpy()
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        iso = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )
        preds = iso.fit_predict(X_scaled)
        scores = iso.decision_function(X_scaled)  # Más negativo = más anómalo

        sub_scored = sub_feat.with_columns(
            pl.Series("es_anomalia_if", preds == -1),
            pl.Series("anomaly_score", scores),
            pl.lit(es_top).alias("es_top_level"),
            pl.lit(p25_nocturno).alias("p25_nocturno"),
        )

        # Clasificación de negocio sobre los registros marcados por IsolationForest
        tipo_expr = (
            pl.when(~pl.col("es_anomalia_if"))
            .then(pl.lit("normal"))
            .when(
                pl.col("es_nocturno")
                & (pl.col("consumo_kwh") > pl.max_horizontal(pl.col("base_kwh") * 1.25, pl.col("p25_nocturno") + 1.0))
            )
            .then(pl.lit("consumo_fantasma_nocturno"))
            .when(
                (pl.col("consumo_kwh") > pl.col("base_kwh") * 1.25)
                | (pl.col("potencia_kw_max") > pl.col("p90_max_kw") * 1.15)
            )
            .then(pl.lit("pico_atipico"))
            .when(pl.col("consumo_kwh") < pl.col("base_kwh") * 0.50)
            .then(pl.lit("caida_anormal"))
            .otherwise(pl.lit("desviacion_menor"))
        )

        sub_classified = sub_scored.with_columns(
            tipo_expr.alias("tipo_anomalia"),
            pl.max_horizontal(pl.lit(0.0), pl.col("consumo_kwh") - pl.col("base_kwh")).alias("exceso_kwh"),
            pl.max_horizontal(pl.lit(0.0), pl.col("potencia_kw_max") - pl.col("base_max_kw")).alias("exceso_kw"),
        )

        anoms = sub_classified.filter(
            pl.col("tipo_anomalia").is_in(["consumo_fantasma_nocturno", "pico_atipico", "caida_anormal"])
        ).select(
            [
                "fecha_hora",
                "tablero",
                "sensor",
                "es_top_level",
                "es_nocturno",
                "es_hora_punta",
                "consumo_kwh",
                "base_kwh",
                "exceso_kwh",
                "potencia_kw_max",
                "base_max_kw",
                "exceso_kw",
                "anomaly_score",
                "tipo_anomalia",
            ]
        )
        anomaly_frames.append(anoms)

        # Resumen por sensor
        fantasmas = anoms.filter(pl.col("tipo_anomalia") == "consumo_fantasma_nocturno")
        picos = anoms.filter(pl.col("tipo_anomalia") == "pico_atipico")
        picos_hp = picos.filter(pl.col("es_hora_punta"))

        ratio_noct_diurno = (med_nocturno / med_diurno) if med_diurno > 0.5 else 0.0

        sensor_summaries.append(
            {
                "tablero": tablero,
                "sensor": sensor,
                "es_top_level": es_top,
                "rol_inferido": meta["rol_inferido"],
                "eventos_fantasma_nocturno": fantasmas.height,
                "exceso_fantasma_kwh": round(float(fantasmas["exceso_kwh"].sum() or 0.0), 2),
                "eventos_pico_atipico": picos.height,
                "eventos_pico_en_hora_punta": picos_hp.height,
                "exceso_pico_hp_kw_promedio": round(float(picos_hp["exceso_kw"].mean() or 0.0), 2) if picos_hp.height > 0 else 0.0,
                "exceso_pico_hp_kw_max": round(float(picos_hp["exceso_kw"].max() or 0.0), 2) if picos_hp.height > 0 else 0.0,
                "carga_nocturna_mediana_kw": round(med_nocturno, 2),
                "carga_diurna_mediana_kw": round(med_diurno, 2),
                "ratio_nocturno_vs_diurno": round(ratio_noct_diurno, 3),
                "alerta_standby_cronico": bool(med_nocturno >= 5.0 and ratio_noct_diurno >= 0.35),
            }
        )

    all_anoms = pl.concat(anomaly_frames, how="vertical") if anomaly_frames else pl.DataFrame()
    return all_anoms, sensor_summaries


def _train_and_forecast_7d(
    df: pl.DataFrame,
    hierarchy_df: pl.DataFrame,
    costo_kwh_usd: float,
    fx_pen_usd: float,
) -> dict[str, Any]:
    """Entrena un modelo LightGBM sobre la serie horaria consolidada (top-level)
    y predice las próximas 168 horas (7 días) de forma recursiva.
    """
    top_keys = hierarchy_df.filter(pl.col("es_top_level")).select(["tablero", "sensor"])
    df_site = (
        df.join(top_keys, on=["tablero", "sensor"], how="inner")
        .group_by("fecha_hora")
        .agg(
            pl.col("consumo_kwh").sum().alias("consumo_total_kwh"),
            pl.col("potencia_kw_max").sum().alias("potencia_pico_kw"),
            pl.len().alias("n_alimentadores"),
        )
        .sort("fecha_hora")
    )

    # Reindexado a grilla horaria continua para garantizar lags exactos (24h, 48h, 168h)
    min_ts = df_site["fecha_hora"].min()
    max_ts = df_site["fecha_hora"].max()
    grid = pl.DataFrame({"fecha_hora": pl.datetime_range(min_ts, max_ts, interval="1h", eager=True)})
    ts_df = (
        grid.join(df_site, on="fecha_hora", how="left")
        .with_columns(
            pl.col("consumo_total_kwh").interpolate().forward_fill().backward_fill(),
            pl.col("potencia_pico_kw").interpolate().forward_fill().backward_fill(),
        )
    )

    # Features temporales y autorregresivas
    feat_df = (
        ts_df.with_columns(
            pl.col("fecha_hora").dt.hour().alias("hora"),
            pl.col("fecha_hora").dt.weekday().alias("dia_semana"),
            pl.col("fecha_hora").dt.day().alias("dia_mes"),
            pl.col("fecha_hora").dt.month().alias("mes"),
            (pl.col("fecha_hora").dt.weekday() >= 6).cast(pl.Int8).alias("es_fin_de_semana"),
            pl.col("fecha_hora").dt.hour().is_between(18, 22).cast(pl.Int8).alias("es_hora_punta"),
            (pl.col("fecha_hora").dt.hour() * (2.0 * math.pi / 24.0)).sin().alias("sin_hora"),
            (pl.col("fecha_hora").dt.hour() * (2.0 * math.pi / 24.0)).cos().alias("cos_hora"),
            (pl.col("fecha_hora").dt.weekday() * (2.0 * math.pi / 7.0)).sin().alias("sin_dia"),
            (pl.col("fecha_hora").dt.weekday() * (2.0 * math.pi / 7.0)).cos().alias("cos_dia"),
            pl.col("consumo_total_kwh").shift(24).alias("lag_24h"),
            pl.col("consumo_total_kwh").shift(48).alias("lag_48h"),
            pl.col("consumo_total_kwh").shift(168).alias("lag_168h"),
            pl.col("consumo_total_kwh").shift(1).rolling_mean(24).alias("roll_mean_24h"),
            pl.col("consumo_total_kwh").shift(1).rolling_std(24).alias("roll_std_24h"),
            pl.col("consumo_total_kwh").shift(1).rolling_mean(168).alias("roll_mean_168h"),
        )
        .drop_nulls(subset=["lag_168h", "roll_mean_168h"])
    )

    feature_cols = [
        "hora",
        "dia_semana",
        "dia_mes",
        "mes",
        "es_fin_de_semana",
        "es_hora_punta",
        "sin_hora",
        "cos_hora",
        "sin_dia",
        "cos_dia",
        "lag_24h",
        "lag_48h",
        "lag_168h",
        "roll_mean_24h",
        "roll_std_24h",
        "roll_mean_168h",
    ]

    X_all = feat_df.select(feature_cols).to_numpy()
    y_all = feat_df["consumo_total_kwh"].to_numpy()

    # Validación temporal out-of-sample (últimos 7 días = 168 horas)
    val_horizon = min(168, max(24, len(y_all) // 10))
    X_train, X_val = X_all[:-val_horizon], X_all[-val_horizon:]
    y_train, y_val = y_all[:-val_horizon], y_all[-val_horizon:]

    lgb_params = {
        "n_estimators": 350,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "subsample_for_bin": 50_000,
        "min_child_samples": 20,
        "colsample_bytree": 0.85,
        "subsample": 0.85,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1,
    }

    val_model = lgb.LGBMRegressor(**lgb_params)
    val_model.fit(X_train, y_train)
    y_val_pred = np.clip(val_model.predict(X_val), 0.0, None)

    mae = float(mean_absolute_error(y_val, y_val_pred))
    rmse = float(math.sqrt(mean_squared_error(y_val, y_val_pred)))
    r2 = float(r2_score(y_val, y_val_pred))
    wmape = float(np.sum(np.abs(y_val - y_val_pred)) / max(np.sum(np.abs(y_val)), 1e-6) * 100.0)
    nonzero_mask = y_val > 1.0
    mape = float(np.mean(np.abs((y_val[nonzero_mask] - y_val_pred[nonzero_mask]) / y_val[nonzero_mask])) * 100.0) if np.any(nonzero_mask) else 0.0

    # Reentrenamiento final con todo el histórico disponible
    final_model = lgb.LGBMRegressor(**lgb_params)
    final_model.fit(X_all, y_all)

    # Pronóstico recursivo de las próximas 168 horas (7 días)
    history = list(ts_df["consumo_total_kwh"].to_list())
    last_dt: datetime = ts_df["fecha_hora"].max()

    # Factor promedio pico horario vs consumo medio horario para estimar pico kW diario
    ratio_pico_med = ts_df.select(
        (pl.col("potencia_pico_kw") / pl.max_horizontal(pl.col("consumo_total_kwh"), pl.lit(1.0))).median()
    ).item()
    factor_pico_kw = float(np.clip(ratio_pico_med if ratio_pico_med is not None else 1.08, 1.0, 1.35))

    hourly_preds: list[dict[str, Any]] = []
    for step in range(1, 169):
        next_dt = last_dt + timedelta(hours=step)
        hora = next_dt.hour
        dia_sem = next_dt.isoweekday()  # 1=Lun .. 7=Dom
        dia_mes = next_dt.day
        mes = next_dt.month
        es_fin = 1 if dia_sem >= 6 else 0
        es_hp = 1 if 18 <= hora <= 22 else 0

        lag_24 = history[-24]
        lag_48 = history[-48]
        lag_168 = history[-168]
        last_24 = history[-24:]
        last_168 = history[-168:]

        row_x = np.array(
            [
                [
                    hora,
                    dia_sem,
                    dia_mes,
                    mes,
                    es_fin,
                    es_hp,
                    math.sin(hora * 2.0 * math.pi / 24.0),
                    math.cos(hora * 2.0 * math.pi / 24.0),
                    math.sin(dia_sem * 2.0 * math.pi / 7.0),
                    math.cos(dia_sem * 2.0 * math.pi / 7.0),
                    lag_24,
                    lag_48,
                    lag_168,
                    float(np.mean(last_24)),
                    float(np.std(last_24)),
                    float(np.mean(last_168)),
                ]
            ]
        )
        pred_kwh = max(0.0, float(final_model.predict(row_x)[0]))
        history.append(pred_kwh)

        hourly_preds.append(
            {
                "fecha": next_dt.strftime("%Y-%m-%d"),
                "dia_semana": DIAS_SEMANA_ES[dia_sem],
                "hora": hora,
                "es_hora_punta": bool(es_hp),
                "consumo_predicho_kwh": pred_kwh,
            }
        )

    pred_df = pl.DataFrame(hourly_preds)
    daily_df = (
        pred_df.group_by(["fecha", "dia_semana"], maintain_order=True)
        .agg(
            pl.col("consumo_predicho_kwh").sum().alias("consumo_kwh"),
            pl.col("consumo_predicho_kwh").max().alias("max_horario_kwh"),
            pl.col("consumo_predicho_kwh").filter(pl.col("es_hora_punta")).max().alias("pico_hp_kwh"),
        )
        .sort("fecha")
    )

    pronostico_diario: list[dict[str, Any]] = []
    for r in daily_df.to_dicts():
        kwh = float(r["consumo_kwh"])
        pico_kw = float((r["pico_hp_kwh"] or r["max_horario_kwh"] or 0.0) * factor_pico_kw)
        costo_usd = kwh * costo_kwh_usd
        pronostico_diario.append(
            {
                "fecha": r["fecha"],
                "dia_semana": r["dia_semana"],
                "consumo_estimado_kwh": round(kwh, 2),
                "demanda_pico_hp_estimada_kw": round(pico_kw, 2),
                "costo_energia_estimado_usd": round(costo_usd, 2),
                "costo_energia_estimado_pen": round(costo_usd * fx_pen_usd, 2),
            }
        )

    total_7d_kwh = sum(d["consumo_estimado_kwh"] for d in pronostico_diario)
    total_7d_usd = sum(d["costo_energia_estimado_usd"] for d in pronostico_diario)

    return {
        "modelo": "LightGBM Regressor (recursivo 168h)",
        "metricas_validacion_7d": {
            "mae_kwh": round(mae, 2),
            "rmse_kwh": round(rmse, 2),
            "wmape_pct": round(wmape, 2),
            "mape_pct": round(mape, 2),
            "r2": round(r2, 4),
        },
        "total_7_dias": {
            "consumo_estimado_kwh": round(total_7d_kwh, 2),
            "costo_marginal_estimado_usd": round(total_7d_usd, 2),
            "costo_marginal_estimado_pen": round(total_7d_usd * fx_pen_usd, 2),
            "pico_maximo_hp_esperado_kw": round(max(d["demanda_pico_hp_estimada_kw"] for d in pronostico_diario), 2),
        },
        "pronostico_diario": pronostico_diario,
    }


def run_motor_ml(
    parquet_path: str | Path = DEFAULT_PARQUET_PATH,
    tarifa_path: str | Path = DEFAULT_TARIFA_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Ejecuta detección de anomalías, pronóstico 7 días, cruce tarifario y exporta diagnostico_empresa.json."""
    df = pl.read_parquet(parquet_path)
    tarifa = json.loads(Path(tarifa_path).read_text(encoding="utf-8"))

    fx = float(tarifa.get("tipo_cambio_referencial_pen_usd") or 3.75)
    vig = tarifa["tarifa_efectiva_vigente"]
    recibo = tarifa["recibo_vigente"]

    costo_kwh_usd = float(vig["costo_marginal_kwh_con_igv_usd"])
    costo_kwh_pen = float(vig["costo_marginal_kwh_con_igv_pen"])
    costo_demanda_hp_usd_kw = float(vig["costo_demanda_hp_con_igv_usd_kw"])
    costo_demanda_hp_pen_kw = float(vig["costo_demanda_hp_con_igv_pen_kw"])
    penalidad_reactiva_prom_pen = float(vig.get("penalidad_reactiva_mensual_promedio_pen") or 0.0)
    penalidad_reactiva_prom_usd = float(vig.get("penalidad_reactiva_mensual_promedio_usd") or 0.0)

    # Duración del periodo analizado en meses (para anualizar/mensualizar con exactitud)
    fecha_min = df["fecha_hora"].min()
    fecha_max = df["fecha_hora"].max()
    dias_periodo = max(1.0, (fecha_max - fecha_min).total_seconds() / 86400.0)
    meses_periodo = dias_periodo / 30.0

    # 1. Inferencia automática de jerarquía (cero nombres hardcodeados)
    hierarchy_df = _infer_meter_hierarchy(df)
    top_df = hierarchy_df.filter(pl.col("es_top_level"))
    total_site_kwh = float(top_df["total_kwh"].sum() or 0.0)
    consumo_mensual_prom_kwh = total_site_kwh / meses_periodo

    # Ranking de áreas (Tableros) usando solo medidores top-level (sin doble conteo)
    area_ranking_raw = (
        top_df.group_by("tablero")
        .agg(
            pl.col("total_kwh").sum().alias("consumo_total_kwh"),
            pl.col("pico_max_kw").max().alias("pico_max_kw"),
            pl.col("fp_mediano").median().alias("fp_mediano"),
        )
        .sort("consumo_total_kwh", descending=True)
        .to_dicts()
    )

    areas_desglose: list[dict[str, Any]] = []
    for a in area_ranking_raw:
        kwh = float(a["consumo_total_kwh"])
        kwh_mes = kwh / meses_periodo
        pct = (kwh / total_site_kwh * 100.0) if total_site_kwh > 0 else 0.0
        costo_mes_usd = kwh_mes * costo_kwh_usd
        # Submedidores relevantes dentro de este tablero
        subs = (
            hierarchy_df.filter((pl.col("tablero") == a["tablero"]) & (pl.col("rol_inferido") == "submedidor_circuito"))
            .sort("total_kwh", descending=True)
            .head(5)
            .to_dicts()
        )
        areas_desglose.append(
            {
                "area_tablero": a["tablero"],
                "consumo_periodo_kwh": round(kwh, 2),
                "consumo_mensual_promedio_kwh": round(kwh_mes, 2),
                "participacion_pct": round(pct, 2),
                "costo_energia_mensual_estimado_usd": round(costo_mes_usd, 2),
                "costo_energia_mensual_estimado_pen": round(costo_mes_usd * fx, 2),
                "pico_maximo_kw": round(float(a["pico_max_kw"] or 0.0), 2),
                "factor_potencia_mediano": round(float(a["fp_mediano"]), 3) if a["fp_mediano"] is not None else None,
                "principales_subcargas": [
                    {
                        "sensor": s["sensor"],
                        "consumo_mensual_promedio_kwh": round(s["total_kwh"] / meses_periodo, 2),
                        "pico_max_kw": s["pico_max_kw"],
                    }
                    for s in subs
                ],
            }
        )

    area_mayor_gasto = areas_desglose[0] if areas_desglose else {}

    # 2. Detección de anomalías (IsolationForest)
    anoms_df, sensor_anom_summaries = _detect_anomalies_per_sensor(df, hierarchy_df, contamination=0.03)

    # Anomalías en alimentadores top-level (para valoración financiera sin doble conteo)
    anoms_top = anoms_df.filter(pl.col("es_top_level")) if anoms_df.height > 0 else pl.DataFrame()
    fantasma_top = anoms_top.filter(pl.col("tipo_anomalia") == "consumo_fantasma_nocturno") if anoms_top.height > 0 else pl.DataFrame()
    picos_top = anoms_top.filter(pl.col("tipo_anomalia") == "pico_atipico") if anoms_top.height > 0 else pl.DataFrame()
    picos_hp_top = picos_top.filter(pl.col("es_hora_punta")) if picos_top.height > 0 else pl.DataFrame()

    # Totales globales de anomalías (todos los sensores)
    n_fantasma_total = anoms_df.filter(pl.col("tipo_anomalia") == "consumo_fantasma_nocturno").height if anoms_df.height > 0 else 0
    n_picos_total = anoms_df.filter(pl.col("tipo_anomalia") == "pico_atipico").height if anoms_df.height > 0 else 0
    n_picos_hp_total = anoms_df.filter((pl.col("tipo_anomalia") == "pico_atipico") & pl.col("es_hora_punta")).height if anoms_df.height > 0 else 0
    n_caidas_total = anoms_df.filter(pl.col("tipo_anomalia") == "caida_anormal").height if anoms_df.height > 0 else 0

    # Top sensores con mayor consumo fantasma nocturno (priorizando submedidores específicos si existen, o todos)
    top_sensores_fantasma = sorted(
        [s for s in sensor_anom_summaries if s["exceso_fantasma_kwh"] > 0],
        key=lambda x: x["exceso_fantasma_kwh"],
        reverse=True,
    )[:6]

    # Top sensores con alerta de standby crónico nocturno
    sensores_standby_cronico = sorted(
        [s for s in sensor_anom_summaries if s["alerta_standby_cronico"]],
        key=lambda x: x["carga_nocturna_mediana_kw"],
        reverse=True,
    )[:6]

    # Top eventos de picos atípicos en Hora Punta (más críticos económicamente)
    top_picos_hp_eventos: list[dict[str, Any]] = []
    if anoms_df.height > 0:
        hp_events = (
            anoms_df.filter((pl.col("tipo_anomalia") == "pico_atipico") & pl.col("es_hora_punta"))
            .sort("exceso_kw", descending=True)
            .head(8)
            .to_dicts()
        )
        for ev in hp_events:
            top_picos_hp_eventos.append(
                {
                    "fecha_hora": str(ev["fecha_hora"]),
                    "tablero": ev["tablero"],
                    "sensor": ev["sensor"],
                    "es_alimentador_principal": bool(ev["es_top_level"]),
                    "potencia_max_observada_kw": round(float(ev["potencia_kw_max"]), 2),
                    "potencia_esperada_kw": round(float(ev["base_max_kw"]), 2),
                    "exceso_kw": round(float(ev["exceso_kw"]), 2),
                }
            )

    # Sensores con menor factor de potencia (para ubicar exactamente dónde compensar reactiva)
    sensores_bajo_fp = (
        hierarchy_df.filter(pl.col("activo") & pl.col("fp_mediano").is_not_null() & (pl.col("fp_mediano") < 0.92))
        .sort("fp_mediano")
        .head(6)
        .select(["tablero", "sensor", "fp_mediano", "promedio_kw", "rol_inferido"])
        .to_dicts()
    )

    # 3. Valoración económica de ahorros (conservadora y sin doble conteo)
    # Palanca A: Consumo fantasma nocturno anómalo (IsolationForest sobre top-level)
    exceso_fantasma_periodo_kwh = float(fantasma_top["exceso_kwh"].sum() or 0.0) if fantasma_top.height > 0 else 0.0
    exceso_fantasma_mensual_kwh = exceso_fantasma_periodo_kwh / meses_periodo
    ahorro_fantasma_mensual_usd = exceso_fantasma_mensual_kwh * costo_kwh_usd

    # Palanca B: Recorte de picos atípicos en Hora Punta (Peak Shaving conservador = 50% del exceso p90 observado en HP top-level)
    if picos_hp_top.height > 0:
        # Agregamos por fecha_hora para ver cuánto exceso simultáneo ocurrió en HP
        hp_simultaneo = (
            picos_hp_top.group_by("fecha_hora")
            .agg(pl.col("exceso_kw").sum().alias("exceso_hp_kw"))
        )
        exceso_hp_tipico_kw = float(hp_simultaneo["exceso_hp_kw"].quantile(0.75) or 0.0)
        kw_recortables_conservador = round(exceso_hp_tipico_kw * 0.50, 2)
    else:
        exceso_hp_tipico_kw = 0.0
        kw_recortables_conservador = 0.0
    ahorro_picos_hp_mensual_usd = kw_recortables_conservador * costo_demanda_hp_usd_kw

    # Palanca C: Eliminación de penalidad por exceso de energía reactiva inductiva (directo de boletas)
    ahorro_reactiva_mensual_usd = penalidad_reactiva_prom_usd

    # Oportunidad adicional (informativa, separada): reducción conservadora del 15% sobre carga standby nocturna crónica
    standby_top_kw = sum(
        s["carga_nocturna_mediana_kw"]
        for s in sensor_anom_summaries
        if s["es_top_level"] and s["alerta_standby_cronico"]
    )
    oportunidad_standby_mensual_kwh = standby_top_kw * 6.0 * 30.0 * 0.15  # 6h/noche * 30d * 15% reducible
    oportunidad_standby_mensual_usd = oportunidad_standby_mensual_kwh * costo_kwh_usd

    ahorro_total_mensual_usd = ahorro_fantasma_mensual_usd + ahorro_picos_hp_mensual_usd + ahorro_reactiva_mensual_usd
    ahorro_total_mensual_pen = ahorro_total_mensual_usd * fx
    ahorro_total_anual_usd = ahorro_total_mensual_usd * 12.0
    ahorro_total_anual_pen = ahorro_total_anual_usd * fx

    gasto_mensual_vigente_usd = float(vig.get("gasto_mensual_vigente_consolidado_usd") or 0.0)
    ahorro_pct_factura = (ahorro_total_mensual_usd / gasto_mensual_vigente_usd * 100.0) if gasto_mensual_vigente_usd > 0 else 0.0

    # 4. Pronóstico de próximos 7 días con LightGBM
    prediccion_7d = _train_and_forecast_7d(df, hierarchy_df, costo_kwh_usd=costo_kwh_usd, fx_pen_usd=fx)

    # 5. Recomendaciones accionables priorizadas
    recomendaciones: list[dict[str, Any]] = []
    if ahorro_picos_hp_mensual_usd > 0:
        recomendaciones.append(
            {
                "prioridad": 1,
                "categoria": "Gestion_Demanda_Hora_Punta",
                "titulo": "Implementar recorte de picos (Peak Shaving) entre 18:00 y 22:59",
                "detalle": (
                    f"Se detectaron {n_picos_hp_total} eventos de picos atípicos en Hora Punta. "
                    f"Cada kW de demanda coincidente cuesta USD {costo_demanda_hp_usd_kw:.2f}/mes (S/ {costo_demanda_hp_pen_kw:.2f}/mes) "
                    f"entre Potencia HP, Peaje Principal y VAD. Escalonar el arranque de cargas en '{area_mayor_gasto.get('area_tablero', 'área principal')}' "
                    f"para recortar ~{kw_recortables_conservador:.1f} kW genera un ahorro estimado de USD {ahorro_picos_hp_mensual_usd:,.2f}/mes."
                ),
                "ahorro_mensual_estimado_usd": round(ahorro_picos_hp_mensual_usd, 2),
            }
        )
    if ahorro_fantasma_mensual_usd > 0:
        top_f_names = ", ".join(s["sensor"] for s in top_sensores_fantasma[:3]) or "sensores principales"
        extra_standby_txt = (
            f" (con potencial adicional de ~USD {oportunidad_standby_mensual_usd:,.2f}/mes si se optimiza 15% de la carga base nocturna crónica)"
            if oportunidad_standby_mensual_usd > 0
            else ""
        )
        recomendaciones.append(
            {
                "prioridad": 2,
                "categoria": "Consumo_Fantasma_Nocturno",
                "titulo": "Automatizar apagado nocturno (00:00–05:59) y auditar encendidos fuera de horario",
                "detalle": (
                    f"IsolationForest detectó {n_fantasma_total} horas anómalas nocturnas ({exceso_fantasma_mensual_kwh:,.1f} kWh/mes evitables en alimentadores principales), "
                    f"concentradas en: {top_f_names}. Corregir estos encendidos atípicos ahorra ~USD {ahorro_fantasma_mensual_usd:,.2f}/mes{extra_standby_txt}."
                ),
                "ahorro_mensual_estimado_usd": round(ahorro_fantasma_mensual_usd, 2),
            }
        )
    if ahorro_reactiva_mensual_usd > 0:
        low_fp_names = ", ".join(f"{s['sensor']} (FP={s['fp_mediano']})" for s in sensores_bajo_fp[:3]) or "tableros inductivos"
        recomendaciones.append(
            {
                "prioridad": 3,
                "categoria": "Compensacion_Energia_Reactiva",
                "titulo": "Instalar o recalibrar banco automático de condensadores",
                "detalle": (
                    f"La empresa paga penalidades recurrentes por exceso de energía reactiva inductiva "
                    f"(promedio S/ {penalidad_reactiva_prom_pen:,.2f}/mes = USD {penalidad_reactiva_prom_usd:,.2f}/mes c/IGV). "
                    f"Los puntos con menor factor de potencia mediano en telemetría son: {low_fp_names}."
                ),
                "ahorro_mensual_estimado_usd": round(ahorro_reactiva_mensual_usd, 2),
            }
        )
    var_precio = vig.get("variacion_precio_energia_periodo_pct")
    if var_precio is not None and var_precio >= 25.0:
        recomendaciones.append(
            {
                "prioridad": 4,
                "categoria": "Riesgo_Contractual_Tarifario",
                "titulo": f"Revisar cláusula de indexación o renegociar PPA (alza de +{var_precio:.1f}% en energía)",
                "detalle": (
                    f"El precio unitario de la energía subió {var_precio:.1f}% entre {tarifa['periodo_historico']['desde']} y {tarifa['periodo_historico']['hasta']}, "
                    f"llevando el costo marginal vigente a USD {costo_kwh_usd:.4f}/kWh (S/ {costo_kwh_pen:.4f}/kWh c/IGV). "
                    "Esta alza duplica el retorno (ROI) de cualquier proyecto de eficiencia energética y justifica evaluar renegociación contractual."
                ),
                "ahorro_mensual_estimado_usd": None,
            }
        )

    recomendaciones.sort(key=lambda r: (r["ahorro_mensual_estimado_usd"] is None, -(r["ahorro_mensual_estimado_usd"] or 0.0)))
    for idx, rec in enumerate(recomendaciones, start=1):
        rec["prioridad"] = idx

    # 6. Construcción del JSON ejecutivo final
    diagnostico: dict[str, Any] = {
        "metadata": {
            "generado_en": datetime.now(timezone.utc).isoformat(),
            "empresa": recibo.get("cliente"),
            "punto_suministro": recibo.get("punto_suministro"),
            "proveedor_electrico": recibo.get("proveedor"),
            "periodo_telemetria": {
                "inicio": str(fecha_min),
                "fin": str(fecha_max),
                "dias_analizados": round(dias_periodo, 1),
            },
            "tarifa_aplicada_periodo": vig.get("periodo"),
            "tipo_cambio_pen_usd": fx,
            "sensores_activos": int(hierarchy_df.filter(pl.col("activo")).height),
            "sensores_inactivos": int(hierarchy_df.filter(~pl.col("activo")).height),
            "alimentadores_top_level_inferidos": top_df.select(["tablero", "sensor", "rol_inferido"]).to_dicts(),
        },
        "resumen_ejecutivo": {
            "titular": (
                f"El área de mayor gasto es '{area_mayor_gasto.get('area_tablero', 'N/A')}' "
                f"({area_mayor_gasto.get('participacion_pct', 0):.1f}% del consumo). "
                f"Se identificó un ahorro directo estimado de USD {ahorro_total_mensual_usd:,.2f}/mes "
                f"(S/ {ahorro_total_mensual_pen:,.2f}/mes | USD {ahorro_total_anual_usd:,.2f}/año) "
                f"mediante control de picos en Hora Punta, eliminación de anomalías nocturnas y compensación reactiva."
            ),
            "consumo_mensual_promedio_telemetria_kwh": round(consumo_mensual_prom_kwh, 2),
            "gasto_mensual_vigente_boleta_usd": round(gasto_mensual_vigente_usd, 2),
            "gasto_mensual_vigente_boleta_pen": round(gasto_mensual_vigente_usd * fx, 2),
            "costo_marginal_vigente_kwh_usd": round(costo_kwh_usd, 5),
            "costo_marginal_vigente_kwh_pen": round(costo_kwh_pen, 5),
            "ahorro_mensual_estimado_usd": round(ahorro_total_mensual_usd, 2),
            "ahorro_mensual_estimado_pen": round(ahorro_total_mensual_pen, 2),
            "ahorro_anual_estimado_usd": round(ahorro_total_anual_usd, 2),
            "ahorro_anual_estimado_pen": round(ahorro_total_anual_pen, 2),
            "porcentaje_ahorro_sobre_factura_vigente": round(ahorro_pct_factura, 2),
        },
        "area_mayor_gasto": {
            "area_principal": area_mayor_gasto,
            "ranking_todas_las_areas": areas_desglose,
        },
        "anomalias_detectadas": {
            "modelo": "Scikit-Learn IsolationForest (por sensor activo, contamination=3%)",
            "resumen_conteos": {
                "total_horas_fantasma_nocturno": n_fantasma_total,
                "total_horas_pico_atipico": n_picos_total,
                "total_picos_en_hora_punta": n_picos_hp_total,
                "total_caidas_operativas_anormales": n_caidas_total,
                "exceso_fantasma_nocturno_top_level_kwh_mes": round(exceso_fantasma_mensual_kwh, 2),
            },
            "top_sensores_consumo_fantasma_nocturno": [
                {
                    "tablero": s["tablero"],
                    "sensor": s["sensor"],
                    "es_alimentador_principal": s["es_top_level"],
                    "eventos_detectados": s["eventos_fantasma_nocturno"],
                    "exceso_periodo_kwh": s["exceso_fantasma_kwh"],
                    "exceso_mensual_kwh": round(s["exceso_fantasma_kwh"] / meses_periodo, 2),
                    "costo_mensual_desperdicio_usd": round((s["exceso_fantasma_kwh"] / meses_periodo) * costo_kwh_usd, 2),
                }
                for s in top_sensores_fantasma
            ],
            "sensores_con_standby_nocturno_cronico": [
                {
                    "tablero": s["tablero"],
                    "sensor": s["sensor"],
                    "es_alimentador_principal": s["es_top_level"],
                    "carga_nocturna_mediana_kw": s["carga_nocturna_mediana_kw"],
                    "carga_diurna_mediana_kw": s["carga_diurna_mediana_kw"],
                    "ratio_nocturno_vs_diurno": s["ratio_nocturno_vs_diurno"],
                }
                for s in sensores_standby_cronico
            ],
            "top_picos_atipicos_hora_punta": top_picos_hp_eventos,
        },
        "penalidades_y_calidad_energia": {
            "penalidad_reactiva_inductiva_mensual_promedio_pen": penalidad_reactiva_prom_pen,
            "penalidad_reactiva_inductiva_mensual_promedio_usd": penalidad_reactiva_prom_usd,
            "penalidad_reactiva_acumulada_periodo_pen": vig.get("penalidad_reactiva_acumulada_periodo_pen"),
            "sensores_con_bajo_factor_potencia": sensores_bajo_fp,
            "variacion_precio_energia_periodo_pct": var_precio,
            "potencia_contratada_hp_kw": recibo["consumo_y_demanda"].get("potencia_contratada_hp_kw"),
            "demanda_coincidente_ultimo_mes_kw": recibo["consumo_y_demanda"].get("demanda_mensual_coincidente_kw"),
        },
        "ahorro_estimado": {
            "total_mensual_usd": round(ahorro_total_mensual_usd, 2),
            "total_mensual_pen": round(ahorro_total_mensual_pen, 2),
            "total_anual_usd": round(ahorro_total_anual_usd, 2),
            "total_anual_pen": round(ahorro_total_anual_pen, 2),
            "desglose_por_palanca": [
                {
                    "palanca": "Consumo fantasma nocturno (anomalías IsolationForest)",
                    "base_calculo": f"{exceso_fantasma_mensual_kwh:.1f} kWh/mes evitables × USD {costo_kwh_usd:.4f}/kWh",
                    "ahorro_mensual_usd": round(ahorro_fantasma_mensual_usd, 2),
                    "ahorro_mensual_pen": round(ahorro_fantasma_mensual_usd * fx, 2),
                    "ahorro_anual_usd": round(ahorro_fantasma_mensual_usd * 12.0, 2),
                },
                {
                    "palanca": "Recorte de picos atípicos en Hora Punta (Peak Shaving 50% conservador)",
                    "base_calculo": f"{kw_recortables_conservador:.1f} kW recortables × USD {costo_demanda_hp_usd_kw:.2f}/kW-mes (Potencia HP + Peaje Principal + VAD)",
                    "ahorro_mensual_usd": round(ahorro_picos_hp_mensual_usd, 2),
                    "ahorro_mensual_pen": round(ahorro_picos_hp_mensual_usd * fx, 2),
                    "ahorro_anual_usd": round(ahorro_picos_hp_mensual_usd * 12.0, 2),
                },
                {
                    "palanca": "Eliminación de penalidad por exceso de energía reactiva inductiva",
                    "base_calculo": f"Promedio facturado en {tarifa['cantidad_recibos_procesados']} boletas (c/IGV)",
                    "ahorro_mensual_usd": round(ahorro_reactiva_mensual_usd, 2),
                    "ahorro_mensual_pen": round(ahorro_reactiva_mensual_usd * fx, 2),
                    "ahorro_anual_usd": round(ahorro_reactiva_mensual_usd * 12.0, 2),
                },
            ],
            "oportunidad_adicional_no_incluida_en_total": {
                "concepto": "Optimización conservadora (15%) de carga base nocturna crónica en alimentadores con alto standby",
                "kwh_mensuales_potenciales": round(oportunidad_standby_mensual_kwh, 2),
                "ahorro_mensual_potencial_usd": round(oportunidad_standby_mensual_usd, 2),
                "ahorro_anual_potencial_usd": round(oportunidad_standby_mensual_usd * 12.0, 2),
            },
        },
        "prediccion_proximos_7_dias": prediccion_7d,
        "recomendaciones_accionables": recomendaciones,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(diagnostico, indent=2, ensure_ascii=False), encoding="utf-8")
    return diagnostico


if __name__ == "__main__":
    diag = run_motor_ml()
    res = diag["resumen_ejecutivo"]
    print(f"[MOTOR ML OK] Diagnóstico exportado en {DEFAULT_OUTPUT_PATH}")
    print(f"  {res['titular']}")
    print(f"  Pronóstico 7d LightGBM MAPE: {diag['prediccion_proximos_7_dias']['metricas_validacion_7d']['mape_pct']}%")
