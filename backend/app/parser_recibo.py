"""Módulo genérico de extracción de tarifas y penalidades desde boletas eléctricas PDF con PyMuPDF.

Diseñado para funcionar con cualquier empresa cliente:
- Extrae metadatos del suministro, periodo de facturación, potencia contratada y demandas.
- Extrae costos unitarios de energía (HP / HFP / promedio), potencia, peajes regulados (Principal,
  Secundario, VAD), otros cargos (FOSE, LER, FISE) y penalidades (energía reactiva inductiva/capacitiva,
  excesos de potencia y energía).
- Si recibe una carpeta con múltiples boletas, las ordena cronológicamente, toma la más reciente
  como tarifa vigente y adjunta el histórico para detectar variaciones tarifarias.
- Guarda el resultado estructurado en data/processed/tarifa_actual.json.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_OUTPUT_PATH = Path("data/processed/tarifa_actual.json")
DEFAULT_FX_PEN_PER_USD = 3.75  # Tipo de cambio referencial S/ por USD (configurable)

SPANISH_MONTHS: dict[str, int] = {
    "enero": 1, "ene": 1,
    "febrero": 2, "feb": 2,
    "marzo": 3, "mar": 3,
    "abril": 4, "abr": 4,
    "mayo": 5, "may": 5,
    "junio": 6, "jun": 6,
    "julio": 7, "jul": 7,
    "agosto": 8, "ago": 8,
    "setiembre": 9, "septiembre": 9, "set": 9, "sep": 9,
    "octubre": 10, "oct": 10,
    "noviembre": 11, "nov": 11,
    "diciembre": 12, "dic": 12,
}


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _to_float(val: str | None) -> float | None:
    if val is None:
        return None
    cleaned = val.strip().replace(",", "")
    if not cleaned or cleaned == "-":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_period(text: str, filename: str) -> tuple[str | None, int | None, int | None]:
    """Identifica el periodo (texto, año, mes) desde el contenido o el nombre del archivo."""
    # 1. Buscar "Mes: Setiembre 2026" o "Periodo: ..."
    m = re.search(
        r"(?:Mes|Per[ií]odo)\s*[:\-]\s*([A-Za-zÁÉÍÓÚáéíóúñÑ]+)\s+(\d{4})",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        mes_txt = m.group(1)
        anio = int(m.group(2))
        mes_num = SPANISH_MONTHS.get(_strip_accents(mes_txt).lower())
        return f"{mes_txt.capitalize()} {anio}", anio, mes_num

    # 2. Fallback: nombre de archivo ej. "SET 2026 - ..."
    m_fn = re.search(r"([A-Za-z]{3,10})\s*(\d{4})", filename, flags=re.IGNORECASE)
    if m_fn:
        mes_txt = m_fn.group(1)
        anio = int(m_fn.group(2))
        mes_num = SPANISH_MONTHS.get(_strip_accents(mes_txt).lower())
        if mes_num is not None:
            return f"{mes_txt.capitalize()} {anio}", anio, mes_num

    return None, None, None


def _extract_table_line(text: str, label_regex: str) -> dict[str, Any] | None:
    """Extrae una fila tabular genérica del formato:
    <Concepto>  <Cantidad>  <Unidad>  <Precio Unitario>  <Unidad Precio>  <Facturado>
    """
    pattern = (
        rf"(?im)^\s*(?:[#\d]+\s+)?({label_regex})\s+"
        rf"([\d,]+\.\d+|[\d,]+)\s+"
        rf"(MWh|kWh|kW|kVArh|kVARh|-)\s+"
        rf"([\d,]+\.\d+|[\d,]+)\s+"
        rf"((?:US\$|USD|S/\.?|ctm\.?\s*S/\.?)\s*/\s*(?:MWh|kWh|kW|kVArh|kVarh)|-)\s+"
        rf"([\d,]+\.\d+|[\d,]+)"
    )
    m = re.search(pattern, text)
    if not m:
        return None
    cantidad = _to_float(m.group(2))
    precio_unit = _to_float(m.group(4))
    facturado = _to_float(m.group(6))
    return {
        "concepto": m.group(1).strip(),
        "cantidad": cantidad,
        "unidad_cantidad": m.group(3).strip(),
        "precio_unitario": precio_unit,
        "unidad_precio": re.sub(r"\s+", " ", m.group(5).strip()),
        "facturado": facturado,
    }


def _convert_energy_unit_to_kwh(precio: float | None, unidad: str | None) -> float | None:
    """Convierte un precio unitario de energía (MWh, kWh, ctm/kWh) a unidad por kWh."""
    if precio is None or not unidad:
        return None
    u = _strip_accents(unidad.lower()).replace(" ", "")
    if "ctm" in u and "kwh" in u:
        return precio / 100.0
    if "/mwh" in u:
        return precio / 1000.0
    if "/kwh" in u:
        return precio
    return precio


def _convert_reactive_unit_to_kvarh(precio: float | None, unidad: str | None) -> float | None:
    """Convierte precio de energía reactiva (ctm/kVArh o /kVArh) a moneda por kVArh."""
    if precio is None or not unidad:
        return None
    u = _strip_accents(unidad.lower()).replace(" ", "")
    if "ctm" in u:
        return precio / 100.0
    return precio


def parse_single_pdf(pdf_path: Path, fx_pen_per_usd: float = DEFAULT_FX_PEN_PER_USD) -> dict[str, Any]:
    """Extrae información estructurada de una sola boleta PDF."""
    doc = pymupdf.open(pdf_path)
    pages_text = [page.get_text("text", sort=True) for page in doc]
    doc.close()
    text = "\n".join(pages_text)

    periodo_str, anio, mes = _parse_period(text, pdf_path.name)

    # Identificación de cliente, suministro y proveedor
    m_cliente = re.search(r"Facturaci[oó]n al Cliente\s*:\s*(.+)", text, flags=re.IGNORECASE)
    if not m_cliente:
        m_cliente = re.search(r"Cliente\s*:\s*(.+)", text, flags=re.IGNORECASE)
    cliente = m_cliente.group(1).strip() if m_cliente else "Empresa Cliente"

    m_suministro = re.search(r"Punto de Suministro\s*:\s*(\S+)", text, flags=re.IGNORECASE)
    if not m_suministro:
        m_suministro = re.search(r"(?:Suministro|N[°º]\s*Cuenta|Cliente)\s*[:#]\s*(\d{5,})", text, flags=re.IGNORECASE)
    suministro = m_suministro.group(1).strip() if m_suministro else None

    m_brg = re.search(r"BRG\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    brg = m_brg.group(1).strip() if m_brg else None

    m_web = re.search(r"([a-z0-9\-]+\.[a-z]{2,}(?:\.[a-z]{2,})?)", text, flags=re.IGNORECASE)
    proveedor = m_web.group(1).strip() if m_web else None

    # Información contractual y de demanda
    def search_num(regex: str) -> float | None:
        m = re.search(regex, text, flags=re.IGNORECASE)
        return _to_float(m.group(1)) if m else None

    pot_contratada_hp = search_num(r"Potencia Contratada en HP\s*:\s*([\d,]+\.?\d*)")
    pot_contratada_hfp = search_num(r"Potencia Contratada en HFP\s*:\s*([\d,]+\.?\d*)")
    demanda_max_hp = search_num(r"Demanda M[aá]xima en HP\s*\(kW\)\s*:\s*([\d,]+\.?\d*)")
    demanda_max_hfp = search_num(r"Demanda M[aá]xima en HFP\s*\(kW\)\s*:\s*([\d,]+\.?\d*)")
    demanda_coincidente = search_num(r"Demanda Mensual Coincidente\s*\(kW\)\s*:\s*([\d,]+\.?\d*)")
    energia_brg_mwh = search_num(r"Energ[ií]a Activa\s*-\s*BRG\s*\(MWh\)\s*:\s*([\d,]+\.?\d*)")
    factor_carga = search_num(r"Factor de carga del mes\s*:\s*([\d,]+\.?\d*)")

    # Fechas de pico
    def search_peak_ts(regex: str) -> str | None:
        m = re.search(regex, text, flags=re.IGNORECASE)
        return m.group(1).strip() if m else None

    fecha_dem_max_hp = search_peak_ts(r"Demanda M[aá]xima en HP\s*\(kW\)\s*:\s*[\d,]+\.?\d*\s+(\d{1,2}/\d{2}/\d{4}\s+\d{2}:\d{2})")
    fecha_dem_coinc = search_peak_ts(r"Demanda Mensual Coincidente\s*\(kW\)\s*:\s*[\d,]+\.?\d*\s+(\d{1,2}/\d{2}/\d{4}\s+\d{2}:\d{2})")

    # Líneas tabulares: Energía y Potencia (USD)
    energia_hp = _extract_table_line(text, r"Horas\s+Punta\s*\(HP\)")
    energia_hfp = _extract_table_line(text, r"Horas\s+Fuera\s+de\s+Punta\s*\(HFP\)")
    exceso_e_hp = _extract_table_line(text, r"Exceso\s+en\s+HP")
    exceso_e_hfp = _extract_table_line(text, r"Exceso\s+en\s+HFP")
    subtotal_energia = _extract_table_line(text, r"Sub\s+Total\s+Energ[ií]a")

    potencia_hp = _extract_table_line(text, r"Potencia\s+HP")
    exceso_p_hp = _extract_table_line(text, r"Exceso\s+de\s+Potencia\s+HP")
    exceso_p_hfp = _extract_table_line(text, r"Exceso\s+de\s+Potencia\s+HFP")

    # Peajes y cargos regulados (S/)
    peaje_principal = _extract_table_line(text, r"Peaje\s+Principal")
    peaje_ad15 = _extract_table_line(text, r"Peaje\s+Secundario\s*\(AD15-MT\)")
    peaje_ad6 = _extract_table_line(text, r"Peaje\s+Secundario\s*\(AD6-MT\)")
    vad_hp = _extract_table_line(text, r"VAD\s*-\s*Horas\s+Punta")
    vad_hfp = _extract_table_line(text, r"VAD\s*-\s*Horas\s+Fuera\s+de\s+Punta")
    reactiva_inductiva = _extract_table_line(text, r"Exceso\s+de\s+Energ[ií]a\s+Reactiva\s+Inductiva")
    reactiva_capacitiva = _extract_table_line(text, r"Exceso\s+de\s+Energ[ií]a\s+Reactiva\s+Capacitiva")

    # Otros cargos (FOSE, LER, FISE)
    m_fose = re.search(r"FOSE\s+[\d,]+\.\d+\s+[\d,]+\.\d+\s+[\d,]+\.\d+\s+([\d,]+\.\d+)", text)
    fose_subtotal_pen = _to_float(m_fose.group(1)) if m_fose else 0.0

    m_ler = re.search(r"(?m)^\s*LER\s+([\d,]+(?:\.\d+)?)\s+([\d,]+\.\d+)\s+([\d,]+\.\d+)", text)
    ler_precio_pen_mwh = _to_float(m_ler.group(2)) if m_ler else 0.0
    ler_total_pen = _to_float(m_ler.group(3)) if m_ler else 0.0

    m_fise = re.search(r"(?m)^\s*FISE\s+([\d,]+(?:\.\d+)?)\s+([\d,]+\.\d+)\s+([\d,]+\.\d+)", text)
    fise_precio_ctm_kwh = _to_float(m_fise.group(2)) if m_fise else 0.0
    fise_total_pen = _to_float(m_fise.group(3)) if m_fise else 0.0

    # Totales finales
    total_usd = search_num(r"Total a pagar\s+US\$\s+([\d,]+\.\d+)")
    if total_usd is None:
        total_usd = search_num(r"Total\s+US\$\s+([\d,]+\.\d+)")
    total_pen = search_num(r"Total a pagar\s+S/\s+([\d,]+\.\d+)")
    if total_pen is None:
        total_pen = search_num(r"Total\s+S/\.?\s+([\d,]+\.\d+)")

    igv_pct = search_num(r"IGV\s*\((\d+(?:\.\d+)?)%\)") or 18.0
    igv_factor = 1.0 + (igv_pct / 100.0)

    # Cálculo de costos unitarios normalizados (sin IGV y con IGV)
    # 1) Energía USD/kWh (usamos el costo efectivo facturado/cantidad si está disponible)
    def effective_energy_usd_kwh(item: dict[str, Any] | None) -> float | None:
        if not item:
            return None
        qty = item.get("cantidad")
        billed = item.get("facturado")
        unit = (item.get("unidad_cantidad") or "").lower()
        if qty and qty > 0 and billed is not None:
            kwh = qty * 1000.0 if unit == "mwh" else qty
            return billed / kwh
        return _convert_energy_unit_to_kwh(item.get("precio_unitario"), item.get("unidad_precio"))

    costo_energia_hp_usd_kwh = effective_energy_usd_kwh(energia_hp)
    costo_energia_hfp_usd_kwh = effective_energy_usd_kwh(energia_hfp)
    costo_energia_prom_usd_kwh = effective_energy_usd_kwh(subtotal_energia)

    # Fallback genérico para recibos de otros proveedores/formatos (ej. "0.52 S//kWh" o "0.14 USD/kWh")
    if costo_energia_prom_usd_kwh is None:
        m_gen_usd = re.search(r"([\d.]+)\s*(?:US\$|USD)\s*/\s*(kWh|MWh)", text, flags=re.IGNORECASE)
        if m_gen_usd:
            val = _to_float(m_gen_usd.group(1))
            costo_energia_prom_usd_kwh = (val / 1000.0) if m_gen_usd.group(2).lower() == "mwh" else val

    # 2) Cargos variables por kWh en S/ (Peajes secundarios + LER + FISE)
    peaje_ad6_pen_kwh = _convert_energy_unit_to_kwh(
        peaje_ad6["precio_unitario"] if peaje_ad6 else None,
        peaje_ad6["unidad_precio"] if peaje_ad6 else None,
    ) or 0.0
    peaje_ad15_pen_kwh = _convert_energy_unit_to_kwh(
        peaje_ad15["precio_unitario"] if peaje_ad15 else None,
        peaje_ad15["unidad_precio"] if peaje_ad15 else None,
    ) or 0.0
    ler_pen_kwh = (ler_precio_pen_mwh or 0.0) / 1000.0
    fise_pen_kwh = (fise_precio_ctm_kwh or 0.0) / 100.0
    cargos_variables_pen_kwh = peaje_ad6_pen_kwh + peaje_ad15_pen_kwh + ler_pen_kwh + fise_pen_kwh

    # Costo marginal combinado por kWh (Energía USD + Peajes/Cargos variables PEN), con y sin IGV
    e_usd_kwh = costo_energia_prom_usd_kwh or 0.0
    e_hp_usd_kwh = costo_energia_hp_usd_kwh or e_usd_kwh
    e_hfp_usd_kwh = costo_energia_hfp_usd_kwh or e_usd_kwh

    costo_marginal_sin_igv_usd_kwh = e_usd_kwh + (cargos_variables_pen_kwh / fx_pen_per_usd)
    costo_marginal_con_igv_usd_kwh = (
        e_usd_kwh * igv_factor
        + ((peaje_ad6_pen_kwh + peaje_ad15_pen_kwh) * igv_factor + ler_pen_kwh + fise_pen_kwh) / fx_pen_per_usd
    )
    costo_marginal_con_igv_pen_kwh = costo_marginal_con_igv_usd_kwh * fx_pen_per_usd

    # 3) Costo marginal de demanda en Hora Punta (Potencia HP + Peaje Principal + VAD HP)
    pot_hp_usd_kw = (potencia_hp["precio_unitario"] if potencia_hp else 0.0) or 0.0
    peaje_princ_pen_kw = (peaje_principal["precio_unitario"] if peaje_principal else 0.0) or 0.0
    vad_hp_pen_kw = (vad_hp["precio_unitario"] if vad_hp else 0.0) or 0.0

    costo_demanda_hp_con_igv_usd_kw = (
        pot_hp_usd_kw + (peaje_princ_pen_kw + vad_hp_pen_kw) / fx_pen_per_usd
    ) * igv_factor
    costo_demanda_hp_con_igv_pen_kw = costo_demanda_hp_con_igv_usd_kw * fx_pen_per_usd

    # 4) Penalidades
    pen_react_ind_kvarh = (reactiva_inductiva["cantidad"] if reactiva_inductiva else 0.0) or 0.0
    pen_react_ind_precio_pen = _convert_reactive_unit_to_kvarh(
        reactiva_inductiva["precio_unitario"] if reactiva_inductiva else None,
        reactiva_inductiva["unidad_precio"] if reactiva_inductiva else None,
    ) or 0.0
    pen_react_ind_pen = (reactiva_inductiva["facturado"] if reactiva_inductiva else 0.0) or 0.0

    pen_react_cap_kvarh = (reactiva_capacitiva["cantidad"] if reactiva_capacitiva else 0.0) or 0.0
    pen_react_cap_pen = (reactiva_capacitiva["facturado"] if reactiva_capacitiva else 0.0) or 0.0

    pen_exc_pot_usd = (
        ((exceso_p_hp["facturado"] if exceso_p_hp else 0.0) or 0.0)
        + ((exceso_p_hfp["facturado"] if exceso_p_hfp else 0.0) or 0.0)
    )
    pen_exc_ene_usd = (
        ((exceso_e_hp["facturado"] if exceso_e_hp else 0.0) or 0.0)
        + ((exceso_e_hfp["facturado"] if exceso_e_hfp else 0.0) or 0.0)
    )

    total_consolidado_usd = (total_usd or 0.0) + ((total_pen or 0.0) / fx_pen_per_usd)
    total_consolidado_pen = (total_pen or 0.0) + ((total_usd or 0.0) * fx_pen_per_usd)

    energia_total_kwh = (energia_brg_mwh * 1000.0) if energia_brg_mwh else None
    costo_medio_all_in_usd_kwh = (
        total_consolidado_usd / energia_total_kwh if (energia_total_kwh and energia_total_kwh > 0) else None
    )

    return {
        "archivo": pdf_path.name,
        "proveedor": proveedor,
        "cliente": cliente,
        "punto_suministro": suministro,
        "brg": brg,
        "periodo": periodo_str,
        "anio": anio,
        "mes": mes,
        "consumo_y_demanda": {
            "potencia_contratada_hp_kw": pot_contratada_hp,
            "potencia_contratada_hfp_kw": pot_contratada_hfp,
            "demanda_maxima_hp_kw": demanda_max_hp,
            "fecha_demanda_maxima_hp": fecha_dem_max_hp,
            "demanda_maxima_hfp_kw": demanda_max_hfp,
            "demanda_mensual_coincidente_kw": demanda_coincidente,
            "fecha_demanda_coincidente": fecha_dem_coinc,
            "energia_activa_brg_mwh": energia_brg_mwh,
            "energia_hp_mwh": energia_hp["cantidad"] if energia_hp else None,
            "energia_hfp_mwh": energia_hfp["cantidad"] if energia_hfp else None,
            "factor_carga": factor_carga,
        },
        "tarifas_unitarias": {
            "igv_porcentaje": igv_pct,
            "precio_energia_nominal_usd_mwh": subtotal_energia["precio_unitario"] if subtotal_energia else None,
            "costo_energia_efectivo_promedio_usd_kwh": round(e_usd_kwh, 6),
            "costo_energia_efectivo_hp_usd_kwh": round(e_hp_usd_kwh, 6),
            "costo_energia_efectivo_hfp_usd_kwh": round(e_hfp_usd_kwh, 6),
            "peaje_secundario_ad6_pen_kwh": round(peaje_ad6_pen_kwh, 6),
            "peaje_secundario_ad15_pen_kwh": round(peaje_ad15_pen_kwh, 6),
            "ler_pen_kwh": round(ler_pen_kwh, 6),
            "fise_pen_kwh": round(fise_pen_kwh, 6),
            "cargos_variables_pen_kwh": round(cargos_variables_pen_kwh, 6),
            "costo_marginal_kwh_sin_igv_usd": round(costo_marginal_sin_igv_usd_kwh, 6),
            "costo_marginal_kwh_con_igv_usd": round(costo_marginal_con_igv_usd_kwh, 6),
            "costo_marginal_kwh_con_igv_pen": round(costo_marginal_con_igv_pen_kwh, 6),
            "costo_medio_all_in_usd_kwh": round(costo_medio_all_in_usd_kwh, 6) if costo_medio_all_in_usd_kwh else None,
            "potencia_hp_usd_kw": pot_hp_usd_kw,
            "peaje_principal_pen_kw": peaje_princ_pen_kw,
            "vad_hp_pen_kw": vad_hp_pen_kw,
            "costo_demanda_hp_con_igv_usd_kw": round(costo_demanda_hp_con_igv_usd_kw, 4),
            "costo_demanda_hp_con_igv_pen_kw": round(costo_demanda_hp_con_igv_pen_kw, 4),
        },
        "penalidades": {
            "exceso_reactiva_inductiva_kvarh": pen_react_ind_kvarh,
            "precio_reactiva_inductiva_pen_kvarh": round(pen_react_ind_precio_pen, 6),
            "monto_reactiva_inductiva_sin_igv_pen": round(pen_react_ind_pen, 2),
            "monto_reactiva_inductiva_con_igv_pen": round(pen_react_ind_pen * igv_factor, 2),
            "monto_reactiva_inductiva_con_igv_usd": round((pen_react_ind_pen * igv_factor) / fx_pen_per_usd, 2),
            "exceso_reactiva_capacitiva_kvarh": pen_react_cap_kvarh,
            "monto_reactiva_capacitiva_sin_igv_pen": round(pen_react_cap_pen, 2),
            "monto_exceso_potencia_usd": round(pen_exc_pot_usd, 2),
            "monto_exceso_energia_usd": round(pen_exc_ene_usd, 2),
        },
        "totales_facturados": {
            "total_usd_con_igv": total_usd,
            "total_pen_con_igv": total_pen,
            "fose_subtotal_pen": fose_subtotal_pen,
            "ler_total_pen": ler_total_pen,
            "fise_total_pen": fise_total_pen,
            "total_consolidado_estimado_usd": round(total_consolidado_usd, 2),
            "total_consolidado_estimado_pen": round(total_consolidado_pen, 2),
        },
    }


def run_parser_recibos(
    source_path: str | Path = DEFAULT_RAW_DIR,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    fx_pen_per_usd: float = DEFAULT_FX_PEN_PER_USD,
) -> dict[str, Any]:
    """Procesa uno o todos los PDFs de boletas y exporta data/processed/tarifa_actual.json."""
    source = Path(source_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    pdf_files = [source] if source.is_file() else sorted(source.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No se encontraron archivos PDF en {source}")

    parsed_bills = [parse_single_pdf(p, fx_pen_per_usd=fx_pen_per_usd) for p in pdf_files]
    parsed_bills.sort(key=lambda b: (b["anio"] or 0, b["mes"] or 0, b["archivo"]))

    recibo_vigente = parsed_bills[-1]
    primer_recibo = parsed_bills[0]

    # Estadísticas históricas de tarifas y penalidades
    precios_mwh = [
        b["tarifas_unitarias"]["precio_energia_nominal_usd_mwh"]
        for b in parsed_bills
        if b["tarifas_unitarias"]["precio_energia_nominal_usd_mwh"] is not None
    ]
    variacion_precio_energia_pct = None
    if len(precios_mwh) >= 2 and precios_mwh[0] > 0:
        variacion_precio_energia_pct = round(((precios_mwh[-1] - precios_mwh[0]) / precios_mwh[0]) * 100.0, 2)

    penalidad_reactiva_acum_pen = round(
        sum(b["penalidades"]["monto_reactiva_inductiva_con_igv_pen"] for b in parsed_bills), 2
    )
    penalidad_reactiva_prom_pen = round(penalidad_reactiva_acum_pen / len(parsed_bills), 2)
    penalidad_reactiva_prom_usd = round(penalidad_reactiva_prom_pen / fx_pen_per_usd, 2)

    gasto_mensual_prom_usd = round(
        sum(b["totales_facturados"]["total_consolidado_estimado_usd"] for b in parsed_bills) / len(parsed_bills), 2
    )

    result: dict[str, Any] = {
        "generado_en": datetime.now(timezone.utc).isoformat(),
        "tipo_cambio_referencial_pen_usd": fx_pen_per_usd,
        "cantidad_recibos_procesados": len(parsed_bills),
        "periodo_historico": {
            "desde": primer_recibo["periodo"],
            "hasta": recibo_vigente["periodo"],
        },
        "recibo_vigente": recibo_vigente,
        "tarifa_efectiva_vigente": {
            "periodo": recibo_vigente["periodo"],
            "costo_marginal_kwh_con_igv_usd": recibo_vigente["tarifas_unitarias"]["costo_marginal_kwh_con_igv_usd"],
            "costo_marginal_kwh_con_igv_pen": recibo_vigente["tarifas_unitarias"]["costo_marginal_kwh_con_igv_pen"],
            "costo_energia_hp_usd_kwh": recibo_vigente["tarifas_unitarias"]["costo_energia_efectivo_hp_usd_kwh"],
            "costo_energia_hfp_usd_kwh": recibo_vigente["tarifas_unitarias"]["costo_energia_efectivo_hfp_usd_kwh"],
            "costo_demanda_hp_con_igv_usd_kw": recibo_vigente["tarifas_unitarias"]["costo_demanda_hp_con_igv_usd_kw"],
            "costo_demanda_hp_con_igv_pen_kw": recibo_vigente["tarifas_unitarias"]["costo_demanda_hp_con_igv_pen_kw"],
            "penalidad_reactiva_mensual_vigente_pen": recibo_vigente["penalidades"]["monto_reactiva_inductiva_con_igv_pen"],
            "penalidad_reactiva_mensual_promedio_pen": penalidad_reactiva_prom_pen,
            "penalidad_reactiva_mensual_promedio_usd": penalidad_reactiva_prom_usd,
            "penalidad_reactiva_acumulada_periodo_pen": penalidad_reactiva_acum_pen,
            "variacion_precio_energia_periodo_pct": variacion_precio_energia_pct,
            "gasto_mensual_vigente_consolidado_usd": recibo_vigente["totales_facturados"]["total_consolidado_estimado_usd"],
            "gasto_mensual_promedio_consolidado_usd": gasto_mensual_prom_usd,
        },
        "historico_recibos": [
            {
                "periodo": b["periodo"],
                "archivo": b["archivo"],
                "energia_activa_brg_mwh": b["consumo_y_demanda"]["energia_activa_brg_mwh"],
                "demanda_maxima_hp_kw": b["consumo_y_demanda"]["demanda_maxima_hp_kw"],
                "demanda_coincidente_kw": b["consumo_y_demanda"]["demanda_mensual_coincidente_kw"],
                "precio_energia_usd_mwh": b["tarifas_unitarias"]["precio_energia_nominal_usd_mwh"],
                "costo_marginal_kwh_con_igv_usd": b["tarifas_unitarias"]["costo_marginal_kwh_con_igv_usd"],
                "exceso_reactiva_inductiva_kvarh": b["penalidades"]["exceso_reactiva_inductiva_kvarh"],
                "penalidad_reactiva_con_igv_pen": b["penalidades"]["monto_reactiva_inductiva_con_igv_pen"],
                "total_usd_con_igv": b["totales_facturados"]["total_usd_con_igv"],
                "total_pen_con_igv": b["totales_facturados"]["total_pen_con_igv"],
                "total_consolidado_estimado_usd": b["totales_facturados"]["total_consolidado_estimado_usd"],
            }
            for b in parsed_bills
        ],
    }

    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_parser_recibos()
    vig = res["tarifa_efectiva_vigente"]
    print(f"[PARSER RECIBO OK] {res['cantidad_recibos_procesados']} boletas procesadas -> {DEFAULT_OUTPUT_PATH}")
    print(f"  Periodo vigente: {vig['periodo']} | Costo marginal kWh: USD {vig['costo_marginal_kwh_con_igv_usd']:.4f} (S/ {vig['costo_marginal_kwh_con_igv_pen']:.4f})")
    print(f"  Costo Demanda HP: USD {vig['costo_demanda_hp_con_igv_usd_kw']:.2f}/kW (S/ {vig['costo_demanda_hp_con_igv_pen_kw']:.2f}/kW)")
    print(f"  Variación precio energía periodo: {vig['variacion_precio_energia_periodo_pct']}%")
