# ⚡ Zeia Energy AI

**Motor SaaS B2B open-source de análisis energético, auditoría tarifaria y Machine Learning** para empresas industriales, retail y comerciales.

Procesa telemetría eléctrica de alta frecuencia (millones de registros minutales), extrae tarifas y penalidades directamente desde boletas PDF, detecta pérdidas invisibles con ML y entrega un diagnóstico financiero listo para **Gerencia**, **Ingeniería** y **Bots conversacionales**.

---

## ¿Qué hace la plataforma?

1. **Ingesta masiva y normalización física (`Polars`):**
   - Lee archivos CSV de cualquier empresa (sin nombres fijos de sensores ni tableros).
   - Limpia nulos y picos espurios de voltaje, y **normaliza automáticamente las unidades de potencia (`W` / `kW` / `MW` → `kW`)** verificando la potencia aparente trifásica ($S = \sqrt{3}\,V_{LL}\,I$).
   - Consolida los datos por hora y sensor en formato columnar optimizado (`data/processed/consumo_horario.parquet`).
2. **Parser de boletas eléctricas PDF (`PyMuPDF`):**
   - Extrae tarifas de energía (Horas Punta / Fuera de Punta), potencia, peajes regulados, VAD, cargos (FOSE, LER, FISE) y penalidades (exceso de energía reactiva inductiva/capacitiva).
   - Ordena múltiples boletas cronológicamente para detectar variaciones tarifarias y exporta `data/processed/tarifa_actual.json`.
3. **Motor de Machine Learning (`Scikit-Learn` + `LightGBM`):**
   - Infiere automáticamente la jerarquía padre/hijo por tablero para evitar doble conteo al conciliar con la factura.
   - **Detección de anomalías (`IsolationForest`):** identifica *consumo fantasma nocturno* (00:00–05:59), *picos atípicos* (con foco en Horas Punta 18:00–22:59) y caídas operativas.
   - **Pronóstico a 7 días (`LightGBM`):** predice las próximas 168 horas de demanda y su costo proyectado.
   - **Diagnóstico ejecutivo:** cruza anomalías con la tarifa vigente y genera `data/processed/diagnostico_empresa.json` con área de mayor gasto, ahorros estimados en USD/PEN y recomendaciones priorizadas.
4. **API REST con CORS (`FastAPI` + `Uvicorn`):**
   - Lista para conectar con dashboards frontend (roles Gerente e Ingeniero) y asistentes/bots.

---

## Estructura del repositorio

```text
zeia-energy-ai/
├── backend/
│   ├── app/
│   │   ├── ingesta.py          # ETL minutal -> horario con Polars + calibración física
│   │   ├── parser_recibo.py    # Extracción de tarifas y penalidades desde PDFs
│   │   ├── motor_ml.py         # IsolationForest + LightGBM + cruce financiero
│   │   └── main.py             # API FastAPI con CORS
│   └── requirements.txt        # Dependencias fijadas
├── data/
│   ├── raw/                    # Archivos crudos del cliente (ignorados en Git)
│   └── processed/              # Parquet horario, tarifa_actual.json y diagnostico_empresa.json
├── frontend/                   # Interfaz web (Gerente / Ingeniero / Bot)
├── run.ps1                     # Script de arranque rápido en Windows (PowerShell)
├── .gitignore
└── README.md
```

---

## Inicio rápido (en menos de 2 minutos)

### Requisitos previos
- **Python 3.11+** instalado y disponible en PATH (`python --version`).
- Git.

### 1. Clonar el repositorio

```bash
git clone https://github.com/DeskotMC/zeia-energy-ai.git
cd zeia-energy-ai
```

### 2. Crear entorno virtual e instalar dependencias

**En Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

**En Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

### 3. Iniciar el servidor FastAPI

**Opción rápida en Windows (script incluido):**
```powershell
.\run.ps1
```
*(Opcional: cambia el puerto o activa recarga automática con `.\run.ps1 -Port 8001 -Reload`)*

**Opción manual (Windows / Linux / macOS):**
```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Una vez iniciado, abre la documentación interactiva (Swagger UI) en:
- **http://127.0.0.1:8000/docs**

---

## Ejecutar el pipeline batch localmente (opcional)

Si colocas tus archivos CSV y PDF directamente en `data/raw/`, puedes ejecutar el pipeline completo desde la terminal:

```powershell
python -m backend.app.ingesta
python -m backend.app.parser_recibo
python -m backend.app.motor_ml
```

---

## Endpoints de la API

| Método | Ruta | Uso | Descripción |
|---|---|---|---|
| `POST` | `/upload-and-analyze` | Carga de nueva empresa | Recibe `csv_file` (.csv), `pdf_file` (.pdf) y opcionalmente `tipo_cambio_pen_usd` (form-data). Ejecuta `ingesta` → `parser_recibo` → `motor_ml` y devuelve el diagnóstico actualizado. |
| `GET` | `/diagnostico` | **Rol Gerente / Bot** | Devuelve `data/processed/diagnostico_empresa.json` con resumen ejecutivo, área de mayor gasto, anomalías, ahorro estimado y pronóstico a 7 días. |
| `GET` | `/series-tiempo` | **Rol Ingeniero** | Devuelve series horarias (o diarias) agrupadas por sensor y resumen unifilar. Parámetros opcionales: `tablero`, `sensor`, `fecha_inicio`, `fecha_fin`, `ultimos_dias`, `agregacion=horaria\|diaria`. |
| `GET` | `/health` | Monitoreo | Verifica estado del servidor y existencia de los artefactos procesados. |

### Ejemplos de prueba rápida (`curl`)

```bash
# 1. Consultar diagnóstico ejecutivo
curl http://127.0.0.1:8000/diagnostico

# 2. Consultar últimos 7 días agrupados por sensor
curl "http://127.0.0.1:8000/series-tiempo?ultimos_dias=7"

# 3. Subir nuevos archivos y re-entrenar todo el motor
curl -X POST http://127.0.0.1:8000/upload-and-analyze \
  -F "csv_file=@data/raw/mi_telemetria.csv" \
  -F "pdf_file=@data/raw/mi_boleta.pdf" \
  -F "tipo_cambio_pen_usd=3.75"
```

---

## Stack tecnológico

- **Backend API:** FastAPI + Uvicorn (CORS habilitado, streaming por bloques para CSVs pesados).
- **Ingeniería de Datos:** Polars (procesamiento columnar multihilo) + Parquet (compresión Zstd).
- **Extracción de Documentos:** PyMuPDF (`pymupdf`).
- **Machine Learning:** Scikit-Learn (`IsolationForest`) + LightGBM (`LGBMRegressor`).
