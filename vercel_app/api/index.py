from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
MODEL_FILENAME = "modelo_chuva.joblib"
MODEL_FALLBACK_URL = (
    "https://raw.githubusercontent.com/devarthurribeiro/previsao-chuva/main/modelo_chuva.joblib"
)

FEATURE_COLUMNS = [
    "temp_max",
    "temp_min",
    "amplitude_termica",
    "umidade_media",
    "umidade_media_3d",
    "pressao_media",
    "delta_pressao_24h",
    "vento_max",
    "chuva_hoje",
    "mes_sin",
    "mes_cos",
]

DAILY_FIELDS = (
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "pressure_msl_mean",
    "wind_speed_10m_max",
    "precipitation_sum",
)

app = FastAPI(
    title="Previsão de Chuva API",
    description="API serverless para previsão de chuva no dia seguinte (Natal/RN e coordenadas personalizadas).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LivePredictRequest(BaseModel):
    latitude: float = Field(default=-5.7945, ge=-90.0, le=90.0)
    longitude: float = Field(default=-35.2110, ge=-180.0, le=180.0)
    city_name: str | None = Field(default="Natal/RN", max_length=120)


class SimulatePredictRequest(BaseModel):
    temp_max: float = Field(..., ge=-20.0, le=60.0)
    temp_min: float = Field(..., ge=-30.0, le=50.0)
    umidade_media: float = Field(..., ge=0.0, le=100.0)
    umidade_media_3d: float = Field(..., ge=0.0, le=100.0)
    pressao_media: float = Field(..., ge=870.0, le=1085.0)
    delta_pressao_24h: float = Field(..., ge=-50.0, le=50.0)
    vento_max: float = Field(..., ge=0.0, le=300.0)
    chuva_hoje: int = Field(..., ge=0, le=1)
    mes: int = Field(..., ge=1, le=12)


def _resolve_model_path() -> Path:
    here = Path(__file__).resolve()
    tmp_path = Path("/tmp") / MODEL_FILENAME
    candidates = [
        here.parent.parent / MODEL_FILENAME,
        here.parent / MODEL_FILENAME,
        Path.cwd() / MODEL_FILENAME,
        tmp_path,
    ]
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate

    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_part = tmp_path.with_suffix(".joblib.part")
    req = urllib.request.Request(
        MODEL_FALLBACK_URL,
        headers={"User-Agent": "previsao-chuva-vercel-api/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        if not data:
            raise ValueError("Arquivo de modelo baixado está vazio.")
        tmp_part.write_bytes(data)
        tmp_part.replace(tmp_path)
    except Exception as exc:
        tmp_part.unlink(missing_ok=True)
        raise FileNotFoundError(
            f"Modelo '{MODEL_FILENAME}' não encontrado localmente e falhou o fallback em '{MODEL_FALLBACK_URL}': {exc}"
        ) from exc
    return tmp_path


@lru_cache(maxsize=1)
def get_model() -> Any:
    """Carrega e mantém em cache o pipeline treinado a partir do arquivo joblib."""
    return joblib.load(_resolve_model_path())


def classify_probability(prob: float) -> tuple[str, str]:
    """Classifica a probabilidade em (level, label) conforme contrato do app."""
    if prob < 0.35:
        return "low", "Baixa (< 35%)"
    if prob <= 0.65:
        return "moderate", "Moderada (35%\u201365%)"
    return "high", "Alta (> 65%)"


def predict_from_vector(features: list[float]) -> float:
    """Executa predict_proba no vetor ordenado das 11 features."""
    model = get_model()
    X = np.asarray([features], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names.*",
            category=UserWarning,
        )
        prob = float(model.predict_proba(X)[0, 1])
    return float(np.clip(prob, 0.0, 1.0))


def _to_float(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return math.nan
    return parsed if math.isfinite(parsed) else math.nan


def _clean_display(value: float, digits: int = 2) -> float | None:
    if not math.isfinite(value):
        return None
    return round(float(value), digits)


def fetch_open_meteo_daily(latitude: float, longitude: float) -> dict[str, Any]:
    """Consulta os últimos 14 dias + hoje na API Open-Meteo via urllib."""
    query = urllib.parse.urlencode(
        {
            "latitude": latitude,
            "longitude": longitude,
            "past_days": 14,
            "forecast_days": 1,
            "daily": ",".join(DAILY_FIELDS),
            "timezone": "auto",
        }
    )
    url = f"{OPEN_METEO_URL}?{query}"
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "previsao-chuva-vercel-api/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            status = getattr(response, "status", 200)
            if status >= 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"Erro HTTP {status} ao consultar a API Open-Meteo.",
                )
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"API Open-Meteo retornou HTTP {exc.code}.",
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Falha de conexão ao consultar a API Open-Meteo: {exc}",
        ) from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=502,
            detail="Resposta JSON inválida recebida da API Open-Meteo.",
        ) from exc

    daily = payload.get("daily")
    if not isinstance(daily, dict) or not daily.get("time"):
        raise HTTPException(
            status_code=502,
            detail="A resposta da API Open-Meteo não contém dados diários válidos.",
        )
    return daily


def compute_live_features(
    daily: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Calcula as 11 features do contrato em Python/NumPy puro e retorna (series, ultimo_registro_valido)."""
    times = daily.get("time") or []
    n = len(times)

    def _col(key: str) -> list[float]:
        raw = daily.get(key) or []
        return [_to_float(raw[i]) if i < len(raw) else math.nan for i in range(n)]

    rows = []
    t_max_col = _col("temperature_2m_max")
    t_min_col = _col("temperature_2m_min")
    hum_col = _col("relative_humidity_2m_mean")
    pres_col = _col("pressure_msl_mean")
    wind_col = _col("wind_speed_10m_max")
    prec_col = _col("precipitation_sum")

    for i in range(n):
        date_str = str(times[i]) if times[i] is not None else ""
        if not date_str:
            continue
        rows.append(
            {
                "date": date_str,
                "temp_max": t_max_col[i],
                "temp_min": t_min_col[i],
                "umidade_media": hum_col[i],
                "pressao_media": pres_col[i],
                "vento_max": wind_col[i],
                "precipitacao": prec_col[i],
            }
        )

    rows.sort(key=lambda r: r["date"])

    series: list[dict[str, Any]] = []
    latest_valid: dict[str, Any] | None = None

    for i, row in enumerate(rows):
        t_max = row["temp_max"]
        t_min = row["temp_min"]
        hum = row["umidade_media"]
        pres = row["pressao_media"]
        wind = row["vento_max"]
        prec = row["precipitacao"]

        series.append(
            {
                "date": row["date"],
                "umidade_media": _clean_display(hum, 1),
                "precipitacao": _clean_display(prec, 2),
            }
        )

        amplitude = t_max - t_min if (math.isfinite(t_max) and math.isfinite(t_min)) else math.nan

        if i >= 2:
            window = (
                rows[i - 2]["umidade_media"],
                rows[i - 1]["umidade_media"],
                hum,
            )
            umidade_3d = sum(window) / 3.0 if all(math.isfinite(v) for v in window) else math.nan
        else:
            umidade_3d = math.nan

        if i >= 1 and math.isfinite(pres) and math.isfinite(rows[i - 1]["pressao_media"]):
            delta_pressao = pres - rows[i - 1]["pressao_media"]
        else:
            delta_pressao = math.nan

        chuva_hoje = (1 if prec > 1.0 else 0) if math.isfinite(prec) else math.nan

        try:
            mes = int(row["date"].split("-")[1])
        except (IndexError, ValueError):
            continue

        mes_sin = math.sin(2.0 * math.pi * mes / 12.0)
        mes_cos = math.cos(2.0 * math.pi * mes / 12.0)

        feature_vector = [
            t_max,
            t_min,
            amplitude,
            hum,
            umidade_3d,
            pres,
            delta_pressao,
            wind,
            float(chuva_hoje) if not isinstance(chuva_hoje, float) or math.isfinite(chuva_hoje) else math.nan,
            mes_sin,
            mes_cos,
        ]

        if all(math.isfinite(v) for v in feature_vector):
            latest_valid = {
                "date": row["date"],
                "vector": [
                    t_max,
                    t_min,
                    amplitude,
                    hum,
                    umidade_3d,
                    pres,
                    delta_pressao,
                    wind,
                    int(chuva_hoje),
                    mes_sin,
                    mes_cos,
                ],
                "features": {
                    "temp_max": round(t_max, 2),
                    "temp_min": round(t_min, 2),
                    "amplitude_termica": round(amplitude, 2),
                    "umidade_media": round(hum, 2),
                    "umidade_media_3d": round(umidade_3d, 2),
                    "pressao_media": round(pres, 2),
                    "delta_pressao_24h": round(delta_pressao, 2),
                    "vento_max": round(wind, 2),
                    "chuva_hoje": int(chuva_hoje),
                    "precipitacao": round(prec, 2),
                    "mes": mes,
                },
            }

    if latest_valid is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "Os dados retornados pela Open-Meteo possuem valores ausentes e não "
                "permitem calcular todas as 11 variáveis necessárias para a previsão."
            ),
        )

    return series, latest_valid


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Verifica disponibilidade da API e carregamento do modelo."""
    get_model()
    return {
        "status": "ok",
        "model": "SVC (RBF) Calibrado",
        "features": len(FEATURE_COLUMNS),
    }


@app.post("/api/predict/live")
def predict_live(
    payload: LivePredictRequest = Body(default_factory=LivePredictRequest),
) -> dict[str, Any]:
    """Consulta os últimos 14 dias na Open-Meteo e prevê chuva para o dia seguinte."""
    daily = fetch_open_meteo_daily(payload.latitude, payload.longitude)
    series, latest_valid = compute_live_features(daily)

    prob = predict_from_vector(latest_valid["vector"])
    level, label = classify_probability(prob)

    resolved_city = (
        payload.city_name.strip()
        if payload.city_name and payload.city_name.strip()
        else f"Coordenadas ({payload.latitude:.4f}, {payload.longitude:.4f})"
    )

    return {
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100.0, 1),
        "level": level,
        "label": label,
        "city_name": resolved_city,
        "latitude": payload.latitude,
        "longitude": payload.longitude,
        "reference_date": latest_valid["date"],
        "features": latest_valid["features"],
        "series": series,
    }


@app.post("/api/predict/simulate")
def predict_simulate(payload: SimulatePredictRequest) -> dict[str, Any]:
    """Executa simulação interativa para condições climáticas informadas."""
    adjusted_temp_min = payload.temp_min > payload.temp_max
    effective_temp_min = min(payload.temp_min, payload.temp_max)
    amplitude_termica = payload.temp_max - effective_temp_min

    mes_sin = math.sin(2.0 * math.pi * payload.mes / 12.0)
    mes_cos = math.cos(2.0 * math.pi * payload.mes / 12.0)

    vector = [
        float(payload.temp_max),
        float(effective_temp_min),
        float(amplitude_termica),
        float(payload.umidade_media),
        float(payload.umidade_media_3d),
        float(payload.pressao_media),
        float(payload.delta_pressao_24h),
        float(payload.vento_max),
        int(payload.chuva_hoje),
        mes_sin,
        mes_cos,
    ]

    prob = predict_from_vector(vector)
    level, label = classify_probability(prob)

    return {
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100.0, 1),
        "level": level,
        "label": label,
        "adjusted_temp_min": adjusted_temp_min,
        "effective_temp_min": round(float(effective_temp_min), 2),
        "amplitude_termica": round(float(amplitude_termica), 2),
        "umidade_media_3d": round(float(payload.umidade_media_3d), 2),
        "mes": payload.mes,
    }
