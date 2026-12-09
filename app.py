from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Previsão de Chuva — Dia Seguinte",
    page_icon="🌧️",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "modelo_chuva.joblib"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

FEATURE_COLUMNS = [
    "temp_max",            # float (°C) - temperature_2m_max
    "temp_min",            # float (°C) - temperature_2m_min
    "amplitude_termica",   # float (°C) - temp_max - temp_min
    "umidade_media",       # float (%)  - relative_humidity_2m_mean
    "umidade_media_3d",    # float (%)  - rolling(3).mean() de umidade_media
    "pressao_media",       # float (hPa) - pressure_msl_mean
    "delta_pressao_24h",   # float (hPa) - pressao_media.diff(1)
    "vento_max",           # float (km/h) - wind_speed_10m_max
    "chuva_hoje",          # int (0 ou 1) - 1 se precipitation_sum > 1.0 senão 0
    "mes_sin",             # float - np.sin(2 * np.pi * mes / 12)
    "mes_cos",             # float - np.cos(2 * np.pi * mes / 12)
]

CIDADES_PRECONFIGURADAS: dict[str, tuple[float, float]] = {
    "Natal/RN": (-5.7945, -35.2110),
    "Parnamirim/RN": (-5.9157, -35.2629),
    "Recife/PE": (-8.0476, -34.8770),
    "São Paulo/SP": (-23.5505, -46.6333),
    "Rio de Janeiro/RJ": (-22.9068, -43.1729),
}

OPCAO_PERSONALIZADA = "Personalizada (Latitude/Longitude)"

MESES_NOMES: dict[int, str] = {
    1: "1 — Janeiro",
    2: "2 — Fevereiro",
    3: "3 — Março",
    4: "4 — Abril",
    5: "5 — Maio",
    6: "6 — Junho",
    7: "7 — Julho",
    8: "8 — Agosto",
    9: "9 — Setembro",
    10: "10 — Outubro",
    11: "11 — Novembro",
    12: "12 — Dezembro",
}


@st.cache_resource
def load_model(path: Path) -> Any:
    """Carrega o pipeline treinado a partir do arquivo joblib."""
    return joblib.load(path)


def classify_probability(prob: float) -> tuple[str, str]:
    """Classifica a probabilidade de chuva em Baixa, Moderada ou Alta."""
    if prob < 0.35:
        return "☀️ Baixa (< 35%)", "success"
    if prob <= 0.65:
        return "⛅ Moderada (35%–65%)", "warning"
    return "🌧️ Alta (> 65%)", "info"


def render_prediction_result(prob: float, subtitle: str) -> None:
    """Exibe o destaque visual e a barra de progresso para a probabilidade prevista."""
    prob_clamped = float(np.clip(prob, 0.0, 1.0))
    label, level = classify_probability(prob_clamped)
    pct_text = f"{prob_clamped * 100:.1f}%"

    message = f"**Probabilidade de chuva para amanhã: {pct_text}** — {label}  \n{subtitle}"
    if level == "success":
        st.success(message)
    elif level == "warning":
        st.warning(message)
    else:
        st.info(message)

    st.progress(prob_clamped)


def fetch_open_meteo_daily(latitude: float, longitude: float) -> pd.DataFrame:
    """Consulta os últimos 14 dias na API Open-Meteo e calcula as features do contrato."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "past_days": 14,
        "forecast_days": 1,
        "daily": ",".join(
            [
                "temperature_2m_max",
                "temperature_2m_min",
                "relative_humidity_2m_mean",
                "pressure_msl_mean",
                "wind_speed_10m_max",
                "precipitation_sum",
            ]
        ),
        "timezone": "auto",
    }

    response = requests.get(OPEN_METEO_URL, params=params, timeout=15)
    response.raise_for_status()
    payload = response.json()

    daily = payload.get("daily")
    if not daily or "time" not in daily:
        raise ValueError("A resposta da API Open-Meteo não contém dados diários válidos.")

    df = pd.DataFrame(
        {
            "data": pd.to_datetime(daily["time"]),
            "temp_max": pd.to_numeric(daily.get("temperature_2m_max"), errors="coerce"),
            "temp_min": pd.to_numeric(daily.get("temperature_2m_min"), errors="coerce"),
            "umidade_media": pd.to_numeric(daily.get("relative_humidity_2m_mean"), errors="coerce"),
            "pressao_media": pd.to_numeric(daily.get("pressure_msl_mean"), errors="coerce"),
            "vento_max": pd.to_numeric(daily.get("wind_speed_10m_max"), errors="coerce"),
            "precipitacao": pd.to_numeric(daily.get("precipitation_sum"), errors="coerce"),
        }
    )

    df = df.sort_values("data").reset_index(drop=True)
    df["amplitude_termica"] = df["temp_max"] - df["temp_min"]
    df["umidade_media_3d"] = df["umidade_media"].rolling(3).mean()
    df["delta_pressao_24h"] = df["pressao_media"].diff(1)
    df["chuva_hoje"] = df["precipitacao"].apply(
        lambda val: np.nan if pd.isna(val) else int(val > 1.0)
    )

    mes = df["data"].dt.month
    df["mes_sin"] = np.sin(2 * np.pi * mes / 12)
    df["mes_cos"] = np.cos(2 * np.pi * mes / 12)

    return df


def predict_probability(model: Any, features_df: pd.DataFrame) -> float:
    """Executa a predição garantindo a ordem exata das 11 colunas do contrato."""
    ordered = features_df[FEATURE_COLUMNS].astype(float)
    ordered["chuva_hoje"] = ordered["chuva_hoje"].astype(int)
    return float(model.predict_proba(ordered)[0, 1])


def render_live_tab(model: Any) -> None:
    """Renderiza a Aba 1 — Previsão ao Vivo."""
    st.subheader("Consulta meteorológica em tempo real (Open-Meteo)")
    st.caption(
        "Selecione uma cidade ou informe coordenadas personalizadas para buscar os últimos 14 dias "
        "e estimar a probabilidade de chuva para o dia seguinte."
    )

    opcoes = [*CIDADES_PRECONFIGURADAS.keys(), OPCAO_PERSONALIZADA]
    cidade = st.selectbox("Localidade", opcoes, index=0)

    if cidade == OPCAO_PERSONALIZADA:
        col_lat, col_lon = st.columns(2)
        with col_lat:
            latitude = st.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=-5.7945,
                step=0.01,
                format="%.4f",
            )
        with col_lon:
            longitude = st.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=-35.2110,
                step=0.01,
                format="%.4f",
            )
        local_label = f"Coordenadas ({latitude:.4f}, {longitude:.4f})"
    else:
        latitude, longitude = CIDADES_PRECONFIGURADAS[cidade]
        local_label = f"{cidade} ({latitude:.4f}, {longitude:.4f})"

    if st.button("Buscar dados e prever chuva", type="primary"):
        with st.spinner("Consultando histórico recente na Open-Meteo..."):
            try:
                df_series = fetch_open_meteo_daily(latitude, longitude)
                valid_rows = df_series.dropna(subset=FEATURE_COLUMNS)
                if valid_rows.empty:
                    st.error(
                        "Os dados retornados pela Open-Meteo possuem valores ausentes e não "
                        "permitem calcular todas as variáveis necessárias para a previsão."
                    )
                    return

                latest = valid_rows.iloc[-1]
                X = valid_rows.iloc[[-1]][FEATURE_COLUMNS]
                prob = predict_probability(model, X)

                st.session_state["live_result"] = {
                    "local_label": local_label,
                    "prob": prob,
                    "latest": latest,
                    "df_series": df_series,
                }
            except requests.exceptions.RequestException as exc:
                st.error(f"Erro de conexão ao consultar a API Open-Meteo: {exc}")
                return
            except Exception as exc:
                st.error(f"Não foi possível processar a previsão ao vivo: {exc}")
                return

    result = st.session_state.get("live_result")
    if not result:
        st.info("Clique em **Buscar dados e prever chuva** para carregar a previsão ao vivo.")
        return

    latest = result["latest"]
    data_ref = latest["data"].strftime("%d/%m/%Y")
    render_prediction_result(
        result["prob"],
        f"Local: **{result['local_label']}** | Último registro válido: **{data_ref}**",
    )

    st.markdown("#### Condições atuais registradas")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Temperatura Máx / Mín",
        f"{latest['temp_max']:.1f} °C",
        delta=f"Mín: {latest['temp_min']:.1f} °C",
        delta_color="off",
    )
    c2.metric(
        "Umidade Média",
        f"{latest['umidade_media']:.0f} %",
        delta=f"Média 3d: {latest['umidade_media_3d']:.0f} %",
        delta_color="off",
    )
    c3.metric(
        "Pressão Atmosférica",
        f"{latest['pressao_media']:.1f} hPa",
        delta=f"{latest['delta_pressao_24h']:+.1f} hPa (24h)",
    )
    c4.metric(
        "Vento Máximo",
        f"{latest['vento_max']:.1f} km/h",
        delta="Choveu hoje: Sim" if int(latest["chuva_hoje"]) == 1 else "Choveu hoje: Não",
        delta_color="off",
    )

    st.markdown("#### Histórico dos últimos 14 dias — Umidade Média (%) e Precipitação (mm)")
    chart_df = (
        result["df_series"][["data", "umidade_media", "precipitacao"]]
        .dropna(subset=["data"])
        .set_index("data")
        .rename(
            columns={
                "umidade_media": "Umidade Média (%)",
                "precipitacao": "Precipitação (mm)",
            }
        )
    )
    st.line_chart(chart_df)


def render_simulator_tab(model: Any) -> None:
    """Renderiza a Aba 2 — Simulador Climático."""
    st.subheader("Simulador Climático Interativo")
    st.caption(
        "Ajuste os parâmetros atmosféricos manualmente para observar em tempo real como "
        "cada variável influencia a probabilidade de chuva."
    )

    col_left, col_right = st.columns(2)

    with col_left:
        temp_max = st.slider("Temperatura Máxima (°C)", min_value=5.0, max_value=45.0, value=30.0, step=0.5)
        temp_min = st.slider("Temperatura Mínima (°C)", min_value=0.0, max_value=35.0, value=23.0, step=0.5)
        umidade_media = st.slider("Umidade Média (%)", min_value=10.0, max_value=100.0, value=78.0, step=1.0)
        ajustar_umidade_3d = st.checkbox("Ajustar umidade média dos últimos 3 dias separadamente", value=False)
        if ajustar_umidade_3d:
            umidade_media_3d = st.slider(
                "Umidade Média 3 dias (%)",
                min_value=10.0,
                max_value=100.0,
                value=float(umidade_media),
                step=1.0,
            )
        else:
            umidade_media_3d = umidade_media

    with col_right:
        pressao_media = st.slider("Pressão Atmosférica (hPa)", min_value=980.0, max_value=1040.0, value=1012.0, step=0.5)
        delta_pressao_24h = st.slider(
            "Variação de Pressão em 24h (hPa)",
            min_value=-15.0,
            max_value=15.0,
            value=-1.5,
            step=0.5,
        )
        vento_max = st.slider("Vento Máximo (km/h)", min_value=0.0, max_value=100.0, value=22.0, step=1.0)
        choveu_hoje_label = st.radio("Choveu hoje? (> 1,0 mm)", ["Não", "Sim"], horizontal=True)
        mes = st.selectbox("Mês do ano", options=list(MESES_NOMES.keys()), format_func=lambda m: MESES_NOMES[m], index=2)

    temp_min_efetiva = min(temp_min, temp_max)
    if temp_min > temp_max:
        st.warning(
            "A temperatura mínima está maior que a máxima. Para manter a consistência física da "
            f"simulação, a temperatura mínima efetiva foi ajustada para {temp_min_efetiva:.1f} °C "
            "e a amplitude térmica para 0,0 °C."
        )
    amplitude_termica = temp_max - temp_min_efetiva

    chuva_hoje = 1 if choveu_hoje_label == "Sim" else 0
    mes_sin = float(np.sin(2 * np.pi * mes / 12))
    mes_cos = float(np.cos(2 * np.pi * mes / 12))

    X_sim = pd.DataFrame(
        [
            {
                "temp_max": float(temp_max),
                "temp_min": float(temp_min_efetiva),
                "amplitude_termica": float(amplitude_termica),
                "umidade_media": float(umidade_media),
                "umidade_media_3d": float(umidade_media_3d),
                "pressao_media": float(pressao_media),
                "delta_pressao_24h": float(delta_pressao_24h),
                "vento_max": float(vento_max),
                "chuva_hoje": int(chuva_hoje),
                "mes_sin": mes_sin,
                "mes_cos": mes_cos,
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    prob_sim = predict_probability(model, X_sim)
    render_prediction_result(
        prob_sim,
        f"Amplitude térmica: **{amplitude_termica:.1f} °C** | Umidade 3d: **{umidade_media_3d:.0f}%** | "
        f"Mês: **{MESES_NOMES[mes]}**",
    )


def main() -> None:
    st.title("🌧️ Previsão de Probabilidade de Chuva para o Dia Seguinte")
    st.markdown(
        "Aplicação interativa para estimar a chance de chuva amanhã a partir de dados "
        "meteorológicos reais (Open-Meteo) ou de cenários simulados."
    )

    if not MODEL_PATH.exists():
        st.error(
            f"Arquivo do modelo não encontrado em `{MODEL_PATH}`.\n\n"
            "Execute `python train.py` na pasta do projeto para treinar e gerar o arquivo "
            "`modelo_chuva.joblib` antes de iniciar a interface."
        )
        st.stop()

    try:
        model = load_model(MODEL_PATH)
    except Exception as exc:
        st.error(f"Erro ao carregar o modelo `{MODEL_PATH.name}`: {exc}")
        st.stop()

    tab_live, tab_sim = st.tabs(["🌦️ Previsão ao Vivo", "🎛️ Simulador Climático"])

    with tab_live:
        render_live_tab(model)

    with tab_sim:
        render_simulator_tab(model)


if __name__ == "__main__":
    main()