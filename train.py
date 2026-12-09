from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
LATITUDE = -5.7945
LONGITUDE = -35.2110
TIMEZONE = "America/Fortaleza"
START_DATE = "2021-01-01"
RAIN_THRESHOLD_MM = 1.0

DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "pressure_msl_mean",
    "wind_speed_10m_max",
    "precipitation_sum",
]

FEATURE_COLUMNS = [
    "temp_max",            # temperature_2m_max
    "temp_min",            # temperature_2m_min
    "amplitude_termica",   # temp_max - temp_min
    "umidade_media",       # relative_humidity_2m_mean
    "umidade_media_3d",    # rolling(3).mean() de umidade_media
    "pressao_media",       # pressure_msl_mean
    "delta_pressao_24h",   # pressao_media.diff(1)
    "vento_max",           # wind_speed_10m_max
    "chuva_hoje",          # (precipitation_sum > 1.0).astype(int)
    "mes_sin",             # np.sin(2 * np.pi * mes / 12)
    "mes_cos",             # np.cos(2 * np.pi * mes / 12)
]


def fetch_historical_weather(
    start_date: str = START_DATE,
    end_date: dt.date | None = None,
    max_retries: int = 5,
) -> pd.DataFrame:
    """Coleta dados meteorologicos diarios da API Archive da Open-Meteo."""
    if end_date is None:
        end_date = dt.date.today() - dt.timedelta(days=5)

    current_end = end_date
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        params = {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "start_date": start_date,
            "end_date": current_end.isoformat(),
            "daily": ",".join(DAILY_VARIABLES),
            "timezone": TIMEZONE,
        }
        try:
            response = requests.get(ARCHIVE_URL, params=params, timeout=60)
            if response.status_code == 400:
                # Se a data final ainda estiver alem da janela disponivel, recua alguns dias.
                current_end -= dt.timedelta(days=3)
                print(
                    f"[Tentativa {attempt}] API retornou 400; ajustando end_date para {current_end.isoformat()}."
                )
                continue
            if response.status_code == 429 or response.status_code >= 500:
                wait_seconds = min(2 ** attempt, 20)
                print(
                    f"[Tentativa {attempt}] Status {response.status_code}; aguardando {wait_seconds}s..."
                )
                time.sleep(wait_seconds)
                continue
            response.raise_for_status()
            payload = response.json()
            if "daily" not in payload or "time" not in payload["daily"]:
                raise ValueError(f"Resposta inesperada da API Open-Meteo: {payload}")
            df = pd.DataFrame(payload["daily"])
            df["time"] = pd.to_datetime(df["time"])
            df = df.sort_values("time").reset_index(drop=True)
            return df
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            wait_seconds = min(2 ** attempt, 20)
            print(f"[Tentativa {attempt}] Erro na requisicao ({exc}); aguardando {wait_seconds}s...")
            time.sleep(wait_seconds)

    raise RuntimeError(f"Falha ao coletar dados da Open-Meteo apos {max_retries} tentativas: {last_error}")


def build_features_and_target(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Aplica o contrato de features e cria o target binario chove_amanha sem vazamento."""
    df = raw_df.copy()

    for col in DAILY_VARIABLES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["temp_max"] = df["temperature_2m_max"]
    df["temp_min"] = df["temperature_2m_min"]
    df["amplitude_termica"] = df["temp_max"] - df["temp_min"]
    df["umidade_media"] = df["relative_humidity_2m_mean"]
    df["umidade_media_3d"] = df["umidade_media"].rolling(window=3, min_periods=3).mean()
    df["pressao_media"] = df["pressure_msl_mean"]
    df["delta_pressao_24h"] = df["pressao_media"].diff(1)
    df["vento_max"] = df["wind_speed_10m_max"]

    df["chuva_hoje"] = np.where(
        df["precipitation_sum"].isna(),
        np.nan,
        (df["precipitation_sum"] > RAIN_THRESHOLD_MM).astype(float),
    )

    mes = df["time"].dt.month
    df["mes_sin"] = np.sin(2 * np.pi * mes / 12.0)
    df["mes_cos"] = np.cos(2 * np.pi * mes / 12.0)

    precip_amanha = df["precipitation_sum"].shift(-1)
    df["chove_amanha"] = np.where(
        precip_amanha.isna(),
        np.nan,
        (precip_amanha > RAIN_THRESHOLD_MM).astype(float),
    )

    required_cols = FEATURE_COLUMNS + ["chove_amanha"]
    df_clean = df.dropna(subset=required_cols).copy().reset_index(drop=True)
    df_clean["chuva_hoje"] = df_clean["chuva_hoje"].astype(int)
    df_clean["chove_amanha"] = df_clean["chove_amanha"].astype(int)

    X = df_clean[FEATURE_COLUMNS].copy()
    y = df_clean["chove_amanha"].copy()
    return df_clean, X, y


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Define os 3 pipelines candidatos com StandardScaler."""
    return {
        "SVC (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=42)),
        ]),
        "MLPClassifier (32, 16)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)),
        ]),
        "KNeighborsClassifier (k=11)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=11)),
        ]),
    }


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    roc_auc: float,
    output_path: Path,
) -> None:
    """Gera e salva a matriz de confusao do modelo vencedor."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Sem chuva (0)", "Com chuva (1)"],
        yticklabels=["Sem chuva (0)", "Com chuva (1)"],
        ax=ax,
    )
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de Confusao - {model_name}\nROC-AUC (Teste): {roc_auc:.4f}")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / "modelo_chuva.joblib"
    cm_path = base_dir / "confusion_matrix.png"

    print("1. Coletando dados historicos de Natal/RN na API Open-Meteo...")
    raw_df = fetch_historical_weather()
    print(
        f"   Registros brutos coletados: {len(raw_df)} "
        f"({raw_df['time'].min().date()} a {raw_df['time'].max().date()})"
    )

    print("2. Construindo features e target...")
    df_clean, X, y = build_features_and_target(raw_df)
    print(
        f"   Amostras validas apos limpeza de NaNs: {len(df_clean)} "
        f"({df_clean['time'].min().date()} a {df_clean['time'].max().date()})"
    )
    print(f"   Proporcao positiva (chove_amanha == 1): {y.mean():.2%}")

    split_idx = int(len(df_clean) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(
        f"3. Split temporal (80/20): Treino={len(X_train)} amostras "
        f"({df_clean['time'].iloc[0].date()}..{df_clean['time'].iloc[split_idx - 1].date()}), "
        f"Teste={len(X_test)} amostras "
        f"({df_clean['time'].iloc[split_idx].date()}..{df_clean['time'].iloc[-1].date()})"
    )

    print("4. Treinando e avaliando os 3 modelos...")
    pipelines = build_candidate_pipelines()
    results = []

    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)

        print(f"\n=== {name} ===")
        print(f"F1-Score: {f1:.4f} | ROC-AUC: {roc_auc:.4f}")
        print(classification_report(y_test, y_pred, target_names=["Sem chuva", "Chuva"], digits=4))

        results.append({
            "name": name,
            "pipeline": pipeline,
            "y_pred": y_pred,
            "f1": f1,
            "roc_auc": roc_auc,
        })

    best = max(results, key=lambda item: item["roc_auc"])
    print(
        f"\n5. Modelo vencedor por ROC-AUC: {best['name']} "
        f"(ROC-AUC={best['roc_auc']:.4f}, F1-Score={best['f1']:.4f})"
    )

    save_confusion_matrix(
        y_true=y_test,
        y_pred=best["y_pred"],
        model_name=best["name"],
        roc_auc=best["roc_auc"],
        output_path=cm_path,
    )
    print(f"   Matriz de confusao salva em: {cm_path}")

    joblib.dump(best["pipeline"], model_path)
    print(f"   Pipeline vencedor exportado em: {model_path}")


if __name__ == "__main__":
    main()