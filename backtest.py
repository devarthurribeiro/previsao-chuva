from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from train import (
    FEATURE_COLUMNS,
    build_candidate_pipelines,
    build_features_and_target,
    fetch_historical_weather,
)

INITIAL_TRAIN_DAYS = 365
STEP_DAYS = 30
PRODUCTION_MODEL_NAME = "SVC (RBF)"
RAINY_MONTHS = {3, 4, 5, 6, 7}


def _safe_float(value: float | np.floating) -> float:
    return round(float(value), 6)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    brier_climatology: float | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Calcula metricas probabilisticas e de classificacao binaria."""
    y_pred = (y_prob >= threshold).astype(int)
    brier = brier_score_loss(y_true, y_prob)
    metrics: dict[str, float] = {
        "roc_auc": _safe_float(roc_auc_score(y_true, y_prob)),
        "pr_auc": _safe_float(average_precision_score(y_true, y_prob)),
        "brier_score": _safe_float(brier),
        "log_loss": _safe_float(log_loss(y_true, y_prob, labels=[0, 1])),
        "accuracy": _safe_float(accuracy_score(y_true, y_pred)),
        "precision": _safe_float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": _safe_float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": _safe_float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if brier_climatology is not None and brier_climatology > 0:
        metrics["brier_skill_score"] = _safe_float(1.0 - (brier / brier_climatology))
    return metrics


def run_walk_forward_backtest(
    df_clean: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    initial_train_days: int = INITIAL_TRAIN_DAYS,
    step_days: int = STEP_DAYS,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray, int]:
    """Executa walk-forward com janela expansiva estritamente causal (zero data leakage)."""
    n_samples = len(df_clean)
    if n_samples <= initial_train_days:
        raise ValueError(
            f"Serie insuficiente ({n_samples} amostras) para janela inicial de {initial_train_days} dias."
        )

    model_names = list(build_candidate_pipelines().keys())
    oos_probs: dict[str, list[np.ndarray]] = {name: [] for name in model_names}
    clim_probs: list[np.ndarray] = []
    oos_indices: list[int] = []
    n_folds = 0

    for train_end in range(initial_train_days, n_samples, step_days):
        test_end = min(train_end + step_days, n_samples)
        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_test = X.iloc[train_end:test_end]

        n_folds += 1
        oos_indices.extend(range(train_end, test_end))

        # Climatologia causal: taxa de chuva acumulada exclusivamente no historico de treino do fold
        fold_clim_prob = float(y_train.mean())
        clim_probs.append(np.full(len(X_test), fold_clim_prob, dtype=float))

        # Instanciar pipelines novos por fold garante zero vazamento do scaler/modelo
        fold_pipelines = build_candidate_pipelines()
        for name, pipeline in fold_pipelines.items():
            pipeline.fit(X_train, y_train)
            probs = pipeline.predict_proba(X_test)[:, 1]
            oos_probs[name].append(probs)

    oos_df = df_clean.iloc[oos_indices].copy().reset_index(drop=True)
    merged_probs = {name: np.concatenate(chunks) for name, chunks in oos_probs.items()}
    merged_clim = np.concatenate(clim_probs)
    return oos_df, merged_probs, merged_clim, n_folds


def evaluate_by_year(oos_df: pd.DataFrame, probs: np.ndarray) -> dict[str, dict[str, float | int]]:
    """Avalia o modelo de producao por ano calendario."""
    y_true = oos_df["chove_amanha"].to_numpy()
    years = oos_df["time"].dt.year
    out: dict[str, dict[str, float | int]] = {}

    for year in sorted(years.unique()):
        mask = (years == year).to_numpy()
        yt = y_true[mask]
        yp = probs[mask]
        y_pred = (yp >= 0.5).astype(int)
        roc = _safe_float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else float("nan")
        out[str(int(year))] = {
            "n_days": int(mask.sum()),
            "actual_rain_rate": _safe_float(yt.mean()),
            "mean_pred_prob": _safe_float(yp.mean()),
            "roc_auc": roc,
            "f1_score": _safe_float(f1_score(yt, y_pred, zero_division=0)),
            "accuracy": _safe_float(accuracy_score(yt, y_pred)),
            "brier_score": _safe_float(brier_score_loss(yt, yp)),
        }
    return out


def evaluate_by_season(oos_df: pd.DataFrame, probs: np.ndarray) -> dict[str, dict[str, float | int]]:
    """Avalia Quadra Chuvosa (Mar-Jul) vs. Estacao Seca (Ago-Fev) em Natal/RN."""
    y_true = oos_df["chove_amanha"].to_numpy()
    is_rainy_season = oos_df["time"].dt.month.isin(RAINY_MONTHS).to_numpy()

    seasons = {
        "Quadra Chuvosa (Mar-Jul)": is_rainy_season,
        "Estacao Seca (Ago-Fev)": ~is_rainy_season,
    }
    out: dict[str, dict[str, float | int]] = {}
    for label, mask in seasons.items():
        yt = y_true[mask]
        yp = probs[mask]
        y_pred = (yp >= 0.5).astype(int)
        out[label] = {
            "n_days": int(mask.sum()),
            "actual_rain_rate": _safe_float(yt.mean()),
            "mean_pred_prob": _safe_float(yp.mean()),
            "roc_auc": _safe_float(roc_auc_score(yt, yp)),
            "f1_score": _safe_float(f1_score(yt, y_pred, zero_division=0)),
            "brier_score": _safe_float(brier_score_loss(yt, yp)),
        }
    return out


def evaluate_app_calibration(y_true: np.ndarray, probs: np.ndarray) -> dict[str, dict[str, float | int]]:
    """Avalia calibracao nas faixas exatas exibidas pelo app.py."""
    bands = [
        ("Baixa (< 35%)", probs < 0.35),
        ("Moderada (35%-65%)", (probs >= 0.35) & (probs <= 0.65)),
        ("Alta (> 65%)", probs > 0.65),
    ]
    total = len(y_true)
    out: dict[str, dict[str, float | int]] = {}
    for label, mask in bands:
        count = int(mask.sum())
        out[label] = {
            "count": count,
            "pct_of_days": _safe_float(count / total) if total > 0 else 0.0,
            "mean_pred_prob": _safe_float(probs[mask].mean()) if count > 0 else 0.0,
            "actual_rain_rate": _safe_float(y_true[mask].mean()) if count > 0 else 0.0,
        }
    return out


def generate_backtest_report(
    results: dict,
    oos_df: pd.DataFrame,
    svc_probs: np.ndarray,
    output_path: Path,
) -> None:
    """Gera figura 2x2 de backtest (DPI 150) sem depender de display."""
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (1) ROC-AUC e F1-Score anuais do SVC
    ax1 = axes[0, 0]
    yearly = results["svc_by_year"]
    years = list(yearly.keys())
    x_pos = np.arange(len(years))
    width = 0.36
    roc_vals = [yearly[yr]["roc_auc"] for yr in years]
    f1_vals = [yearly[yr]["f1_score"] for yr in years]

    bars1 = ax1.bar(x_pos - width / 2, roc_vals, width, label="ROC-AUC", color="#1f77b4")
    bars2 = ax1.bar(x_pos + width / 2, f1_vals, width, label="F1-Score", color="#ff7f0e")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(years)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Pontuacao")
    ax1.set_title("1. SVC (RBF) - Desempenho Anual (2022-2026)")
    ax1.axhline(0.5, color="gray", linestyle="--", linewidth=0.9, alpha=0.6)
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(axis="y", alpha=0.25)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax1.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # (2) Calibracao por faixa de risco do app.py
    ax2 = axes[0, 1]
    calib = results["svc_app_calibration"]
    bands = list(calib.keys())
    bx = np.arange(len(bands))
    pred_means = [calib[b]["mean_pred_prob"] * 100 for b in bands]
    actual_rates = [calib[b]["actual_rain_rate"] * 100 for b in bands]
    counts = [calib[b]["count"] for b in bands]

    cb1 = ax2.bar(bx - width / 2, pred_means, width, label="Prob. Media Prevista (%)", color="#2ca02c")
    cb2 = ax2.bar(bx + width / 2, actual_rates, width, label="Taxa Real de Chuva (%)", color="#1f77b4")
    ax2.set_xticks(bx)
    ax2.set_xticklabels([f"{b}\n(n={c})" for b, c in zip(bands, counts)])
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Probabilidade / Frequencia (%)")
    ax2.set_title("2. Calibracao nas Faixas de Risco do App (SVC)")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(axis="y", alpha=0.25)
    for bar in list(cb1) + list(cb2):
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # (3) Serie temporal (media movel de 60 dias)
    ax3 = axes[1, 0]
    ts_df = pd.DataFrame({
        "time": oos_df["time"],
        "pred": svc_probs * 100,
        "actual": oos_df["chove_amanha"].to_numpy() * 100,
    }).set_index("time")
    rolling_ts = ts_df.rolling(window=60, min_periods=15).mean()
    ax3.plot(rolling_ts.index, rolling_ts["actual"], label="Chuva Real (MM 60d)", color="#1f77b4", linewidth=1.8)
    ax3.plot(rolling_ts.index, rolling_ts["pred"], label="Prob. Prevista SVC (MM 60d)", color="#d62728", linewidth=1.6, alpha=0.9)
    ax3.set_ylim(0, 100)
    ax3.set_ylabel("Frequencia / Probabilidade (%)")
    ax3.set_title("3. Serie Temporal OOS (Media Movel 60 Dias)")
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax3.legend(loc="upper right", frameon=True)
    ax3.grid(alpha=0.25)

    # (4) Comparacao Walk-Forward entre SVC, MLP e KNN
    ax4 = axes[1, 1]
    models = results["models"]
    model_names = list(models.keys())
    short_labels = [m.replace("Classifier", "") for m in model_names]
    mx = np.arange(len(model_names))
    rocs = [models[m]["roc_auc"] for m in model_names]
    briers = [models[m]["brier_score"] for m in model_names]

    mb1 = ax4.bar(mx - width / 2, rocs, width, label="ROC-AUC (maior=melhor)", color="#1f77b4")
    mb2 = ax4.bar(mx + width / 2, briers, width, label="Brier Score (menor=melhor)", color="#9467bd")
    clim_brier = results["baselines"]["climatology"]["brier_score"]
    ax4.axhline(clim_brier, color="#9467bd", linestyle=":", linewidth=1.2, label=f"Brier Climatologia ({clim_brier:.3f})")
    ax4.set_xticks(mx)
    ax4.set_xticklabels(short_labels)
    ax4.set_ylim(0, 1.0)
    ax4.set_ylabel("Metrica")
    ax4.set_title("4. Comparacao Walk-Forward (ROC-AUC vs. Brier Score)")
    ax4.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax4.grid(axis="y", alpha=0.25)
    for bar in list(mb1) + list(mb2):
        h = bar.get_height()
        ax4.annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.suptitle(
        f"Backtest Walk-Forward (Natal/RN) | {results['metadata']['oos_start']} a {results['metadata']['oos_end']} "
        f"({results['metadata']['n_folds']} folds, {results['metadata']['n_oos_samples']} dias OOS)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    base_dir = Path(__file__).resolve().parent
    results_path = base_dir / "backtest_results.json"
    report_path = base_dir / "backtest_report.png"

    print("1. Coletando serie historica da Open-Meteo e construindo features...")
    raw_df = fetch_historical_weather()
    df_clean, X, y = build_features_and_target(raw_df)
    assert list(X.columns) == FEATURE_COLUMNS

    print(
        f"   Serie valida: {len(df_clean)} dias ({df_clean['time'].min().date()} a {df_clean['time'].max().date()})"
    )
    print(f"2. Executando backtest Walk-Forward (janela inicial={INITIAL_TRAIN_DAYS}d, passo={STEP_DAYS}d)...")
    oos_df, model_probs, clim_probs, n_folds = run_walk_forward_backtest(df_clean, X, y)

    y_oos = oos_df["chove_amanha"].to_numpy()
    brier_clim = float(brier_score_loss(y_oos, clim_probs))

    # Baselines
    persistence_pred = oos_df["chuva_hoje"].to_numpy()
    persistence_metrics = {
        "accuracy": _safe_float(accuracy_score(y_oos, persistence_pred)),
        "precision": _safe_float(precision_score(y_oos, persistence_pred, zero_division=0)),
        "recall": _safe_float(recall_score(y_oos, persistence_pred, zero_division=0)),
        "f1_score": _safe_float(f1_score(y_oos, persistence_pred, zero_division=0)),
    }
    climatology_metrics = {
        "mean_pred_prob": _safe_float(clim_probs.mean()),
        "brier_score": _safe_float(brier_clim),
        "log_loss": _safe_float(log_loss(y_oos, clim_probs, labels=[0, 1])),
        "roc_auc": _safe_float(roc_auc_score(y_oos, clim_probs)),
    }

    # Modelos
    model_metrics = {
        name: compute_binary_metrics(y_oos, probs, brier_climatology=brier_clim)
        for name, probs in model_probs.items()
    }

    svc_probs = model_probs[PRODUCTION_MODEL_NAME]
    results = {
        "metadata": {
            "full_start": df_clean["time"].min().date().isoformat(),
            "full_end": df_clean["time"].max().date().isoformat(),
            "n_total_valid_samples": int(len(df_clean)),
            "initial_train_days": INITIAL_TRAIN_DAYS,
            "step_days": STEP_DAYS,
            "oos_start": oos_df["time"].min().date().isoformat(),
            "oos_end": oos_df["time"].max().date().isoformat(),
            "n_folds": int(n_folds),
            "n_oos_samples": int(len(oos_df)),
            "oos_actual_rain_rate": _safe_float(y_oos.mean()),
        },
        "models": model_metrics,
        "baselines": {
            "persistence": persistence_metrics,
            "climatology": climatology_metrics,
        },
        "svc_by_year": evaluate_by_year(oos_df, svc_probs),
        "svc_by_season": evaluate_by_season(oos_df, svc_probs),
        "svc_app_calibration": evaluate_app_calibration(y_oos, svc_probs),
    }

    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    generate_backtest_report(results, oos_df, svc_probs, report_path)

    print("3. Backtest concluido!")
    print(f"   Resultados JSON: {results_path}")
    print(f"   Relatorio PNG  : {report_path}")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()