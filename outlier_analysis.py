from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train import (
    DAILY_VARIABLES,
    FEATURE_COLUMNS,
    RAIN_THRESHOLD_MM,
    fetch_historical_weather,
)

INITIAL_TRAIN_DAYS = 365
STEP_DAYS = 30
DRY_SEASON_MONTHS = {8, 9, 10, 11, 12, 1, 2}
DRY_CORE_MONTHS = {9, 10, 11, 12, 1}
STRONG_OUTLIER_MM = 10.0

V2_FEATURES = ["mes_sin", "mes_cos"]
V3_FEATURES = [
    "temp_max",
    "temp_min",
    "amplitude_termica",
    "umidade_media",
    "umidade_media_3d",
    "pressao_media",
    "delta_pressao_24h",
    "vento_max",
]
V4_EXTRA_FEATURES = [
    "delta_umidade_24h",
    "delta_umidade_48h",
    "umidade_media_7d",
    "umidade_anomalia_14d",
    "delta_pressao_48h",
    "delta_pressao_72h",
    "pressao_anomalia_14d",
    "delta_amplitude_24h",
    "delta_vento_24h",
    "temp_max_anomalia_14d",
]
V4_FEATURES = V3_FEATURES + V4_EXTRA_FEATURES

VARIANT_SPECS = {
    "V1_Atual": FEATURE_COLUMNS,
    "V2_So_Mes": V2_FEATURES,
    "V3_So_Meteo": V3_FEATURES,
    "V4_Meteo_Lags_Sem_Mes": V4_FEATURES,
    "V4b_Meteo_Lags_Com_ChuvaHoje": V4_FEATURES + ["chuva_hoje"],
    "V4c_Completa_Com_Mes": V4_FEATURES + ["chuva_hoje", "mes_sin", "mes_cos"],
}


def _safe_float(value: float | np.floating | None) -> float | None:
    if value is None or np.isnan(value):
        return None
    return round(float(value), 6)


def build_rich_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Constroi features base + lags/anomalias estritamente causais e metadados de seca."""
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

    # Sinais causais extras dos dias anteriores (d0 vs d-1, d-2, d-3 e anomalias 14d)
    df["delta_umidade_24h"] = df["umidade_media"].diff(1)
    df["delta_umidade_48h"] = df["umidade_media"].diff(2)
    df["umidade_media_7d"] = df["umidade_media"].rolling(window=7, min_periods=3).mean()
    df["umidade_anomalia_14d"] = df["umidade_media"] - df["umidade_media"].rolling(window=14, min_periods=3).mean()

    df["delta_pressao_48h"] = df["pressao_media"].diff(2)
    df["delta_pressao_72h"] = df["pressao_media"].diff(3)
    df["pressao_anomalia_14d"] = df["pressao_media"] - df["pressao_media"].rolling(window=14, min_periods=3).mean()

    df["delta_amplitude_24h"] = df["amplitude_termica"].diff(1)
    df["delta_vento_24h"] = df["vento_max"].diff(1)
    df["temp_max_anomalia_14d"] = df["temp_max"] - df["temp_max"].rolling(window=14, min_periods=3).mean()

    # Variaveis em d-1 e d-2 apenas para analise fisica precursora
    for base_col in ["umidade_media", "pressao_media", "temp_max", "temp_min", "amplitude_termica", "vento_max"]:
        df[f"{base_col}_d1"] = df[base_col].shift(1)
        df[f"{base_col}_d2"] = df[base_col].shift(2)

    # Target do dia seguinte
    precip_amanha = df["precipitation_sum"].shift(-1)
    df["precip_amanha"] = precip_amanha
    df["rain_date"] = df["time"].shift(-1)
    df["chove_amanha"] = np.where(
        precip_amanha.isna(),
        np.nan,
        (precip_amanha > RAIN_THRESHOLD_MM).astype(float),
    )

    # Sequencia causal de dias secos consecutivos ate d0 (inclusive)
    dry_streaks = []
    streak = 0
    for val in df["chuva_hoje"]:
        if np.isnan(val):
            streak = 0
            dry_streaks.append(np.nan)
        elif val == 0.0:
            streak += 1
            dry_streaks.append(streak)
        else:
            streak = 0
            dry_streaks.append(0)
    df["dry_streak_days"] = dry_streaks

    # Mantemos alinhamento com os 2160 dias validos de train.py/backtest.py
    base_required = FEATURE_COLUMNS + ["chove_amanha"]
    df_base = df.dropna(subset=base_required).copy().reset_index(drop=True)
    df_base["chuva_hoje"] = df_base["chuva_hoje"].astype(int)
    df_base["chove_amanha"] = df_base["chove_amanha"].astype(int)
    return df_base


def make_svc_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=42)),
    ])


def run_ablation_walk_forward(df_base: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray], int]:
    """Roda walk-forward identico ao backtest.py (janela inicial 365d, passo 30d) para todas as variantes."""
    n_samples = len(df_base)
    oos_probs: dict[str, list[np.ndarray]] = {name: [] for name in VARIANT_SPECS}
    oos_indices: list[int] = []
    n_folds = 0

    for train_end in range(INITIAL_TRAIN_DAYS, n_samples, STEP_DAYS):
        test_end = min(train_end + STEP_DAYS, n_samples)
        train_slice = df_base.iloc[:train_end]
        test_slice = df_base.iloc[train_end:test_end]
        n_folds += 1
        oos_indices.extend(range(train_end, test_end))

        for variant_name, cols in VARIANT_SPECS.items():
            # Em V4, apenas o dia 2021-01-03 (1o dia do historico) tem diff(3)=NaN; removemos somente no treino
            tr_valid = train_slice.dropna(subset=cols + ["chove_amanha"])
            X_train = tr_valid[cols]
            y_train = tr_valid["chove_amanha"]
            X_test = test_slice[cols]

            pipe = make_svc_pipeline()
            pipe.fit(X_train, y_train)
            probs = pipe.predict_proba(X_test)[:, 1]
            oos_probs[variant_name].append(probs)

    oos_df = df_base.iloc[oos_indices].copy().reset_index(drop=True)
    merged = {name: np.concatenate(chunks) for name, chunks in oos_probs.items()}
    return oos_df, merged, n_folds


def compute_subset_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float | int | None]:
    n = int(len(y_true))
    n_pos = int(y_true.sum())
    if n == 0 or n_pos == 0 or n_pos == n:
        return {
            "n_days": n,
            "n_rain_days": n_pos,
            "rain_rate": _safe_float(y_true.mean() if n > 0 else np.nan),
            "roc_auc": None,
            "pr_auc": None,
            "brier_score": _safe_float(brier_score_loss(y_true, y_prob) if n > 0 else np.nan),
            "recall_p50": None,
            "recall_top25": None,
        }

    pred_p50 = (y_prob >= 0.50).astype(int)
    q75 = float(np.quantile(y_prob, 0.75))
    pred_top25 = (y_prob >= q75).astype(int)

    return {
        "n_days": n,
        "n_rain_days": n_pos,
        "rain_rate": _safe_float(y_true.mean()),
        "roc_auc": _safe_float(roc_auc_score(y_true, y_prob)),
        "pr_auc": _safe_float(average_precision_score(y_true, y_prob)),
        "brier_score": _safe_float(brier_score_loss(y_true, y_prob)),
        "recall_p50": _safe_float(pred_p50[y_true == 1].mean()),
        "recall_top25": _safe_float(pred_top25[y_true == 1].mean()),
        "top25_threshold": _safe_float(q75),
        "top25_rain_rate": _safe_float(y_true[pred_top25 == 1].mean()),
    }


def compute_strong_outlier_metrics(
    oos_df: pd.DataFrame,
    probs: np.ndarray,
    subset_mask: np.ndarray,
    threshold_mm: float = STRONG_OUTLIER_MM,
) -> dict[str, float | int | None]:
    """Avalia deteccao de outliers fortes (>= 10 mm) vs dias secos (<= 1.0 mm) dentro do recorte."""
    sub_precip = oos_df["precip_amanha"].to_numpy()[subset_mask]
    sub_probs = probs[subset_mask]

    strong_mask = sub_precip >= threshold_mm
    dry_mask = sub_precip <= RAIN_THRESHOLD_MM
    eval_mask = strong_mask | dry_mask

    y_strong_vs_dry = (sub_precip[eval_mask] >= threshold_mm).astype(int)
    p_eval = sub_probs[eval_mask]

    # Top-25% definido sobre todo o recorte (alerta pratico no dia a dia)
    q75_all = float(np.quantile(sub_probs, 0.75))
    strong_probs = sub_probs[strong_mask]

    return {
        "n_strong_events": int(strong_mask.sum()),
        "n_dry_days": int(dry_mask.sum()),
        "roc_auc_strong_vs_dry": _safe_float(roc_auc_score(y_strong_vs_dry, p_eval))
        if len(np.unique(y_strong_vs_dry)) > 1
        else None,
        "pr_auc_strong_vs_dry": _safe_float(average_precision_score(y_strong_vs_dry, p_eval))
        if len(np.unique(y_strong_vs_dry)) > 1
        else None,
        "mean_pred_prob_strong": _safe_float(strong_probs.mean()) if len(strong_probs) > 0 else None,
        "recall_p50_strong": _safe_float((strong_probs >= 0.50).mean()) if len(strong_probs) > 0 else None,
        "recall_top25_strong": _safe_float((strong_probs >= q75_all).mean()) if len(strong_probs) > 0 else None,
    }


def analyze_precursor_signals(oos_df: pd.DataFrame, mask: np.ndarray) -> list[dict]:
    """Compara sinais fisicos na vespera (d0, d-1, d-2) entre quebra de seca com chuva vs seca."""
    sub = oos_df.loc[mask].copy()
    rain_mask = sub["chove_amanha"] == 1
    dry_mask = sub["chove_amanha"] == 0

    candidate_signals = [
        ("umidade_media", "Umidade media (d0, %)"),
        ("umidade_media_d1", "Umidade media (d-1, %)"),
        ("umidade_media_d2", "Umidade media (d-2, %)"),
        ("umidade_media_3d", "Umidade media 3d (%)"),
        ("umidade_media_7d", "Umidade media 7d (%)"),
        ("delta_umidade_24h", "Delta umidade 24h (p.p.)"),
        ("delta_umidade_48h", "Delta umidade 48h (p.p.)"),
        ("umidade_anomalia_14d", "Anomalia umidade vs 14d (p.p.)"),
        ("pressao_media", "Pressao media (d0, hPa)"),
        ("pressao_media_d1", "Pressao media (d-1, hPa)"),
        ("delta_pressao_24h", "Delta pressao 24h (hPa)"),
        ("delta_pressao_48h", "Delta pressao 48h (hPa)"),
        ("delta_pressao_72h", "Delta pressao 72h (hPa)"),
        ("pressao_anomalia_14d", "Anomalia pressao vs 14d (hPa)"),
        ("amplitude_termica", "Amplitude termica (d0, C)"),
        ("delta_amplitude_24h", "Delta amplitude 24h (C)"),
        ("temp_max", "Temp. maxima (d0, C)"),
        ("temp_max_anomalia_14d", "Anomalia temp. max vs 14d (C)"),
        ("temp_min", "Temp. minima (d0, C)"),
        ("vento_max", "Vento maximo (d0, km/h)"),
        ("delta_vento_24h", "Delta vento 24h (km/h)"),
    ]

    rows = []
    for col, label in candidate_signals:
        r_vals = sub.loc[rain_mask, col].dropna().to_numpy()
        d_vals = sub.loc[dry_mask, col].dropna().to_numpy()
        if len(r_vals) < 5 or len(d_vals) < 5:
            continue
        mean_r = float(np.mean(r_vals))
        mean_d = float(np.mean(d_vals))
        med_r = float(np.median(r_vals))
        med_d = float(np.median(d_vals))
        pooled_std = float(np.sqrt(((len(r_vals) - 1) * np.var(r_vals, ddof=1) + (len(d_vals) - 1) * np.var(d_vals, ddof=1)) / (len(r_vals) + len(d_vals) - 2)))
        z_diff = (mean_r - mean_d) / pooled_std if pooled_std > 0 else 0.0
        _, p_val = mannwhitneyu(r_vals, d_vals, alternative="two-sided")

        rows.append({
            "feature": col,
            "label": label,
            "n_rain": int(len(r_vals)),
            "n_dry": int(len(d_vals)),
            "mean_rain": _safe_float(mean_r),
            "mean_dry": _safe_float(mean_d),
            "median_rain": _safe_float(med_r),
            "median_dry": _safe_float(med_d),
            "diff_mean": _safe_float(mean_r - mean_d),
            "z_diff": _safe_float(z_diff),
            "mannwhitney_p": float(f"{p_val:.6g}"),
            "significant_05": bool(p_val < 0.05),
        })

    rows.sort(key=lambda item: abs(item["z_diff"]), reverse=True)
    return rows


def extract_top_outliers(
    oos_df: pd.DataFrame,
    probs_map: dict[str, np.ndarray],
    top_n: int = 10,
) -> list[dict]:
    """Seleciona os Top 10 maiores eventos de chuva no Nucleo Seco (Set-Jan) apos >= 2 dias secos."""
    months = oos_df["time"].dt.month
    mask = months.isin(DRY_CORE_MONTHS) & (oos_df["dry_streak_days"] >= 2) & (oos_df["chove_amanha"] == 1)
    cand = oos_df.loc[mask].copy()
    cand["oos_idx"] = cand.index
    cand = cand.sort_values("precip_amanha", ascending=False).head(top_n)

    events = []
    for _, row in cand.iterrows():
        idx = int(row["oos_idx"])
        events.append({
            "eve_date": row["time"].date().isoformat(),
            "rain_date": row["rain_date"].date().isoformat(),
            "precip_amanha_mm": round(float(row["precip_amanha"]), 2),
            "dry_streak_days": int(row["dry_streak_days"]),
            "umidade_media": round(float(row["umidade_media"]), 2),
            "delta_umidade_24h": round(float(row["delta_umidade_24h"]), 2),
            "umidade_anomalia_14d": round(float(row["umidade_anomalia_14d"]), 2),
            "pressao_media": round(float(row["pressao_media"]), 2),
            "delta_pressao_24h": round(float(row["delta_pressao_24h"]), 2),
            "amplitude_termica": round(float(row["amplitude_termica"]), 2),
            "vento_max": round(float(row["vento_max"]), 2),
            "prob_V1_Atual": _safe_float(probs_map["V1_Atual"][idx]),
            "prob_V2_So_Mes": _safe_float(probs_map["V2_So_Mes"][idx]),
            "prob_V3_So_Meteo": _safe_float(probs_map["V3_So_Meteo"][idx]),
            "prob_V4_Meteo_Lags_Sem_Mes": _safe_float(probs_map["V4_Meteo_Lags_Sem_Mes"][idx]),
            "prob_V4b_Com_ChuvaHoje": _safe_float(probs_map["V4b_Meteo_Lags_Com_ChuvaHoje"][idx]),
        })
    return events


def generate_outlier_plot(
    results: dict,
    df_base: pd.DataFrame,
    oos_df: pd.DataFrame,
    probs_map: dict[str, np.ndarray],
    output_path: Path,
) -> dict:
    """Gera figura 2x2 (DPI 150) da analise de outliers e ablacoes."""
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # Painel 1: ROC-AUC das 4 variantes principais nos 4 recortes
    ax1 = axes[0, 0]
    subset_keys = [
        ("geral_oos", "Geral OOS"),
        ("estacao_seca_ago_fev", "Seca (Ago-Fev)"),
        ("nucleo_seco_set_jan", "Núcleo Seco\n(Set-Jan)"),
        ("quebra_seca_set_jan_2d", "Quebra de Seca\n(Set-Jan, >=2d)"),
    ]
    variants = [
        ("V1_Atual", "V1 Atual (c/ mês)", "#1f77b4"),
        ("V2_So_Mes", "V2 Só Mês", "#7f7f7f"),
        ("V3_So_Meteo", "V3 Só Meteo", "#ff7f0e"),
        ("V4_Meteo_Lags_Sem_Mes", "V4 Meteo+Lags (s/ mês)", "#2ca02c"),
    ]
    x = np.arange(len(subset_keys))
    w = 0.19
    for i, (vkey, vlabel, color) in enumerate(variants):
        vals = [results["ablation"][vkey][sk]["roc_auc"] or 0.0 for sk, _ in subset_keys]
        bars = ax1.bar(x + (i - 1.5) * w, vals, w, label=vlabel, color=color)
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
    ax1.axhline(0.5, color="black", linestyle="--", linewidth=0.9, alpha=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([label for _, label in subset_keys])
    ax1.set_ylim(0.35, 0.85)
    ax1.set_ylabel("ROC-AUC (OOS)")
    ax1.set_title("1. Ablação Walk-Forward: Quanto Vem do Mês vs. Dados Físicos")
    ax1.legend(loc="upper right", fontsize=8, frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    # Painel 2: Perfil fisico precursor (Top 10 sinais por |z_diff|)
    ax2 = axes[0, 1]
    top_signals = results["precursor_signals_set_jan_dry2d"][:10][::-1]
    labels = [
        f"{item['label']} {'*' if item['significant_05'] else ''}" for item in top_signals
    ]
    z_vals = [item["z_diff"] for item in top_signals]
    bar_colors = ["#1f77b4" if z >= 0 else "#d62728" for z in z_vals]
    y_pos = np.arange(len(labels))
    ax2.barh(y_pos, z_vals, color=bar_colors, alpha=0.88)
    ax2.axvline(0.0, color="black", linewidth=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.set_xlabel("Diferença Padronizada (z-score: Choveu vs. Seco) | * p < 0.05")
    ax2.set_title("2. Sinais Precursores na Véspera (Quebra de Seca Set-Jan)")
    ax2.grid(axis="x", alpha=0.25)

    # Painel 3: Estudo de casos Top 8-10 outliers (Set-Jan apos >= 2d secos)
    ax3 = axes[1, 0]
    cases = results["top_10_outliers_set_jan"]
    cx = np.arange(len(cases))
    p_v1 = [c["prob_V1_Atual"] * 100 for c in cases]
    p_v3 = [c["prob_V3_So_Meteo"] * 100 for c in cases]
    p_v4 = [c["prob_V4_Meteo_Lags_Sem_Mes"] * 100 for c in cases]
    rain_mm = [c["precip_amanha_mm"] for c in cases]

    cw = 0.26
    ax3.bar(cx - cw, p_v1, cw, label="Prob. V1 Atual (%)", color="#1f77b4")
    ax3.bar(cx, p_v3, cw, label="Prob. V3 Só Meteo (%)", color="#ff7f0e")
    ax3.bar(cx + cw, p_v4, cw, label="Prob. V4 Meteo+Lags (%)", color="#2ca02c")
    ax3.axhline(50, color="gray", linestyle="--", linewidth=0.9, alpha=0.6)
    ax3.set_xticks(cx)
    ax3.set_xticklabels([f"{c['rain_date']}\n({c['precip_amanha_mm']:.1f}mm)" for c in cases], rotation=35, ha="right", fontsize=7.5)
    ax3.set_ylim(0, 100)
    ax3.set_ylabel("Probabilidade Prevista (%)")
    ax3.set_title("3. Top 10 Chuvas Outlier (Set-Jan após >=2d secos): Volume vs. Prob.")
    ax3.legend(loc="upper right", fontsize=8, frameon=True)
    ax3.grid(axis="y", alpha=0.25)

    # Painel 4: Zoom d-7 ate d0 em um evento real marcante onde V4 captura a virada
    ax4 = axes[1, 1]
    # Escolher entre Top 10 o evento com maior chuva dentre os onde V4 supera V1 (ou o #1 em precip)
    better_v4 = [c for c in cases if c["prob_V4_Meteo_Lags_Sem_Mes"] > c["prob_V1_Atual"]]
    chosen = max(better_v4, key=lambda c: c["precip_amanha_mm"]) if better_v4 else cases[0]
    eve_ts = pd.Timestamp(chosen["eve_date"])

    # Localizar janela d-7..d0 em df_base e probabilidades OOS correspondentes
    eve_base_idx = int(df_base.index[df_base["time"] == eve_ts][0])
    win_slice = df_base.iloc[eve_base_idx - 7 : eve_base_idx + 1].copy()
    rel_days = [f"d{offset}" if offset < 0 else "d0" for offset in range(-7, 1)]

    # Mapear probabilidades OOS por data
    prob_lookup = pd.DataFrame({
        "time": oos_df["time"],
        "V1": probs_map["V1_Atual"] * 100,
        "V4": probs_map["V4_Meteo_Lags_Sem_Mes"] * 100,
    }).set_index("time")

    hum_vals = win_slice["umidade_media"].to_numpy()
    v1_win = [float(prob_lookup.loc[t, "V1"]) if t in prob_lookup.index else np.nan for t in win_slice["time"]]
    v4_win = [float(prob_lookup.loc[t, "V4"]) if t in prob_lookup.index else np.nan for t in win_slice["time"]]

    ax4_r = ax4.twinx()
    l1 = ax4.plot(rel_days, v4_win, marker="o", color="#2ca02c", linewidth=2.2, label="Prob. V4 Meteo+Lags (%)")
    l2 = ax4.plot(rel_days, v1_win, marker="s", color="#1f77b4", linewidth=1.8, linestyle="--", label="Prob. V1 Atual (%)")
    l3 = ax4_r.plot(rel_days, hum_vals, marker="^", color="#9467bd", linewidth=1.6, alpha=0.85, label="Umidade Média (%)")

    ax4.axhline(50, color="gray", linestyle=":", linewidth=0.9)
    ax4.set_ylim(0, 100)
    ax4_r.set_ylim(max(40, float(np.nanmin(hum_vals)) - 5), min(100, float(np.nanmax(hum_vals)) + 5))
    ax4.set_ylabel("Probabilidade Prevista (%)")
    ax4_r.set_ylabel("Umidade Média (%)", color="#9467bd")
    ax4.set_title(
        f"4. Zoom d-7..d0: Evento Outlier {chosen['rain_date']} ({chosen['precip_amanha_mm']:.1f} mm, {chosen['dry_streak_days']}d secos)"
    )
    lines = l1 + l2 + l3
    ax4.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8, frameon=True)
    ax4.grid(alpha=0.25)

    fig.suptitle(
        "Análise de Chuvas Outlier / Fora de Época em Natal/RN (Walk-Forward OOS 2022–2026)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return {
        "chosen_event_rain_date": chosen["rain_date"],
        "chosen_event_eve_date": chosen["eve_date"],
        "precip_amanha_mm": chosen["precip_amanha_mm"],
        "dry_streak_days": chosen["dry_streak_days"],
        "window_d7_to_d0": [
            {
                "rel_day": rd,
                "date": t.date().isoformat(),
                "umidade_media": round(float(h), 2),
                "pressao_media": round(float(p), 2),
                "prob_V1_pct": None if np.isnan(pv1) else round(pv1, 2),
                "prob_V4_pct": None if np.isnan(pv4) else round(pv4, 2),
            }
            for rd, t, h, p, pv1, pv4 in zip(
                rel_days,
                win_slice["time"],
                win_slice["umidade_media"],
                win_slice["pressao_media"],
                v1_win,
                v4_win,
            )
        ],
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    base_dir = Path(__file__).resolve().parent
    out_json = base_dir / "outlier_analysis.json"
    out_png = base_dir / "outlier_analysis.png"

    print("1. Coletando serie historica e construindo sinais causais...")
    raw_df = fetch_historical_weather()
    df_base = build_rich_dataset(raw_df)
    print(f"   Serie valida alinhada: {len(df_base)} dias ({df_base['time'].min().date()} a {df_base['time'].max().date()})")

    print("2. Executando estudo de ablacao walk-forward (6 variantes, zero leakage)...")
    oos_df, probs_map, n_folds = run_ablation_walk_forward(df_base)
    y_oos = oos_df["chove_amanha"].to_numpy()
    months = oos_df["time"].dt.month.to_numpy()
    dry_streak = oos_df["dry_streak_days"].to_numpy()

    masks = {
        "geral_oos": np.ones(len(oos_df), dtype=bool),
        "estacao_seca_ago_fev": np.isin(months, list(DRY_SEASON_MONTHS)),
        "nucleo_seco_set_jan": np.isin(months, list(DRY_CORE_MONTHS)),
        "quebra_seca_ago_fev_2d": np.isin(months, list(DRY_SEASON_MONTHS)) & (dry_streak >= 2),
        "quebra_seca_set_jan_2d": np.isin(months, list(DRY_CORE_MONTHS)) & (dry_streak >= 2),
    }

    # Percentis 90 e 95 da precipitacao no dia seguinte na estacao seca e nucleo seco
    dry_season_precip = oos_df.loc[masks["estacao_seca_ago_fev"], "precip_amanha"].to_numpy()
    dry_core_precip = oos_df.loc[masks["nucleo_seco_set_jan"], "precip_amanha"].to_numpy()

    ablation_summary: dict[str, dict] = {}
    for variant_name, probs in probs_map.items():
        v_res = {}
        for mask_name, mask in masks.items():
            v_res[mask_name] = compute_subset_metrics(y_oos[mask], probs[mask])
        v_res["outliers_fortes_10mm_set_jan"] = compute_strong_outlier_metrics(
            oos_df, probs, masks["nucleo_seco_set_jan"], threshold_mm=STRONG_OUTLIER_MM
        )
        v_res["outliers_fortes_10mm_quebra_set_jan"] = compute_strong_outlier_metrics(
            oos_df, probs, masks["quebra_seca_set_jan_2d"], threshold_mm=STRONG_OUTLIER_MM
        )
        ablation_summary[variant_name] = v_res

    print("3. Analisando sinais fisicos precursores e Top 10 eventos outlier...")
    precursor_set_jan = analyze_precursor_signals(oos_df, masks["quebra_seca_set_jan_2d"])
    precursor_ago_fev = analyze_precursor_signals(oos_df, masks["quebra_seca_ago_fev_2d"])
    top_10 = extract_top_outliers(oos_df, probs_map, top_n=10)

    results = {
        "metadata": {
            "full_start": df_base["time"].min().date().isoformat(),
            "full_end": df_base["time"].max().date().isoformat(),
            "n_total_valid_samples": int(len(df_base)),
            "oos_start": oos_df["time"].min().date().isoformat(),
            "oos_end": oos_df["time"].max().date().isoformat(),
            "n_folds": int(n_folds),
            "n_oos_samples": int(len(oos_df)),
            "dry_season_p90_mm": round(float(np.percentile(dry_season_precip, 90)), 2),
            "dry_season_p95_mm": round(float(np.percentile(dry_season_precip, 95)), 2),
            "dry_core_p90_mm": round(float(np.percentile(dry_core_precip, 90)), 2),
            "dry_core_p95_mm": round(float(np.percentile(dry_core_precip, 95)), 2),
        },
        "variant_features": VARIANT_SPECS,
        "ablation": ablation_summary,
        "precursor_signals_set_jan_dry2d": precursor_set_jan,
        "precursor_signals_ago_fev_dry2d": precursor_ago_fev,
        "top_10_outliers_set_jan": top_10,
    }

    zoom_info = generate_outlier_plot(results, df_base, oos_df, probs_map, out_png)
    results["zoom_case_study"] = zoom_info

    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"4. Concluido! JSON: {out_json} | PNG: {out_png}")
    print(json.dumps(results["ablation"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()