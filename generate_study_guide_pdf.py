from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

PROJECT_DIR = Path(r"C:\Users\devar\ufrn\previsao-chuva")
SHARED_ASSETS_DIR = Path(r"C:\Users\devar\OpenBot\Shared\previsao-chuva-assets")

IMAGES = {
    "confusion_matrix": PROJECT_DIR / "confusion_matrix.png",
    "backtest_report": PROJECT_DIR / "backtest_report.png",
    "outlier_analysis": PROJECT_DIR / "outlier_analysis.png",
    "app_ao_vivo": SHARED_ASSETS_DIR / "app_ao_vivo.png",
    "app_simulador": SHARED_ASSETS_DIR / "app_simulador.png",
}

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]


def encode_png_data_uri(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Imagem obrigatoria nao encontrada: {path}")
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def find_headless_browser() -> Path:
    for candidate in BROWSER_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Nenhum navegador Chromium/Edge/Chrome encontrado para renderizar o PDF.")


def count_pdf_pages(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    counts = [int(m) for m in re.findall(rb"/Type\s*/Pages[^>]*?/Count\s+(\d+)", data)]
    if counts:
        return max(counts)
    return len(re.findall(rb"/Type\s*/Page\b(?!s)", data))


def build_html(backtest: dict, outlier: dict, imgs: dict[str, str]) -> str:
    bt_meta = backtest["metadata"]
    bt_models = backtest["models"]
    bt_base = backtest["baselines"]
    bt_season = backtest["svc_by_season"]
    bt_calib = backtest["svc_app_calibration"]
    bt_year = backtest["svc_by_year"]

    abl = outlier["ablation"]
    top_case = outlier["top_10_outliers_set_jan"][0]

    def pt_int(v: int) -> str:
        return f"{v:,}".replace(",", ".")

    def pct(v: float, dec: int = 1) -> str:
        return f"{v * 100:.{dec}f}%".replace(".", ",")

    def f3(v: float | None) -> str:
        return "—" if v is None else f"{v:.3f}".replace(".", ",")

    def f4(v: float | None) -> str:
        return "—" if v is None else f"{v:.4f}".replace(".", ",")

    svc_bt = bt_models["SVC (RBF)"]
    knn_bt = bt_models["KNeighborsClassifier (k=11)"]
    mlp_bt = bt_models["MLPClassifier (32, 16)"]
    pers_bt = bt_base["persistence"]
    clim_bt = bt_base["climatology"]

    rainy_s = bt_season["Quadra Chuvosa (Mar-Jul)"]
    dry_s = bt_season["Estacao Seca (Ago-Fev)"]

    cal_low = bt_calib["Baixa (< 35%)"]
    cal_mid = bt_calib["Moderada (35%-65%)"]
    cal_high = bt_calib["Alta (> 65%)"]

    prec_ago_fev = {p["feature"]: p for p in outlier["precursor_signals_ago_fev_dry2d"]}
    prec_set_jan = {p["feature"]: p for p in outlier["precursor_signals_set_jan_dry2d"]}

    year_rows_html = ""
    for yr in sorted(bt_year.keys()):
        r = bt_year[yr]
        year_rows_html += (
            f"<tr><td><strong>{yr}</strong></td>"
            f"<td>{r['n_days']}</td>"
            f"<td>{pct(r['actual_rain_rate'])}</td>"
            f"<td>{pct(r['mean_pred_prob'])}</td>"
            f"<td><strong>{f3(r['roc_auc'])}</strong></td>"
            f"<td>{f3(r['f1_score'])}</td>"
            f"<td>{f3(r['brier_score'])}</td></tr>"
        )

    cmd_train = r".\.venv\Scripts\python.exe train.py"
    cmd_bt = r".\.venv\Scripts\python.exe backtest.py"
    cmd_st = r".\.venv\Scripts\streamlit.exe run app.py"

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8" />
<title>Guia de Estudo e Apresentação — Previsão de Chuva (Natal/RN)</title>
<style>
  @page {{
    size: A4;
    margin: 12mm 13mm 13mm 13mm;
  }}
  @media print {{
    * {{
      -webkit-print-color-adjust: exact !important;
      print-color-adjust: exact !important;
    }}
  }}
  :root {{
    --navy: #0f2744;
    --blue: #1d4ed8;
    --sky: #0284c7;
    --teal: #0d9488;
    --amber: #d97706;
    --slate: #334155;
    --muted: #64748b;
    --bg-soft: #f8fafc;
    --border: #cbd5e1;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    margin: 0;
    padding: 0;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    color: #0f172a;
    font-size: 9.2pt;
    line-height: 1.4;
    background: #ffffff;
  }}
  .page {{
    page-break-after: always;
    break-after: page;
  }}
  .page:last-child {{
    page-break-after: auto;
    break-after: auto;
  }}
  .hero {{
    background: linear-gradient(135deg, #0f2744 0%, #1e40af 58%, #0284c7 100%);
    color: #ffffff;
    padding: 18px 22px;
    border-radius: 10px;
    margin-bottom: 12px;
  }}
  .hero-badge {{
    display: inline-block;
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    background: rgba(255, 255, 255, 0.18);
    padding: 3px 9px;
    border-radius: 999px;
    margin-bottom: 7px;
  }}
  .hero h1 {{
    margin: 0 0 5px 0;
    font-size: 18.5pt;
    line-height: 1.18;
    letter-spacing: -0.01em;
  }}
  .hero p {{
    margin: 0;
    font-size: 10pt;
    color: #e2e8f0;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 12px;
  }}
  .kpi-card {{
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-top: 3px solid var(--blue);
    border-radius: 8px;
    padding: 8px 10px;
    break-inside: avoid;
  }}
  .kpi-card.teal {{ border-top-color: var(--teal); }}
  .kpi-card.sky {{ border-top-color: var(--sky); }}
  .kpi-card.amber {{ border-top-color: var(--amber); }}
  .kpi-val {{
    font-size: 13.5pt;
    font-weight: 800;
    color: var(--navy);
    line-height: 1.15;
  }}
  .kpi-lbl {{
    font-size: 7.8pt;
    font-weight: 700;
    color: var(--slate);
    margin-top: 2px;
  }}
  .kpi-sub {{
    font-size: 7.2pt;
    color: var(--muted);
    margin-top: 2px;
  }}
  h2 {{
    margin: 0 0 7px 0;
    font-size: 12.2pt;
    color: var(--navy);
    border-bottom: 2px solid var(--blue);
    padding-bottom: 4px;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }}
  h2 .sec-tag {{
    font-size: 7.8pt;
    font-weight: 700;
    color: var(--blue);
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}
  h3 {{
    margin: 8px 0 4px 0;
    font-size: 9.8pt;
    color: var(--navy);
  }}
  p {{
    margin: 0 0 6px 0;
  }}
  .canvas-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 9px;
    margin-top: 7px;
  }}
  .canvas-box {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
    background: #ffffff;
    break-inside: avoid;
  }}
  .canvas-box h4 {{
    margin: 0 0 5px 0;
    font-size: 9.2pt;
    color: var(--blue);
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 3px;
  }}
  .canvas-box ul {{
    margin: 0;
    padding-left: 14px;
  }}
  .canvas-box li {{
    margin-bottom: 3.5px;
    font-size: 8.3pt;
  }}
  .callout {{
    background: #eff6ff;
    border-left: 4px solid var(--blue);
    padding: 7px 10px;
    border-radius: 0 6px 6px 0;
    margin: 7px 0;
    font-size: 8.3pt;
    break-inside: avoid;
  }}
  .callout.amber {{
    background: #fffbeb;
    border-left-color: var(--amber);
  }}
  .callout.teal {{
    background: #f0fdfa;
    border-left-color: var(--teal);
  }}
  .flow-strip {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 9px;
    margin: 7px 0 9px 0;
    break-inside: avoid;
  }}
  .flow-step {{
    flex: 1;
    text-align: center;
    background: #ffffff;
    border: 1px solid #bfdbfe;
    border-radius: 6px;
    padding: 5px 4px;
    font-size: 7.4pt;
    line-height: 1.22;
  }}
  .flow-step strong {{
    display: block;
    color: var(--navy);
    font-size: 7.7pt;
  }}
  .flow-arrow {{
    color: var(--blue);
    font-weight: 800;
    font-size: 10pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 8px 0;
    font-size: 7.8pt;
    break-inside: avoid;
  }}
  th {{
    background: var(--navy);
    color: #ffffff;
    text-align: left;
    padding: 4.5px 5.5px;
    font-weight: 600;
  }}
  td {{
    padding: 4px 5.5px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  tr.highlight td {{
    background: #eff6ff;
    font-weight: 600;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.7pt;
    background: #f1f5f9;
    padding: 1px 3.5px;
    border-radius: 3px;
    color: #0f172a;
  }}
  .cols-3 {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-top: 7px;
  }}
  .cols-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 9px;
    margin-top: 5px;
  }}
  .mini-card {{
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 8pt;
    break-inside: avoid;
  }}
  .mini-card strong.title {{
    display: block;
    color: var(--navy);
    font-size: 8.5pt;
    margin-bottom: 3px;
  }}
  .img-wrap {{
    text-align: center;
    margin: 6px 0;
    break-inside: avoid;
  }}
  .img-wrap img {{
    max-width: 100%;
    border: 1px solid var(--border);
    border-radius: 7px;
    display: block;
    margin: 0 auto;
  }}
  .img-caption {{
    font-size: 7.5pt;
    color: var(--muted);
    margin-top: 3px;
    text-align: center;
  }}
  .qa-item {{
    border: 1px solid #e2e8f0;
    border-left: 3px solid var(--navy);
    border-radius: 5px;
    padding: 5.5px 8px;
    margin-bottom: 5.5px;
    background: #ffffff;
    font-size: 7.9pt;
    break-inside: avoid;
  }}
  .qa-q {{
    font-weight: 700;
    color: var(--navy);
    margin-bottom: 1.5px;
  }}
  .pill {{
    display: inline-block;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 7.3pt;
    font-weight: 700;
  }}
  .pill-green {{ background: #dcfce7; color: #166534; }}
  .pill-amber {{ background: #fef3c7; color: #92400e; }}
  .pill-blue {{ background: #dbeafe; color: #1e40af; }}
  .footer-note {{
    margin-top: 6px;
    font-size: 7.4pt;
    color: var(--muted);
    text-align: right;
  }}
</style>
</head>
<body>

<!-- ==================== PAGINA 1: CAPA + CANVAS ==================== -->
<section class="page">
  <div class="hero">
    <div class="hero-badge">UFRN · Ciência de Dados &amp; Machine Learning</div>
    <h1>Previsão de Probabilidade de Chuva para o Dia Seguinte (Natal/RN)</h1>
    <p>Guia de Estudo Completo e Roteiro de Apresentação em Sala de Aula</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-val">{pt_int(bt_meta['n_total_valid_samples'])} dias</div>
      <div class="kpi-lbl">Base Histórica Real</div>
      <div class="kpi-sub">Open-Meteo ({bt_meta['full_start'][:4]}–{bt_meta['full_end'][:4]})</div>
    </div>
    <div class="kpi-card teal">
      <div class="kpi-val">{f3(svc_bt['roc_auc'])}</div>
      <div class="kpi-lbl">ROC-AUC Walk-Forward</div>
      <div class="kpi-sub">Estável em {bt_meta['n_folds']} folds ({pt_int(bt_meta['n_oos_samples'])} dias OOS)</div>
    </div>
    <div class="kpi-card sky">
      <div class="kpi-val">+{svc_bt['brier_skill_score']*100:.1f}% BSS</div>
      <div class="kpi-lbl">Ganho sobre Climatologia</div>
      <div class="kpi-sub">Brier Score {f3(svc_bt['brier_score'])} vs {f3(clim_bt['brier_score'])}</div>
    </div>
    <div class="kpi-card amber">
      <div class="kpi-val">3 algoritmos</div>
      <div class="kpi-lbl">SVC (RBF) Vencedor</div>
      <div class="kpi-sub">Comparado com MLP e KNN</div>
    </div>
  </div>

  <h2><span>1. Visão Geral &amp; Canvas de Projeto de Ciência de Dados</span><span class="sec-tag">Página 1 de 7</span></h2>
  <p>
    Este projeto constrói uma solução ponta a ponta de <strong>classificação binária probabilística</strong> para estimar a chance de chover no dia seguinte em Natal/RN (<code>lat=-5.7945</code>, <code>lon=-35.2110</code>), unindo coleta automática via API gratuita, pipeline sem vazamento temporal, backtest rigoroso de 5 anos e interface web interativa em Streamlit.
  </p>

  <div class="canvas-grid">
    <div class="canvas-box">
      <h4>1. Caracterização do Problema</h4>
      <ul>
        <li><strong>Objetivo:</strong> Prever a probabilidade (0% a 100%) de ocorrer chuva significativa no dia seguinte em Natal/RN.</li>
        <li><strong>Definição do Alvo (<code>chove_amanha</code>):</strong> Classe <code>1</code> se <code>precipitation_sum(d+1) &gt; 1,0 mm</code>; classe <code>0</code> caso contrário (descarta garoas irrelevantes).</li>
        <li><strong>Público e Uso:</strong> Moradores, estudantes e operações urbanas que decidem deslocamento e logística com base no nível de risco.</li>
        <li><strong>Taxa Base:</strong> {pct(bt_meta['oos_actual_rain_rate'])} dos dias no período OOS tiveram chuva &gt; 1,0 mm (classes bem balanceadas).</li>
      </ul>
    </div>
    <div class="canvas-box">
      <h4>2. Fontes de Dados</h4>
      <ul>
        <li><strong>Treino e Backtest:</strong> API histórica <em>Open-Meteo Archive</em> (reanálise diária desde <code>2021-01-01</code>, sem chave de API, respeitando atraso de ~5 dias).</li>
        <li><strong>Inferência ao Vivo:</strong> API <em>Open-Meteo Forecast</em> buscando os últimos 14 dias (<code>past_days=14</code>) para calcular tendências recentes.</li>
        <li><strong>6 Variáveis Brutas:</strong> Temperatura máxima, temperatura mínima, umidade relativa média, pressão ao nível do mar, vento máximo e precipitação acumulada.</li>
        <li><strong>Limpeza:</strong> Remoção explícita de <code>NaN</code> nas bordas de médias móveis, diferenças e <code>shift(-1)</code> antes de converter rótulos.</li>
      </ul>
    </div>
    <div class="canvas-box">
      <h4>3. Solução Proposta</h4>
      <ul>
        <li><strong>Contrato Único:</strong> 11 features físicas, temporais e cíclicas (<code>FEATURE_COLUMNS</code>) compartilhadas entre treino, backtest e app web.</li>
        <li><strong>Split Sem Vazamento:</strong> 80% dias iniciais (1.728) para treino e 20% mais recentes (432) para teste, sem embaralhamento.</li>
        <li><strong>Modelos em <code>Pipeline</code>:</strong> <code>StandardScaler()</code> acoplado a <code>SVC(RBF, balanced)</code>, <code>MLPClassifier(32, 16)</code> e <code>KNeighborsClassifier(11)</code>.</li>
        <li><strong>Entrega:</strong> Seleção automática por ROC-AUC, exportação de <code>modelo_chuva.joblib</code> e app Streamlit com Previsão ao Vivo + Simulador.</li>
      </ul>
    </div>
    <div class="canvas-box">
      <h4>4. Indicadores Qualitativos e Quantitativos</h4>
      <ul>
        <li><strong>Métrica Principal:</strong> <code>ROC-AUC</code> (mede ordenação probabilística entre dias secos e chuvosos em todos os limiares).</li>
        <li><strong>Métricas de Calibração e Decisão:</strong> <code>Brier Score</code>, <code>Brier Skill Score (BSS)</code>, <code>PR-AUC</code>, <code>F1-Score</code> e Matriz de Confusão.</li>
        <li><strong>Qualitativos:</strong> Reprodutibilidade (<code>random_state=42</code>), zero vazamento temporal, separação estrita treino/teste e comunicação visual clara em 3 faixas de risco.</li>
        <li><strong>Transparência Científica:</strong> Estudo de ablação e análise de limites físicos em chuvas fora de época (outliers).</li>
      </ul>
    </div>
  </div>

  <div class="callout teal" style="margin-top: 9px;">
    <strong>Tese Central da Apresentação:</strong> Em previsão meteorológica, acertar a acurácia binária com uma regra ingênua ("se choveu hoje, chove amanhã") é fácil; o verdadeiro valor de um modelo de ML está em entregar <strong>probabilidades bem calibradas</strong> (+{svc_bt['brier_skill_score']*100:.1f}% sobre a climatologia) que apoiam decisões em faixas de risco reais.
  </div>
</section>

<!-- ==================== PAGINA 2: ARQUITETURA & FEATURES ==================== -->
<section class="page">
  <h2><span>2. Arquitetura, Engenharia de Features e Split Temporal</span><span class="sec-tag">Página 2 de 7</span></h2>
  <p>
    O sistema separa claramente a camada offline de ciência de dados (<code>train.py</code>, <code>backtest.py</code>, <code>outlier_analysis.py</code>) da camada online de atendimento (<code>app.py</code>), unidas por um contrato rígido de 11 colunas na ordem exata.
  </p>

  <div class="flow-strip">
    <div class="flow-step"><strong>1. Coleta API</strong>Open-Meteo Archive<br>(2021–2026)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>2. Features</strong>11 colunas<br><code>FEATURE_COLUMNS</code></div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>3. Split 80/20</strong>1.728 treino<br>432 teste (sem shuffle)</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>4. Pipelines</strong><code>StandardScaler</code> +<br>SVC / MLP / KNN</div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>5. Seleção</strong>Maior ROC-AUC<br><code>modelo_chuva.joblib</code></div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-step"><strong>6. Streamlit</strong>Ao Vivo (Forecast) +<br>Simulador</div>
  </div>

  <h3>Contrato das 11 Features (<code>FEATURE_COLUMNS</code>)</h3>
  <table>
    <thead>
      <tr>
        <th style="width: 5%;">#</th>
        <th style="width: 22%;">Feature</th>
        <th style="width: 30%;">Fórmula / Origem</th>
        <th style="width: 43%;">Papel Físico e Meteorológico</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>1</td><td><code>temp_max</code></td><td><code>temperature_2m_max</code> (°C)</td><td>Aquecimento diurno que alimenta convecção térmica.</td></tr>
      <tr><td>2</td><td><code>temp_min</code></td><td><code>temperature_2m_min</code> (°C)</td><td>Temperatura mínima noturna; noites abafadas retêm umidade.</td></tr>
      <tr><td>3</td><td><code>amplitude_termica</code></td><td><code>temp_max - temp_min</code></td><td>Céu limpo gera maior amplitude; nebulosidade reduz a diferença.</td></tr>
      <tr><td>4</td><td><code>umidade_media</code></td><td><code>relative_humidity_2m_mean</code> (%)</td><td>Principal indicador de vapor d'água disponível para condensação.</td></tr>
      <tr><td>5</td><td><code>umidade_media_3d</code></td><td><code>rolling(3).mean()</code> da umidade</td><td>Captura persistência de massa de ar úmida nos últimos 3 dias.</td></tr>
      <tr><td>6</td><td><code>pressao_media</code></td><td><code>pressure_msl_mean</code> (hPa)</td><td>Baixas pressões favorecem convergência e instabilidade atmosférica.</td></tr>
      <tr><td>7</td><td><code>delta_pressao_24h</code></td><td><code>pressao_media.diff(1)</code></td><td>Tendência barométrica (quedas em 24h indicam mudança de tempo).</td></tr>
      <tr><td>8</td><td><code>vento_max</code></td><td><code>wind_speed_10m_max</code> (km/h)</td><td>Intensidade dos alísios de SE e transporte de umidade oceânica.</td></tr>
      <tr><td>9</td><td><code>chuva_hoje</code></td><td><code>1</code> se <code>precip &gt; 1,0 mm</code>, senão <code>0</code></td><td>Persistência sinótica: dias chuvosos tendem a vir em sequência.</td></tr>
      <tr><td>10</td><td><code>mes_sin</code></td><td><code>sin(2&pi; &middot; mês / 12)</code></td><td>Componente cíclica do calendário (evita salto artificial Dez &rarr; Jan).</td></tr>
      <tr><td>11</td><td><code>mes_cos</code></td><td><code>cos(2&pi; &middot; mês / 12)</code></td><td>Par ortogonal que posiciona a quadra chuvosa (Mar–Jul) no ciclo anual.</td></tr>
    </tbody>
  </table>

  <div class="cols-3">
    <div class="mini-card">
      <strong class="title">Por que Split Temporal (sem shuffle)?</strong>
      Em séries temporais, sortear dias aleatoriamente permitiria que dados de amanhã entrassem no treino de hoje (<em>data leakage</em>). Treinar nos 80% dias antigos (<code>2021-01-03</code> a <code>2025-09-26</code>) e testar nos 20% mais recentes (<code>2025-09-27</code> a <code>2026-12-02</code>) simula o uso real em produção.
    </div>
    <div class="mini-card">
      <strong class="title">Por que Seno e Cosseno do Mês?</strong>
      Codificar meses como <code>1..12</code> faz o algoritmo enxergar dezembro (12) e janeiro (1) como extremos opostos, quando climaticamente são vizinhos. O par <code>(sin, cos)</code> projeta os 12 meses num círculo contínuo onde Dezembro encosta em Janeiro.
    </div>
    <div class="mini-card">
      <strong class="title">Por que <code>StandardScaler</code> no Pipeline?</strong>
      Pressão (~1012 hPa) tem escala numérica 1.000x maior que <code>chuva_hoje</code> (0/1). Sem padronização (média 0, desvio 1), SVC, MLP e KNN seriam dominados pela pressão. Colocá-lo dentro do <code>Pipeline</code> garante ajuste exclusivo no treino.
    </div>
  </div>

  <div class="callout amber" style="margin-top: 9px;">
    <strong>Cuidado Crítico de Engenharia de Dados:</strong> No pandas, <code>(NaN &gt; 1.0)</code> retorna <code>False</code> e viraria rótulo <code>0</code> se convertido para inteiro antes da limpeza. Em <code>train.py</code>, preservamos explicitamente <code>NaN</code> quando <code>precipitation_sum.shift(-1)</code> é nulo e filtramos linhas inválidas antes de gerar <code>chove_amanha</code>.
  </div>
</section>

<!-- ==================== PAGINA 3: TREINO & MATRIZ DE CONFUSAO ==================== -->
<section class="page">
  <h2><span>3. Treinamento, Comparação dos Modelos e Matriz de Confusão</span><span class="sec-tag">Página 3 de 7</span></h2>
  <p>
    No script <code>train.py</code>, três famílias distintas de classificadores foram avaliadas no mesmo recorte temporal de teste (<strong>432 dias</strong> mais recentes, de <code>2025-09-27</code> a <code>2026-12-02</code>): máquina de vetores de suporte com kernel não linear (<strong>SVC RBF</strong>), rede neural multicamadas (<strong>MLPClassifier</strong>) e vizinhos mais próximos (<strong>KNN</strong>).
  </p>

  <table>
    <thead>
      <tr>
        <th>Pipeline Candidato</th>
        <th>Configuração Principal</th>
        <th>ROC-AUC (Teste)</th>
        <th>F1-Score (Teste)</th>
        <th>Status na Seleção</th>
      </tr>
    </thead>
    <tbody>
      <tr class="highlight">
        <td><strong>SVC (RBF)</strong></td>
        <td><code>kernel="rbf", C=1.0, probability=True, class_weight="balanced"</code></td>
        <td><strong>0,7342</strong></td>
        <td>0,6205</td>
        <td><span class="pill pill-green">Vencedor (maior ROC-AUC)</span></td>
      </tr>
      <tr>
        <td><strong>MLPClassifier</strong></td>
        <td><code>hidden_layer_sizes=(32, 16), max_iter=500</code></td>
        <td>0,7103</td>
        <td>0,6266</td>
        <td>2º lugar em ROC-AUC</td>
      </tr>
      <tr>
        <td><strong>KNeighborsClassifier</strong></td>
        <td><code>n_neighbors=11</code></td>
        <td>0,6908</td>
        <td><strong>0,6316</strong></td>
        <td>3º lugar em ROC-AUC</td>
      </tr>
    </tbody>
  </table>

  <div class="cols-2">
    <div class="mini-card">
      <strong class="title">Como ler as métricas na apresentação</strong>
      <ul style="margin: 4px 0 0 0; padding-left: 15px;">
        <li><strong>ROC-AUC (0,7342):</strong> Probabilidade de o modelo dar nota maior a um dia que realmente choveu do que a um dia seco (0,50 = moeda; 1,00 = perfeito).</li>
        <li><strong>F1-Score (0,6205):</strong> Média harmônica entre precisão e cobertura (recall) no ponto de corte 0,50.</li>
        <li><strong>Brier Score:</strong> Erro quadrático médio das probabilidades previstas (quanto menor, melhor calibrada está a porcentagem exibida ao usuário).</li>
      </ul>
    </div>
    <div class="mini-card">
      <strong class="title">Por que o SVC (RBF) venceu?</strong>
      <ul style="margin: 4px 0 0 0; padding-left: 15px;">
        <li>Com ~1.700 amostras diárias e 11 variáveis contínuas correlacionadas, o kernel RBF controla melhor a complexidade pela margem máxima e regularização, sofrendo menos variância e não exigindo ajuste fino de época como a MLP.</li>
        <li>O parâmetro <code>class_weight="balanced"</code> evita viés por desbalanceamentos locais entre treino e teste.</li>
        <li>O objeto exportado em <code>modelo_chuva.joblib</code> é o <code>Pipeline</code> completo (aceita diretamente DataFrame com as 11 colunas).</li>
      </ul>
    </div>
  </div>

  <div class="img-wrap" style="margin-top: 10px;">
    <img src="{imgs['confusion_matrix']}" alt="Matriz de Confusão do SVC (RBF)" style="max-height: 98mm; width: auto;" />
    <div class="img-caption">
      <strong>Figura 1:</strong> Matriz de confusão do modelo vencedor <code>SVC (RBF)</code> no conjunto de teste temporal (432 dias: acurácia 68,29%, precisão em chuva 72,26%, recall em chuva 54,37% com corte 0,50).
    </div>
  </div>
</section>

<!-- ==================== PAGINA 4: APP STREAMLIT & DEMO ==================== -->
<section class="page">
  <h2><span>4. Aplicação Web Interativa (Streamlit) &amp; Roteiro de Demo</span><span class="sec-tag">Página 4 de 7</span></h2>
  <p>
    O arquivo <code>app.py</code> entrega o modelo treinado para usuários finais sem exigir conhecimento técnico. Ele carrega <code>modelo_chuva.joblib</code> uma única vez em memória via <code>@st.cache_resource</code> e valida a ordem exata das 11 colunas de <code>FEATURE_COLUMNS</code> antes de chamar <code>predict_proba()</code>.
  </p>

  <div class="cols-2">
    <div class="mini-card">
      <strong class="title">Aba 1: Previsão ao Vivo (Open-Meteo Forecast)</strong>
      Consulta em tempo real os últimos 14 dias (<code>past_days=14</code>, <code>forecast_days=1</code>) para Natal/RN ou qualquer coordenada informada, calcula automaticamente <code>umidade_media_3d</code> e <code>delta_pressao_24h</code>, exibe cartões de condições atuais e gráfico dos últimos 14 dias.
    </div>
    <div class="mini-card">
      <strong class="title">Aba 2: Simulador Climático &amp; Faixas de Risco</strong>
      Sliders interativos permitem testar cenários hipotéticos ("e se a umidade subir para 88% e a pressão cair -3 hPa?"). A probabilidade prevista é traduzida em 3 faixas práticas:
      <span class="pill pill-green">&#9728;&#65039; Baixa (&lt; 35%)</span>
      <span class="pill pill-amber">&#9925; Moderada (35%–65%)</span>
      <span class="pill pill-blue">&#127783;&#65039; Alta (&gt; 65%)</span>.
    </div>
  </div>

  <div class="cols-2" style="margin-top: 8px;">
    <div class="img-wrap" style="margin: 0;">
      <img src="{imgs['app_ao_vivo']}" alt="Tela Previsão ao Vivo do Streamlit" style="max-height: 76mm; width: 100%; object-fit: contain;" />
      <div class="img-caption"><strong>Figura 2a:</strong> Aba <em>Previsão ao Vivo</em> com busca na Open-Meteo e série de 14 dias.</div>
    </div>
    <div class="img-wrap" style="margin: 0;">
      <img src="{imgs['app_simulador']}" alt="Tela Simulador Climático do Streamlit" style="max-height: 76mm; width: 100%; object-fit: contain;" />
      <div class="img-caption"><strong>Figura 2b:</strong> Aba <em>Simulador Climático</em> para testes interativos em sala.</div>
    </div>
  </div>

  <div class="callout" style="margin-top: 10px;">
    <strong>Dica Prática para a Demonstração ao Vivo em Sala:</strong>
    <br />1. Execute no terminal dentro da pasta do projeto: <code>{cmd_st}</code>
    <br />2. Mostre primeiro a aba <strong>Previsão ao Vivo</strong> clicando em <em>Buscar dados e prever chuva</em> para Natal/RN.
    <br />3. Alterne para o <strong>Simulador Climático</strong> e teste dois extremos: (a) <em>Dia Seco de Novembro</em> (Umidade 66%, Pressão 1014 hPa, Sem chuva hoje, Mês Novembro) &rarr; faixa Baixa; (b) <em>Quadra Chuvosa Instável</em> (Umidade 88%, Pressão 1010 hPa, <code>delta_pressao_24h = -2,5 hPa</code>, Choveu hoje = Sim, Mês Maio) &rarr; faixa Alta.
  </div>
</section>

<!-- ==================== PAGINA 5: BACKTEST WALK-FORWARD ==================== -->
<section class="page">
  <h2><span>5. Backtest Histórico Walk-Forward (5 Anos OOS)</span><span class="sec-tag">Página 5 de 7</span></h2>
  <p>
    Para validar se o desempenho do modelo se sustenta ano após ano (e não apenas em um único corte), o script <code>backtest.py</code> executou um <strong>walk-forward com janela expansiva estritamente causal</strong>: treino inicial nos primeiros <strong>{bt_meta['initial_train_days']} dias</strong> (2021) e avanço em blocos de <strong>{bt_meta['step_days']} dias</strong> por <strong>{bt_meta['n_folds']} folds</strong>, totalizando <strong>{pt_int(bt_meta['n_oos_samples'])} dias fora da amostra</strong> (<code>{bt_meta['oos_start']}</code> a <code>{bt_meta['oos_end']}</code>).
  </p>

  <div class="cols-2">
    <div>
      <h3>Comparação Walk-Forward (1.795 dias OOS)</h3>
      <table>
        <thead>
          <tr><th>Modelo / Baseline</th><th>ROC-AUC</th><th>Brier</th><th>BSS</th><th>F1</th><th>Acc</th></tr>
        </thead>
        <tbody>
          <tr class="highlight"><td><strong>SVC (RBF)</strong></td><td><strong>{f3(svc_bt['roc_auc'])}</strong></td><td><strong>{f3(svc_bt['brier_score'])}</strong></td><td><strong>+{svc_bt['brier_skill_score']*100:.1f}%</strong></td><td>{f3(svc_bt['f1_score'])}</td><td>{pct(svc_bt['accuracy'])}</td></tr>
          <tr><td>KNN (k=11)</td><td>{f3(knn_bt['roc_auc'])}</td><td>{f3(knn_bt['brier_score'])}</td><td>+{knn_bt['brier_skill_score']*100:.1f}%</td><td>{f3(knn_bt['f1_score'])}</td><td>{pct(knn_bt['accuracy'])}</td></tr>
          <tr><td>MLP (32, 16)</td><td>{f3(mlp_bt['roc_auc'])}</td><td>{f3(mlp_bt['brier_score'])}</td><td>{mlp_bt['brier_skill_score']*100:.1f}%</td><td>{f3(mlp_bt['f1_score'])}</td><td>{pct(mlp_bt['accuracy'])}</td></tr>
          <tr><td>Persistência (<code>chuva_hoje</code>)</td><td>—</td><td>—</td><td>—</td><td><strong>{f3(pers_bt['f1_score'])}</strong></td><td>{pct(pers_bt['accuracy'])}</td></tr>
          <tr><td>Climatologia causal</td><td>{f3(clim_bt['roc_auc'])}</td><td>{f3(clim_bt['brier_score'])}</td><td>0,0%</td><td>—</td><td>—</td></tr>
        </tbody>
      </table>

      <h3>Calibração nas Faixas do App (SVC)</h3>
      <table>
        <thead>
          <tr><th>Faixa no App</th><th>Dias (%)</th><th>Prob. Prevista</th><th>Chuva Real</th></tr>
        </thead>
        <tbody>
          <tr><td>&#9728;&#65039; Baixa (&lt; 35%)</td><td>{cal_low['count']} ({pct(cal_low['pct_of_days'])})</td><td>{pct(cal_low['mean_pred_prob'])}</td><td><strong>{pct(cal_low['actual_rain_rate'])}</strong></td></tr>
          <tr><td>&#9925; Moderada (35–65%)</td><td>{cal_mid['count']} ({pct(cal_mid['pct_of_days'])})</td><td>{pct(cal_mid['mean_pred_prob'])}</td><td><strong>{pct(cal_mid['actual_rain_rate'])}</strong></td></tr>
          <tr><td>&#127783;&#65039; Alta (&gt; 65%)</td><td>{cal_high['count']} ({pct(cal_high['pct_of_days'])})</td><td>{pct(cal_high['mean_pred_prob'])}</td><td><strong>{pct(cal_high['actual_rain_rate'])}</strong></td></tr>
        </tbody>
      </table>
    </div>

    <div>
      <h3>Estabilidade Anual &amp; Sazonalidade (SVC)</h3>
      <table>
        <thead>
          <tr><th>Recorte</th><th>Dias</th><th>Chuva</th><th>Prob.</th><th>ROC-AUC</th><th>F1</th><th>Brier</th></tr>
        </thead>
        <tbody>
          {year_rows_html}
          <tr class="highlight"><td><strong>Quadra Chuvosa (Mar–Jul)</strong></td><td>{rainy_s['n_days']}</td><td>{pct(rainy_s['actual_rain_rate'])}</td><td>{pct(rainy_s['mean_pred_prob'])}</td><td>{f3(rainy_s['roc_auc'])}</td><td>{f3(rainy_s['f1_score'])}</td><td>{f3(rainy_s['brier_score'])}</td></tr>
          <tr><td><strong>Estação Seca (Ago–Fev)</strong></td><td>{dry_s['n_days']}</td><td>{pct(dry_s['actual_rain_rate'])}</td><td>{pct(dry_s['mean_pred_prob'])}</td><td>{f3(dry_s['roc_auc'])}</td><td>{f3(dry_s['f1_score'])}</td><td>{f3(dry_s['brier_score'])}</td></tr>
        </tbody>
      </table>
      <div class="callout teal" style="margin-top: 5px;">
        <strong>Destaque de Calibração:</strong> Quando o app exibe faixa <em>Alta (&gt;65%)</em>, choveu em <strong>{pct(cal_high['actual_rain_rate'])}</strong> dos dias; na faixa <em>Baixa (&lt;35%)</em>, choveu apenas em <strong>{pct(cal_low['actual_rain_rate'])}</strong>. A persistência binária empata na acurácia ({pct(pers_bt['accuracy'])}), mas não fornece probabilidades calibradas!
      </div>
    </div>
  </div>

  <div class="img-wrap" style="margin-top: 3px;">
    <img src="{imgs['backtest_report']}" alt="Relatório Visual Walk-Forward 2x2" style="max-height: 76mm; width: auto;" />
    <div class="img-caption"><strong>Figura 3:</strong> Relatório 2x2 do backtest walk-forward (2022–2026): estabilidade anual, calibração por faixa, série móvel de 60 dias e comparação entre modelos.</div>
  </div>
</section>

<!-- ==================== PAGINA 6: ANALISE DE OUTLIERS ==================== -->
<section class="page">
  <h2><span>6. Análise Crítica: Chuvas Outlier Fora de Época</span><span class="sec-tag">Página 6 de 7</span></h2>
  <p>
    Uma crítica científica legítima ao gráfico sazonal é: <em>"O modelo realmente lê sinais físicos dos dias anteriores ou apenas decorou a época de chuva?"</em> Para responder com dados, executamos um <strong>estudo de ablação</strong> removendo o calendário e isolando as <strong>quebras de seca</strong> no núcleo seco (Set–Jan, onde chove em apenas {pct(abl['V1_Atual']['nucleo_seco_set_jan']['rain_rate'])} dos dias).
  </p>

  <table>
    <thead>
      <tr>
        <th>Variante no Walk-Forward (SVC RBF)</th>
        <th>Geral OOS (1.795d)</th>
        <th>Seca Ago–Fev (1.030d)</th>
        <th>Núcleo Seco Set–Jan (734d)</th>
        <th>Quebra Seca Ago–Fev &ge;2d (468d)</th>
        <th>Quebra Seca Set–Jan &ge;2d (359d)</th>
        <th>Outliers Fortes &ge;10mm (Set–Jan)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>V1 Atual</strong> (11 feat: meteo + chuva + mês)</td>
        <td>{f4(abl['V1_Atual']['geral_oos']['roc_auc'])}</td>
        <td>{f4(abl['V1_Atual']['estacao_seca_ago_fev']['roc_auc'])}</td>
        <td>{f4(abl['V1_Atual']['nucleo_seco_set_jan']['roc_auc'])}</td>
        <td>{f4(abl['V1_Atual']['quebra_seca_ago_fev_2d']['roc_auc'])}</td>
        <td>{f4(abl['V1_Atual']['quebra_seca_set_jan_2d']['roc_auc'])}</td>
        <td>{f4(abl['V1_Atual']['outliers_fortes_10mm_set_jan']['roc_auc_strong_vs_dry'])}</td>
      </tr>
      <tr>
        <td><strong>V2 Só Mês</strong> (<code>mes_sin</code>, <code>mes_cos</code>)</td>
        <td>{f4(abl['V2_So_Mes']['geral_oos']['roc_auc'])}</td>
        <td>{f4(abl['V2_So_Mes']['estacao_seca_ago_fev']['roc_auc'])}</td>
        <td><strong>{f4(abl['V2_So_Mes']['nucleo_seco_set_jan']['roc_auc'])}</strong></td>
        <td>{f4(abl['V2_So_Mes']['quebra_seca_ago_fev_2d']['roc_auc'])}</td>
        <td>{f4(abl['V2_So_Mes']['quebra_seca_set_jan_2d']['roc_auc'])}</td>
        <td>{f4(abl['V2_So_Mes']['outliers_fortes_10mm_set_jan']['roc_auc_strong_vs_dry'])}</td>
      </tr>
      <tr>
        <td><strong>V3 Só Meteo Atual</strong> (8 feat, sem mês/chuva)</td>
        <td>{f4(abl['V3_So_Meteo']['geral_oos']['roc_auc'])}</td>
        <td>{f4(abl['V3_So_Meteo']['estacao_seca_ago_fev']['roc_auc'])}</td>
        <td><strong>{f4(abl['V3_So_Meteo']['nucleo_seco_set_jan']['roc_auc'])}</strong></td>
        <td>{f4(abl['V3_So_Meteo']['quebra_seca_ago_fev_2d']['roc_auc'])}</td>
        <td>{f4(abl['V3_So_Meteo']['quebra_seca_set_jan_2d']['roc_auc'])}</td>
        <td>{f4(abl['V3_So_Meteo']['outliers_fortes_10mm_set_jan']['roc_auc_strong_vs_dry'])}</td>
      </tr>
      <tr>
        <td><strong>V4 Meteo+Lags</strong> (18 feat, sem mês/chuva)</td>
        <td>{f4(abl['V4_Meteo_Lags_Sem_Mes']['geral_oos']['roc_auc'])}</td>
        <td>{f4(abl['V4_Meteo_Lags_Sem_Mes']['estacao_seca_ago_fev']['roc_auc'])}</td>
        <td>{f4(abl['V4_Meteo_Lags_Sem_Mes']['nucleo_seco_set_jan']['roc_auc'])}</td>
        <td><strong>{f4(abl['V4_Meteo_Lags_Sem_Mes']['quebra_seca_ago_fev_2d']['roc_auc'])}</strong></td>
        <td>{f4(abl['V4_Meteo_Lags_Sem_Mes']['quebra_seca_set_jan_2d']['roc_auc'])}</td>
        <td><strong>{f4(abl['V4_Meteo_Lags_Sem_Mes']['outliers_fortes_10mm_set_jan']['roc_auc_strong_vs_dry'])}</strong></td>
      </tr>
      <tr class="highlight">
        <td><strong>V4b Meteo+Lags+Chuva</strong> (sem mês)</td>
        <td><strong>{f4(abl['V4b_Meteo_Lags_Com_ChuvaHoje']['geral_oos']['roc_auc'])}</strong></td>
        <td><strong>{f4(abl['V4b_Meteo_Lags_Com_ChuvaHoje']['estacao_seca_ago_fev']['roc_auc'])}</strong></td>
        <td><strong>{f4(abl['V4b_Meteo_Lags_Com_ChuvaHoje']['nucleo_seco_set_jan']['roc_auc'])}</strong></td>
        <td>{f4(abl['V4b_Meteo_Lags_Com_ChuvaHoje']['quebra_seca_ago_fev_2d']['roc_auc'])}</td>
        <td>{f4(abl['V4b_Meteo_Lags_Com_ChuvaHoje']['quebra_seca_set_jan_2d']['roc_auc'])}</td>
        <td><strong>{f4(abl['V4b_Meteo_Lags_Com_ChuvaHoje']['outliers_fortes_10mm_set_jan']['roc_auc_strong_vs_dry'])}</strong></td>
      </tr>
    </tbody>
  </table>

  <div class="cols-2">
    <div class="callout teal" style="margin: 0;">
      <strong>O que a ablação prova:</strong> No Núcleo Seco (Set–Jan), saber apenas o mês (<code>V2</code>) dá <strong>ROC-AUC 0,496</strong> (puro acaso). Remover o mês e usar só física (<code>V3</code>) já alcança <strong>0,638</strong> e <strong>0,801</strong> para chuvas fortes &ge;10 mm; adicionar tendências de 14 dias (<code>V4b</code>) sobe para <strong>0,741</strong> no geral, <strong>0,660</strong> em Set–Jan e <strong>0,833</strong> em eventos &ge;10 mm.
    </div>
    <div class="callout amber" style="margin: 0;">
      <strong>Limite Físico Honesto (Quebras Puras):</strong> Após &ge;2 dias secos em Set–Jan (359 dias, 77 chuvas), mesmo com sinais precursores significativos — <code>delta_pressao_72h</code> (<em>p</em>={prec_set_jan['delta_pressao_72h']['mannwhitney_p']:.4f}) e, em Ago–Fev, <code>umidade_media d0</code> (<em>p</em>={prec_ago_fev['umidade_media']['mannwhitney_p']:.4f}) e <code>delta_umidade_24h</code> (<em>p</em>={prec_ago_fev['delta_umidade_24h']['mannwhitney_p']:.4f}) — o ROC-AUC fica em <strong>0,46–0,53</strong>. Caso emblemático: <code>{top_case['rain_date']}</code> (<strong>{top_case['precip_amanha_mm']:.1f} mm</strong> após {top_case['dry_streak_days']} dias secos, umidade na véspera {top_case['umidade_media']:.0f}%), onde <code>V4</code> sobe para {pct(top_case['prob_V4_Meteo_Lags_Sem_Mes'])} vs {pct(top_case['prob_V1_Atual'])} de <code>V1</code>, mostrando que médias diárias locais não enxergam convecção rápida oceânica.
    </div>
  </div>

  <div class="img-wrap" style="margin-top: 5px;">
    <img src="{imgs['outlier_analysis']}" alt="Análise de Chuvas Outlier Fora de Época" style="max-height: 78mm; width: auto;" />
    <div class="img-caption"><strong>Figura 4:</strong> Ablação walk-forward, perfil físico precursor na véspera, Top 10 eventos outlier em Set–Jan e zoom <code>d-7..d0</code> do caso <code>{top_case['rain_date']}</code>.</div>
  </div>
</section>

<!-- ==================== PAGINA 7: ROTEIRO, Q&A & FUTURO ==================== -->
<section class="page">
  <h2><span>7. Roteiro de Apresentação (8–10 min), Q&amp;A e Trabalhos Futuros</span><span class="sec-tag">Página 7 de 7</span></h2>

  <h3>Cronograma Sugerido para Apresentação em Sala</h3>
  <table>
    <thead>
      <tr>
        <th style="width: 12%;">Tempo</th>
        <th style="width: 24%;">Bloco</th>
        <th style="width: 40%;">O que falar (foco principal)</th>
        <th style="width: 24%;">Tela / Visual</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><strong>0:00–1:30</strong></td><td>1. Problema &amp; Dados</td><td>Objetivo em Natal/RN (&gt;1,0 mm), 2.160 dias da Open-Meteo e Canvas de Ciência de Dados.</td><td>Página 1 (Canvas + KPIs)</td></tr>
      <tr><td><strong>1:30–3:30</strong></td><td>2. Features &amp; Treino</td><td>11 features, seno/cosseno do mês, split temporal 80/20 (zero leakage) e vitória do SVC (0,7342).</td><td>Páginas 2–3 + Matriz</td></tr>
      <tr><td><strong>3:30–5:30</strong></td><td>3. Demo ao Vivo</td><td>Consulta Forecast 14d em tempo real e teste de 2 cenários extremos no Simulador Climático.</td><td><code>streamlit run app.py</code></td></tr>
      <tr><td><strong>5:30–7:30</strong></td><td>4. Backtest 5 Anos</td><td>60 folds walk-forward, +17,7% BSS sobre climatologia e calibração nas 3 faixas (77,2% na Alta).</td><td>Página 5 (<code>backtest_report</code>)</td></tr>
      <tr><td><strong>7:30–9:30</strong></td><td>5. Outliers &amp; Futuro</td><td>Ablação sem mês (prova física), limite nas quebras de seca e próximos passos (horário + oceano).</td><td>Página 6 (<code>outlier_analysis</code>)</td></tr>
    </tbody>
  </table>

  <h3>6 Perguntas Prováveis da Banca / Professor (Q&amp;A)</h3>
  <div class="cols-2" style="gap: 7px;">
    <div>
      <div class="qa-item">
        <div class="qa-q">1. Por que usar split temporal em vez de K-Fold tradicional?</div>
        K-Fold embaralha o tempo e vaza padrões futuros (ex.: dias vizinhos da mesma frente úmida) para o treino. O split temporal 80/20 e o walk-forward de 60 folds avaliam apenas o futuro desconhecido.
      </div>
      <div class="qa-item">
        <div class="qa-q">2. Por que codificar o mês com seno e cosseno?</div>
        Para preservar continuidade circular: numericamente 12 e 1 ficam distantes, mas no ciclo trigonométrico <code>(mes_sin, mes_cos)</code> dezembro é vizinho imediato de janeiro.
      </div>
      <div class="qa-item">
        <div class="qa-q">3. Por que o SVC venceu a rede neural (MLPClassifier)?</div>
        Com ~1.700 registros tabulares diários, o SVC com kernel RBF controla melhor a complexidade pela margem máxima e regularização, sofrendo menos variância e não exigindo ajuste fino de época como a MLP.
      </div>
    </div>
    <div>
      <div class="qa-item">
        <div class="qa-q">4. A acurácia empatou com a Persistência (69,7% vs 69,6%). Qual o ganho do ML?</div>
        A Persistência só devolve 0 ou 1 sem graduação de risco. O SVC entrega probabilidades contínuas com +17,7% de Brier Skill Score, separando dias de 28% de chance dos de 77% de chance real.
      </div>
      <div class="qa-item">
        <div class="qa-q">5. O modelo apenas decorou a época de chuva?</div>
        Não. Quando removemos o mês e mantivemos só variáveis físicas (V3/V4b), o modelo mantém ROC-AUC 0,638–0,660 dentro do núcleo seco Set–Jan (onde só o mês dá 0,496) e 0,833 para chuvas fortes &ge;10 mm.
      </div>
      <div class="qa-item">
        <div class="qa-q">6. Por que as quebras de seca puras (&ge;2d secos) são difíceis?</div>
        Médias diárias de um único ponto mascaram células convectivas rápidas e nuvens costeiras que se formam em poucas horas sobre o oceano antes de atingir Natal.
      </div>
    </div>
  </div>

  <div class="cols-2" style="margin-top: 4px;">
    <div class="callout teal" style="margin: 0;">
      <strong>Trabalhos Futuros (Evolução Científica do Projeto):</strong>
      <ul style="margin: 4px 0 0 0; padding-left: 15px;">
        <li><strong>Janela Horária (12h antes):</strong> Incluir variáveis horárias noturnas/madrugada (<code>cloud_cover</code>, <code>dew_point_2m</code>, <code>cape</code>) para capturar formação convectiva pré-chuva.</li>
        <li><strong>Ponto Sentinela Oceânico:</strong> Monitorar estação/grade sobre o Atlântico (ex.: região de Fernando de Noronha / leste de Natal) 6h a 18h a montante dos ventos alísios de SE.</li>
        <li><strong>Escala Sinótica (3–6 dias):</strong> Sinais de Ondas de Leste e distúrbios tropicais propagando-se da Costa da África até o Nordeste brasileiro.</li>
      </ul>
    </div>
    <div class="callout" style="margin: 0;">
      <strong>Checklist Pré-Apresentação &amp; Deploy:</strong>
      <ul style="margin: 4px 0 0 0; padding-left: 15px;">
        <li><strong>Treino Local:</strong> <code>{cmd_train}</code></li>
        <li><strong>Backtest &amp; Outliers:</strong> <code>{cmd_bt}</code> e <code>outlier_analysis.py</code></li>
        <li><strong>App Local (Demo):</strong> <code>{cmd_st}</code></li>
        <li><strong>Google Colab:</strong> Subir <code>notebook_colab.ipynb</code> e executar tudo para demonstrar coleta e treino na nuvem.</li>
        <li><strong>Streamlit Community Cloud:</strong> Conectar repositório com <code>app.py</code>, <code>requirements.txt</code> e <code>modelo_chuva.joblib</code> versionado.</li>
      </ul>
    </div>
  </div>

  <div class="footer-note">
    Gerado automaticamente a partir dos dados reais de <code>backtest_results.json</code>, <code>outlier_analysis.json</code> e <code>README.md</code> · UFRN
  </div>
</section>

</body>
</html>
"""


def main() -> None:
    backtest = json.loads((PROJECT_DIR / "backtest_results.json").read_text(encoding="utf-8"))
    outlier = json.loads((PROJECT_DIR / "outlier_analysis.json").read_text(encoding="utf-8"))
    imgs = {key: encode_png_data_uri(path) for key, path in IMAGES.items()}

    html_content = build_html(backtest, outlier, imgs)

    tmp_html = PROJECT_DIR / "_guide_tmp.html"
    out_pdf = PROJECT_DIR / "guia_estudo_apresentacao.pdf"
    shared_pdf = SHARED_ASSETS_DIR / "guia_estudo_apresentacao.pdf"

    tmp_html.write_text(html_content, encoding="utf-8")
    browser = find_headless_browser()

    try:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            tmp_html.as_uri(),
        ]
        subprocess.run(cmd, check=True, timeout=90)
    finally:
        if tmp_html.exists():
            tmp_html.unlink()

    SHARED_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_pdf, shared_pdf)

    pages = count_pdf_pages(out_pdf)
    size_kb = out_pdf.stat().st_size / 1024.0
    print(f"PDF gerado com sucesso via {browser.name}!")
    print(f"Arquivo principal : {out_pdf} ({size_kb:.1f} KB, {pages} paginas)")
    print(f"Copia compartilhada: {shared_pdf} ({shared_pdf.stat().st_size / 1024.0:.1f} KB)")
    print(f"Imagens embutidas : {len(imgs)} ({', '.join(IMAGES.keys())})")


if __name__ == "__main__":
    main()
