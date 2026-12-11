from __future__ import annotations

import html
import streamlit as st


def inject_keynote_theme() -> None:
    """Injeta o sistema visual dark keynote (Inter, fundo multi-camada, grão e chrome)."""
    st.markdown(
        """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,300..800&display=swap" rel="stylesheet">

<style>
  :root {
    --bg-base: #050609;
    --text-title: #F7F9FC;
    --text-body: #98A2B3;
    --text-muted: #7B8698;
    --text-strong: #E7ECF3;
    --accent-blue: #0031FF;
    --accent-mid: #4C9AFF;
    --accent-cyan: #7DD3FC;
    --accent-ice: #9BE0FF;
    --accent-mint: #5FE3B4;
    --accent-amber: #FFB45E;
    --surface-border: rgba(255, 255, 255, 0.09);
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  html, body {
    background-color: #000000;
    color: var(--text-title);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    font-feature-settings: 'ss03' on, 'cv01' on, 'cv03' on, 'cv04' on, 'cv05' on, 'cv06' on, 'cv11' on;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
  }

  /* Multi-layer radial + linear gradient background */
  .stApp,
  [data-testid="stAppViewContainer"] {
    background:
      radial-gradient(1000px 700px at 78% 8%, rgba(6, 105, 222, 0.24), transparent 62%),
      radial-gradient(760px 540px at 96% 92%, rgba(0, 49, 255, 0.18), transparent 66%),
      radial-gradient(640px 440px at 0% 100%, rgba(95, 227, 180, 0.055), transparent 70%),
      linear-gradient(158deg, #0A0C12 0%, #08090D 54%, #050609 100%) !important;
    background-attachment: fixed !important;
    color: var(--text-title);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  }

  /* Subtle 4% SVG turbulence grain overlay */
  .deck-grain {
    position: fixed;
    inset: 0;
    pointer-events: none;
    opacity: 0.04;
    mix-blend-mode: overlay;
    z-index: 9999;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='.6'/%3E%3C/svg%3E");
  }

  /* Hide default Streamlit chrome */
  #MainMenu,
  footer,
  [data-testid="stDecoration"],
  [data-testid="stToolbar"],
  [data-testid="stHeader"] {
    display: none !important;
  }

  [data-testid="stMainBlockContainer"],
  .block-container {
    max-width: 1280px !important;
    padding: 1.75rem 2.25rem 3.25rem !important;
  }

  /* Entry animation */
  @keyframes partIn {
    from {
      opacity: 0;
      transform: translateY(10px);
      filter: blur(2.5px);
    }
    to {
      opacity: 1;
      transform: none;
      filter: blur(0);
    }
  }

  .rv {
    animation: partIn 0.7s cubic-bezier(0.2, 0.7, 0.2, 1) var(--d, 0s) both;
  }

  @media (prefers-reduced-motion: reduce) {
    .rv {
      animation: none !important;
    }
  }

  /* Global deck header */
  .deck-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: 18px;
    margin-bottom: 24px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
  }

  .deck-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
  }

  .deck-orb {
    width: 20px;
    height: 20px;
    flex: none;
    border-radius: 50%;
    background: radial-gradient(circle at 31% 26%, #FFFFFF 0%, #C7EEFF 16%, #5EA5FF 42%, #0669DE 66%, #002ADD 100%);
    box-shadow: 0 0 18px rgba(6, 105, 222, 0.65), 0 0 46px rgba(0, 49, 255, 0.35);
  }

  .deck-brand-name {
    font-size: 15px;
    font-weight: 600;
    letter-spacing: -0.012em;
    color: #F2F5F9;
    white-space: nowrap;
  }

  .deck-brand-sep {
    width: 1px;
    height: 13px;
    background: rgba(255, 255, 255, 0.16);
    flex: none;
  }

  .deck-brand-sub {
    font-size: 13px;
    font-weight: 450;
    color: #8B94A4;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .deck-top-right {
    display: flex;
    align-items: center;
    gap: 14px;
    flex: none;
  }

  .deck-status {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 11px;
    border-radius: 999px;
    background: rgba(95, 227, 180, 0.07);
    border: 1px solid rgba(95, 227, 180, 0.20);
    font-family: var(--mono);
    font-size: 9.5px;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #8CEFCB;
  }

  .deck-status i {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #5FE3B4;
    box-shadow: 0 0 10px rgba(95, 227, 180, 0.9);
  }

  .deck-section-tag {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #7B8698;
  }

  /* Hero title block */
  .deck-eyebrow {
    display: flex;
    align-items: center;
    gap: 9px;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #7B8698;
    margin-bottom: 10px;
  }

  .deck-eyebrow b {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #0031FF;
    box-shadow: 0 0 12px rgba(0, 49, 255, 0.9);
    display: inline-block;
  }

  .deck-h1 {
    font-size: clamp(2rem, 3.3vw, 2.85rem);
    line-height: 1.04;
    font-weight: 650;
    letter-spacing: -0.04em;
    color: #F7F9FC;
    margin: 0 0 10px 0;
  }

  .grad {
    background: linear-gradient(97deg, #9BE0FF 0%, #5A9BFF 38%, #0669DE 92%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
  }

  .deck-lede {
    font-size: 15px;
    line-height: 1.58;
    color: #98A2B3;
    max-width: 760px;
    margin: 0 0 22px 0;
  }

  .deck-lede strong {
    color: #E7ECF3;
    font-weight: 550;
  }

  /* Tabs styling */
  .stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 5px;
    margin-bottom: 20px;
  }

  .stTabs [data-baseweb="tab"] {
    height: 40px;
    padding: 0 18px;
    border-radius: 9px;
    background: transparent;
    color: #8B94A4;
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: -0.01em;
    border: 1px solid transparent;
    transition: all 0.2s ease;
  }

  .stTabs [data-baseweb="tab"]:hover {
    color: #E7ECF3;
    background: rgba(255, 255, 255, 0.04);
  }

  .stTabs [aria-selected="true"] {
    background: linear-gradient(180deg, rgba(76, 154, 255, 0.16), rgba(0, 49, 255, 0.10)) !important;
    border: 1px solid rgba(76, 154, 255, 0.34) !important;
    color: #F7F9FC !important;
    box-shadow: 0 8px 24px -12px rgba(6, 105, 222, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.12);
  }

  .stTabs [data-baseweb="tab-highlight"],
  .stTabs [data-baseweb="tab-border"] {
    display: none !important;
  }

  /* Glass surface containers (st.container(border=True)) */
  [data-testid="stVerticalBlockBorderWrapper"] {
    position: relative;
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.048), rgba(255, 255, 255, 0.016)) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 16px !important;
    padding: 18px 20px !important;
    box-shadow: 0 24px 50px -36px rgba(0, 0, 0, 0.9), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    overflow: hidden;
  }

  [data-testid="stVerticalBlockBorderWrapper"]::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    top: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(76, 154, 255, 0.55), transparent);
    pointer-events: none;
  }

  /* Card header inside containers */
  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
  }

  .card-head .deck-eyebrow {
    margin-bottom: 0;
  }

  .card-tag {
    font-family: var(--mono);
    font-size: 9px;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #6F7B8D;
  }

  /* Verdict Hero */
  .verdict-hero {
    position: relative;
    padding: 24px 26px 22px;
    border-radius: 18px;
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.055), rgba(255, 255, 255, 0.018));
    border: 1px solid rgba(255, 255, 255, 0.10);
    box-shadow: 0 30px 70px -38px rgba(0, 0, 0, 0.95), inset 0 1px 0 rgba(255, 255, 255, 0.07);
    overflow: hidden;
    margin: 14px 0 18px;
  }

  .verdict-hero::before {
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    background: radial-gradient(520px 240px at 14% 0%, rgba(76, 154, 255, 0.12), transparent 65%);
  }

  .verdict-hero::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    top: 0;
    height: 2px;
    background: linear-gradient(90deg, #0031FF, #4C9AFF, #7DD3FC);
  }

  .verdict-hero.is-low::after {
    background: linear-gradient(90deg, #4C9AFF, #5FE3B4);
  }

  .verdict-hero.is-mod::after {
    background: linear-gradient(90deg, #4C9AFF, #FFB45E);
  }

  .verdict-top {
    position: relative;
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }

  .verdict-prob {
    font-family: var(--mono);
    font-size: clamp(2.6rem, 4.5vw, 3.6rem);
    font-weight: 650;
    letter-spacing: -0.05em;
    line-height: 0.96;
    color: #EAF4FF;
    margin-top: 6px;
  }

  .verdict-hero.is-low .verdict-prob {
    color: #5FE3B4;
    text-shadow: 0 0 36px rgba(95, 227, 180, 0.22);
  }

  .verdict-hero.is-mod .verdict-prob {
    color: #FFB45E;
    text-shadow: 0 0 36px rgba(255, 180, 94, 0.22);
  }

  .verdict-hero.is-high .verdict-prob {
    color: #7DD3FC;
    text-shadow: 0 0 36px rgba(76, 154, 255, 0.30);
  }

  .verdict-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    letter-spacing: -0.01em;
    white-space: nowrap;
  }

  .verdict-badge.is-low {
    color: #8CEFCB;
    background: rgba(95, 227, 180, 0.10);
    border: 1px solid rgba(95, 227, 180, 0.28);
  }

  .verdict-badge.is-mod {
    color: #FFD09B;
    background: rgba(255, 180, 94, 0.10);
    border: 1px solid rgba(255, 180, 94, 0.28);
  }

  .verdict-badge.is-high {
    color: #BFE9FF;
    background: rgba(76, 154, 255, 0.14);
    border: 1px solid rgba(125, 211, 252, 0.34);
  }

  .verdict-bar-wrap {
    position: relative;
    margin-top: 18px;
  }

  .verdict-track {
    position: relative;
    height: 10px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.065);
    overflow: hidden;
  }

  .verdict-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #0031FF, #4C9AFF, #7DD3FC);
    box-shadow: 0 0 18px rgba(76, 154, 255, 0.45);
    transition: width 0.35s cubic-bezier(0.2, 0.7, 0.2, 1);
  }

  .verdict-hero.is-low .verdict-fill {
    background: linear-gradient(90deg, #0669DE, #7DD3FC, #5FE3B4);
    box-shadow: 0 0 18px rgba(95, 227, 180, 0.35);
  }

  .verdict-hero.is-mod .verdict-fill {
    background: linear-gradient(90deg, #4C9AFF, #FFB45E);
    box-shadow: 0 0 18px rgba(255, 180, 94, 0.35);
  }

  .verdict-scale {
    display: flex;
    justify-content: space-between;
    margin-top: 7px;
    font-family: var(--mono);
    font-size: 9px;
    letter-spacing: 0.08em;
    color: #5F6C80;
  }

  .verdict-foot {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    margin-top: 16px;
    padding-top: 14px;
    border-top: 1px solid rgba(255, 255, 255, 0.06);
  }

  .verdict-sub {
    font-size: 13px;
    color: #98A2B3;
  }

  .verdict-sub strong {
    color: #E7ECF3;
    font-weight: 550;
  }

  .verdict-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }

  .v-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(255, 255, 255, 0.08);
    font-family: var(--mono);
    font-size: 10.5px;
    color: #B9C4D6;
  }

  .v-chip span {
    color: #6F7C8E;
    text-transform: uppercase;
    font-size: 9px;
    letter-spacing: 0.08em;
  }

  /* KPI Grid */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin: 14px 0 18px;
  }

  .kpi-card {
    position: relative;
    padding: 16px 18px 14px;
    border-radius: 14px;
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.045), rgba(255, 255, 255, 0.015));
    border: 1px solid rgba(255, 255, 255, 0.085);
    box-shadow: 0 20px 44px -34px rgba(0, 0, 0, 0.9), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    overflow: hidden;
  }

  .kpi-card::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    top: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(76, 154, 255, 0.5), transparent);
  }

  .kpi-card.mint::after {
    background: linear-gradient(90deg, transparent, rgba(95, 227, 180, 0.55), transparent);
  }

  .kpi-card.cyan::after {
    background: linear-gradient(90deg, transparent, rgba(125, 211, 252, 0.55), transparent);
  }

  .kpi-card.amber::after {
    background: linear-gradient(90deg, transparent, rgba(255, 180, 94, 0.55), transparent);
  }

  .kpi-label {
    font-family: var(--mono);
    font-size: 9.5px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7B8698;
    margin-bottom: 8px;
  }

  .kpi-val {
    font-family: var(--mono);
    font-size: 24px;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: #EAF4FF;
    line-height: 1.1;
  }

  .kpi-card.mint .kpi-val { color: #5FE3B4; }
  .kpi-card.cyan .kpi-val { color: #7DD3FC; }
  .kpi-card.amber .kpi-val { color: #FFD09B; }

  .kpi-sub {
    margin-top: 7px;
    font-size: 12px;
    color: #8B96A7;
  }

  /* Empty state */
  .empty-card {
    padding: 28px 24px;
    border-radius: 16px;
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.035), rgba(255, 255, 255, 0.012));
    border: 1px dashed rgba(125, 211, 252, 0.25);
    text-align: center;
    margin: 16px 0;
  }

  .empty-card h3 {
    font-size: 16px;
    font-weight: 600;
    color: #E7ECF3;
    margin: 0 0 6px 0;
  }

  .empty-card p {
    font-size: 13px;
    color: #8B96A7;
    margin: 0;
  }

  /* Streamlit widgets dark refinement */
  .stSelectbox label,
  .stNumberInput label,
  .stSlider label,
  .stRadio label,
  .stCheckbox label {
    color: #C9D6E7 !important;
    font-size: 13px !important;
    font-weight: 500 !important;
  }

  div[data-baseweb="select"] > div,
  div[data-baseweb="input"] > div {
    background-color: rgba(255, 255, 255, 0.035) !important;
    border-color: rgba(255, 255, 255, 0.11) !important;
    border-radius: 10px !important;
    color: #F7F9FC !important;
  }

  div[data-baseweb="select"] > div:focus-within,
  div[data-baseweb="input"] > div:focus-within {
    border-color: #4C9AFF !important;
    box-shadow: 0 0 0 1px rgba(76, 154, 255, 0.35) !important;
  }

  button[kind="primary"],
  .stButton > button[kind="primary"] {
    background: linear-gradient(95deg, #0031FF 0%, #0669DE 58%, #4C9AFF 100%) !important;
    border: 1px solid rgba(125, 211, 252, 0.35) !important;
    border-radius: 10px !important;
    color: #F7F9FC !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    min-height: 42px !important;
    box-shadow: 0 10px 28px -10px rgba(6, 105, 222, 0.8) !important;
    transition: transform 0.15s ease, box-shadow 0.2s ease !important;
  }

  button[kind="primary"]:hover,
  .stButton > button[kind="primary"]:hover {
    box-shadow: 0 14px 34px -8px rgba(76, 154, 255, 0.9) !important;
    transform: translateY(-1px);
  }

  /* Sliders */
  [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background-color: #7DD3FC !important;
    border: 2px solid #050609 !important;
    box-shadow: 0 0 12px rgba(76, 154, 255, 0.85) !important;
  }

  /* Deck Footer */
  .deck-footer {
    margin-top: 28px;
    padding-top: 16px;
    border-top: 1px solid rgba(255, 255, 255, 0.07);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
  }

  .deck-footer-note {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 10.5px;
    letter-spacing: 0.05em;
    color: #6C7686;
  }

  .deck-footer-note i {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: #4C9AFF;
    box-shadow: 0 0 8px rgba(76, 154, 255, 0.8);
    display: inline-block;
  }

  .deck-footer-tag {
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #6C7686;
  }

  .deck-footer-tag b {
    color: #9BD7FF;
    font-weight: 500;
  }

  .deck-accent-bar {
    height: 2px;
    width: 100%;
    margin-top: 14px;
    border-radius: 2px;
    background: linear-gradient(90deg, #0031FF, #4C9AFF, #7DD3FC);
    box-shadow: 0 0 14px rgba(76, 154, 255, 0.65);
  }

  /* Responsive */
  @media (max-width: 960px) {
    [data-testid="stMainBlockContainer"],
    .block-container {
      padding: 1.25rem 1.25rem 2.5rem !important;
    }
    .kpi-grid {
      grid-template-columns: repeat(2, 1fr);
    }
    .deck-brand-sub,
    .deck-brand-sep {
      display: none;
    }
  }

  @media (max-width: 600px) {
    .kpi-grid {
      grid-template-columns: 1fr;
    }
    .deck-status {
      display: none;
    }
  }
</style>
<div class="deck-grain" aria-hidden="true"></div>
        """,
        unsafe_allow_html=True,
    )


def render_deck_header() -> None:
    """Renderiza o cabeçalho global estilo keynote e o bloco de título principal."""
    st.markdown(
        """
<header class="deck-top rv" style="--d:0s">
  <div class="deck-brand">
    <span class="deck-orb" aria-hidden="true"></span>
    <span class="deck-brand-name">Previsão de Chuva</span>
    <span class="deck-brand-sep" aria-hidden="true"></span>
    <span class="deck-brand-sub">Dia Seguinte · Open-Meteo &amp; SVC Calibrado</span>
  </div>
  <div class="deck-top-right">
    <span class="deck-status"><i></i>MODELO ATIVO</span>
    <span class="deck-section-tag">UFRN · ML</span>
  </div>
</header>

<section class="rv" style="--d:0.06s">
  <div class="deck-eyebrow"><b></b>SISTEMA PREDITIVO METEOROLÓGICO · D+1</div>
  <h1 class="deck-h1">Probabilidade de chuva para <span class="grad">amanhã</span>.</h1>
  <p class="deck-lede">
    Estime o risco de precipitação usando <strong>11 variáveis atmosféricas e sazonais</strong> com dados reais da
    <strong>Open-Meteo</strong> ou simule cenários climáticos em tempo real.
  </p>
</section>
        """,
        unsafe_allow_html=True,
    )


def render_card_header(eyebrow: str, tag: str = "") -> None:
    """Renderiza o cabeçalho interno de um painel/card com eyebrow luminoso."""
    tag_html = f'<span class="card-tag">{html.escape(tag)}</span>' if tag else ""
    st.markdown(
        f"""
<div class="card-head">
  <div class="deck-eyebrow"><b></b>{html.escape(eyebrow)}</div>
  {tag_html}
</div>
        """,
        unsafe_allow_html=True,
    )


def render_verdict_hero(
    prob: float,
    label: str,
    level: str,
    subtitle_html: str,
    chips: list[tuple[str, str]] | None = None,
) -> None:
    """Renderiza o Hero de Veredito com probabilidade monoespaçada, badge e barra gradiente."""
    pct = max(0.0, min(100.0, prob * 100.0))
    tone_cls = {"success": "is-low", "warning": "is-mod", "info": "is-high"}.get(level, "is-high")

    chips_html = ""
    if chips:
        items = "".join(
            f'<span class="v-chip"><span>{html.escape(k)}</span>{html.escape(v)}</span>'
            for k, v in chips
        )
        chips_html = f'<div class="verdict-chips">{items}</div>'

    st.markdown(
        f"""
<div class="verdict-hero {tone_cls} rv" style="--d:0.08s">
  <div class="verdict-top">
    <div>
      <div class="deck-eyebrow"><b></b>VEREDITO DO MODELO · PROBABILIDADE CALIBRADA</div>
      <div class="verdict-prob">{pct:.1f}%</div>
    </div>
    <span class="verdict-badge {tone_cls}">{html.escape(label)}</span>
  </div>
  <div class="verdict-bar-wrap">
    <div class="verdict-track">
      <div class="verdict-fill" style="width:{pct:.1f}%"></div>
    </div>
    <div class="verdict-scale">
      <span>0%</span>
      <span>35% · BAIXA / MODERADA</span>
      <span>65% · ALTA</span>
      <span>100%</span>
    </div>
  </div>
  <div class="verdict-foot">
    <div class="verdict-sub">{subtitle_html}</div>
    {chips_html}
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_grid(items: list[dict[str, str]]) -> None:
    """Renderiza o grid de 4 cards com variáveis atmosféricas."""
    cards_html = []
    for item in items:
        accent = item.get("accent", "")
        cards_html.append(
            f"""
<div class="kpi-card {html.escape(accent)}">
  <div class="kpi-label">{html.escape(item["label"])}</div>
  <div class="kpi-val">{html.escape(item["value"])}</div>
  <div class="kpi-sub">{html.escape(item["sub"])}</div>
</div>
            """
        )
    st.markdown(f'<div class="kpi-grid rv" style="--d:0.12s">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_empty_state(title: str, body: str) -> None:
    """Renderiza estado inicial elegante antes da primeira consulta ao vivo."""
    st.markdown(
        f"""
<div class="empty-card rv" style="--d:0.1s">
  <h3>{html.escape(title)}</h3>
  <p>{html.escape(body)}</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_deck_footer() -> None:
    """Renderiza o rodapé estilo keynote com barra de acento azul."""
    st.markdown(
        """
<footer class="deck-footer">
  <div class="deck-footer-note">
    <i></i>
    <span>Previsão de Chuva · UFRN · Pipeline SVC Calibrado · Dados Open-Meteo</span>
  </div>
  <div class="deck-footer-tag"><b>11 FEATURES</b> · LIMIARES 35% / 65%</div>
</footer>
<div class="deck-accent-bar" aria-hidden="true"></div>
        """,
        unsafe_allow_html=True,
    )