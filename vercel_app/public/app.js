(() => {
  "use strict";

  const CITIES = {
    "Natal/RN": [-5.7945, -35.2110],
    "Parnamirim/RN": [-5.9157, -35.2629],
    "Recife/PE": [-8.0476, -34.8770],
    "São Paulo/SP": [-23.5505, -46.6333],
    "Rio de Janeiro/RJ": [-22.9068, -43.1729],
  };

  const MONTHS = {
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
  };

  const SVG_NS = "http://www.w3.org/2000/svg";

  // Tabs
  const tabButtons = document.querySelectorAll(".deck-tab");
  const panelLive = document.getElementById("panel-live");
  const panelSim = document.getElementById("panel-sim");

  // Live elements
  const liveCitySelect = document.getElementById("live-city");
  const liveCustomCoords = document.getElementById("live-custom-coords");
  const liveLatInput = document.getElementById("live-lat");
  const liveLonInput = document.getElementById("live-lon");
  const liveFetchBtn = document.getElementById("live-fetch-btn");
  const liveFetchLabel = document.getElementById("live-fetch-label");
  const liveLoading = document.getElementById("live-loading");
  const liveError = document.getElementById("live-error");
  const liveErrorMsg = document.getElementById("live-error-msg");
  const liveResult = document.getElementById("live-result");

  const liveVerdict = document.getElementById("live-verdict");
  const liveProb = document.getElementById("live-prob");
  const liveBadge = document.getElementById("live-badge");
  const liveBarFill = document.getElementById("live-bar-fill");
  const liveMetaLocal = document.getElementById("live-meta-local");
  const liveMetaDate = document.getElementById("live-meta-date");
  const liveChipAmp = document.getElementById("live-chip-amp");
  const liveChipHum3d = document.getElementById("live-chip-hum3d");
  const liveChipRain = document.getElementById("live-chip-rain");

  const kpiTempVal = document.getElementById("kpi-temp-val");
  const kpiTempSub = document.getElementById("kpi-temp-sub");
  const kpiHumVal = document.getElementById("kpi-hum-val");
  const kpiHumSub = document.getElementById("kpi-hum-sub");
  const kpiPressCard = document.getElementById("kpi-press-card");
  const kpiPressVal = document.getElementById("kpi-press-val");
  const kpiPressSub = document.getElementById("kpi-press-sub");
  const kpiWindCard = document.getElementById("kpi-wind-card");
  const kpiWindVal = document.getElementById("kpi-wind-val");
  const kpiWindSub = document.getElementById("kpi-wind-sub");

  const historySvg = document.getElementById("history-svg");
  const chartTooltip = document.getElementById("chart-tooltip");
  const ttDate = document.getElementById("tt-date");
  const ttHum = document.getElementById("tt-hum");
  const ttRain = document.getElementById("tt-rain");

  // Simulator elements
  const simTmax = document.getElementById("sim-tmax");
  const simTmin = document.getElementById("sim-tmin");
  const simHum = document.getElementById("sim-hum");
  const simHum3dToggle = document.getElementById("sim-hum3d-toggle");
  const simHum3dWrap = document.getElementById("sim-hum3d-wrap");
  const simHum3d = document.getElementById("sim-hum3d");
  const simPress = document.getElementById("sim-press");
  const simDpress = document.getElementById("sim-dpress");
  const simWind = document.getElementById("sim-wind");
  const simMonth = document.getElementById("sim-month");
  const simRainRadios = document.querySelectorAll('input[name="sim-rain"]');

  const valTmax = document.getElementById("val-tmax");
  const valTmin = document.getElementById("val-tmin");
  const valHum = document.getElementById("val-hum");
  const valHum3d = document.getElementById("val-hum3d");
  const valPress = document.getElementById("val-press");
  const valDpress = document.getElementById("val-dpress");
  const valWind = document.getElementById("val-wind");

  const simWarning = document.getElementById("sim-warning");
  const simWarningMsg = document.getElementById("sim-warning-msg");
  const simError = document.getElementById("sim-error");
  const simErrorMsg = document.getElementById("sim-error-msg");

  const simVerdict = document.getElementById("sim-verdict");
  const simProb = document.getElementById("sim-prob");
  const simBadge = document.getElementById("sim-badge");
  const simBarFill = document.getElementById("sim-bar-fill");
  const simMetaMonth = document.getElementById("sim-meta-month");
  const simChipAmp = document.getElementById("sim-chip-amp");
  const simChipHum3d = document.getElementById("sim-chip-hum3d");
  const simChipDpress = document.getElementById("sim-chip-dpress");

  let simInitialized = false;
  let simDebounceTimer = null;
  let simAbortController = null;

  function clamp(val, min, max) {
    return Math.min(max, Math.max(min, val));
  }

  function formatDateBR(isoDate) {
    if (!isoDate || typeof isoDate !== "string") return "—";
    const parts = isoDate.slice(0, 10).split("-");
    if (parts.length !== 3) return isoDate;
    return `${parts[2]}/${parts[1]}/${parts[0]}`;
  }

  function formatShortDateBR(isoDate) {
    if (!isoDate || typeof isoDate !== "string") return "—";
    const parts = isoDate.slice(0, 10).split("-");
    if (parts.length !== 3) return isoDate;
    return `${parts[2]}/${parts[1]}`;
  }

  function applyLevelClass(el, level) {
    el.classList.remove("is-low", "is-moderate", "is-high");
    if (level === "low") {
      el.classList.add("is-low");
    } else if (level === "moderate") {
      el.classList.add("is-moderate");
    } else {
      el.classList.add("is-high");
    }
  }

  function createSvgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  function switchTab(target) {
    tabButtons.forEach((btn) => {
      const active = btn.dataset.tab === target;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    const isLive = target === "live";
    panelLive.hidden = !isLive;
    panelLive.classList.toggle("is-active", isLive);
    panelSim.hidden = isLive;
    panelSim.classList.toggle("is-active", !isLive);

    if (!isLive && !simInitialized) {
      simInitialized = true;
      runSimulation();
    }
  }

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // --- LIVE PREDICTION ---
  function getSelectedLocation() {
    const selected = liveCitySelect.value;
    if (selected === "__custom__") {
      const lat = Number.parseFloat(liveLatInput.value);
      const lon = Number.parseFloat(liveLonInput.value);
      if (Number.isNaN(lat) || lat < -90 || lat > 90) {
        throw new Error("Informe uma latitude válida entre -90 e 90.");
      }
      if (Number.isNaN(lon) || lon < -180 || lon > 180) {
        throw new Error("Informe uma longitude válida entre -180 e 180.");
      }
      return {
        latitude: lat,
        longitude: lon,
        city_name: `Coordenadas (${lat.toFixed(4)}, ${lon.toFixed(4)})`,
      };
    }
    const [lat, lon] = CITIES[selected] || CITIES["Natal/RN"];
    return {
      latitude: lat,
      longitude: lon,
      city_name: selected,
    };
  }

  function setLiveLoading(isLoading) {
    liveFetchBtn.disabled = isLoading;
    liveFetchBtn.classList.toggle("is-loading", isLoading);
    liveFetchLabel.textContent = isLoading ? "Consultando API..." : "Buscar dados e prever chuva";
    liveLoading.hidden = !isLoading;
  }

  function renderHistoryChart(series) {
    while (historySvg.firstChild) {
      historySvg.removeChild(historySvg.firstChild);
    }
    chartTooltip.hidden = true;

    const validSeries = Array.isArray(series)
      ? series.filter((d) => d && d.date != null)
      : [];

    if (validSeries.length === 0) {
      const emptyTxt = createSvgEl("text", {
        x: 460,
        y: 150,
        "text-anchor": "middle",
        fill: "#7B8698",
        "font-size": 13,
      });
      emptyTxt.textContent = "Sem dados históricos disponíveis para exibição.";
      historySvg.appendChild(emptyTxt);
      return;
    }

    const W = 920;
    const H = 300;
    const pad = { top: 20, right: 54, bottom: 38, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxRainRaw = Math.max(
      1,
      ...validSeries.map((d) => (Number.isFinite(Number(d.precipitacao)) ? Number(d.precipitacao) : 0))
    );
    const maxRain = Math.ceil(maxRainRaw * 1.15 * 10) / 10;

    // Defs (gradient for humidity area)
    const defs = createSvgEl("defs");
    const grad = createSvgEl("linearGradient", {
      id: "humAreaGrad",
      x1: "0",
      y1: "0",
      x2: "0",
      y2: "1",
    });
    grad.appendChild(createSvgEl("stop", { offset: "0%", "stop-color": "#4C9AFF", "stop-opacity": "0.30" }));
    grad.appendChild(createSvgEl("stop", { offset: "100%", "stop-color": "#4C9AFF", "stop-opacity": "0.02" }));
    defs.appendChild(grad);
    historySvg.appendChild(defs);

    // Horizontal gridlines & Left Y-Axis (Humidity 0..100%)
    const yTicks = [0, 25, 50, 75, 100];
    yTicks.forEach((t) => {
      const y = pad.top + plotH - (t / 100) * plotH;
      historySvg.appendChild(
        createSvgEl("line", {
          x1: pad.left,
          y1: y,
          x2: W - pad.right,
          y2: y,
          stroke: t === 0 ? "rgba(255,255,255,0.14)" : "rgba(255,255,255,0.06)",
          "stroke-width": 1,
        })
      );

      const lbl = createSvgEl("text", {
        x: pad.left - 10,
        y: y + 4,
        "text-anchor": "end",
        fill: "#8B96A7",
        "font-size": 10.5,
        "font-family": "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
      });
      lbl.textContent = `${t}%`;
      historySvg.appendChild(lbl);
    });

    // Right Y-Axis (Precipitation mm)
    const rainTicks = [0, 0.5, 1];
    rainTicks.forEach((ratio) => {
      const val = (maxRain * ratio).toFixed(1);
      const y = pad.top + plotH - ratio * plotH;
      const lbl = createSvgEl("text", {
        x: W - pad.right + 10,
        y: y + 4,
        "text-anchor": "start",
        fill: "#5FE3B4",
        "font-size": 10.5,
        "font-family": "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
      });
      lbl.textContent = `${val}mm`;
      historySvg.appendChild(lbl);
    });

    const n = validSeries.length;
    const stepX = n > 1 ? plotW / (n - 1) : plotW / 2;
    const barW = Math.min(20, Math.max(8, (plotW / Math.max(n, 1)) * 0.42));

    const points = validSeries.map((d, idx) => {
      const x = n > 1 ? pad.left + idx * stepX : pad.left + plotW / 2;
      const hum = Number.isFinite(Number(d.umidade_media)) ? clamp(Number(d.umidade_media), 0, 100) : null;
      const rain = Number.isFinite(Number(d.precipitacao)) ? Math.max(0, Number(d.precipitacao)) : 0;
      const yHum = hum === null ? null : pad.top + plotH - (hum / 100) * plotH;
      const rainH = (rain / maxRain) * plotH;
      const yRain = pad.top + plotH - rainH;
      return { x, yHum, hum, rain, rainH, yRain, date: d.date };
    });

    // Precipitation bars
    points.forEach((p) => {
      if (p.rainH > 0.5) {
        historySvg.appendChild(
          createSvgEl("rect", {
            x: p.x - barW / 2,
            y: p.yRain,
            width: barW,
            height: p.rainH,
            rx: 4,
            fill: "#5FE3B4",
            opacity: "0.34",
          })
        );
      }
    });

    // Humidity area & line
    const humPoints = points.filter((p) => p.yHum !== null);
    if (humPoints.length > 0) {
      const lineCmd = humPoints
        .map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(2)},${p.yHum.toFixed(2)}`)
        .join(" ");
      const baseLineY = (pad.top + plotH).toFixed(2);
      const areaCmd = `${lineCmd} L${humPoints[humPoints.length - 1].x.toFixed(2)},${baseLineY} L${humPoints[0].x.toFixed(2)},${baseLineY} Z`;

      historySvg.appendChild(createSvgEl("path", { d: areaCmd, fill: "url(#humAreaGrad)" }));
      historySvg.appendChild(
        createSvgEl("path", {
          d: lineCmd,
          fill: "none",
          stroke: "#4C9AFF",
          "stroke-width": 2.5,
          "stroke-linejoin": "round",
          "stroke-linecap": "round",
        })
      );
    }

    // Hover indicator line
    const hoverGuide = createSvgEl("line", {
      x1: 0,
      y1: pad.top,
      x2: 0,
      y2: pad.top + plotH,
      stroke: "rgba(155, 224, 255, 0.35)",
      "stroke-dasharray": "3 3",
      "stroke-width": 1,
      visibility: "hidden",
    });
    historySvg.appendChild(hoverGuide);

    // Points + X-axis labels + interactive hitboxes
    const labelEvery = n > 10 ? 2 : 1;
    points.forEach((p, idx) => {
      if (p.yHum !== null) {
        historySvg.appendChild(
          createSvgEl("circle", {
            cx: p.x,
            cy: p.yHum,
            r: 4,
            fill: "#9BE0FF",
            stroke: "#050609",
            "stroke-width": 1.5,
          })
        );
      }

      if (idx % labelEvery === 0 || idx === n - 1) {
        const xLbl = createSvgEl("text", {
          x: p.x,
          y: H - 12,
          "text-anchor": "middle",
          fill: "#7B8698",
          "font-size": 10.5,
          "font-family": "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
        });
        xLbl.textContent = formatShortDateBR(p.date);
        historySvg.appendChild(xLbl);
      }

      const hitW = n > 1 ? stepX : plotW;
      const hit = createSvgEl("rect", {
        x: p.x - hitW / 2,
        y: pad.top,
        width: hitW,
        height: plotH,
        fill: "transparent",
        style: "cursor: crosshair;",
      });

      const showTip = () => {
        hoverGuide.setAttribute("x1", String(p.x));
        hoverGuide.setAttribute("x2", String(p.x));
        hoverGuide.setAttribute("visibility", "visible");

        ttDate.textContent = formatDateBR(p.date);
        ttHum.textContent = p.hum !== null ? `${p.hum.toFixed(1)}%` : "—";
        ttRain.textContent = `${p.rain.toFixed(1)} mm`;

        const svgRect = historySvg.getBoundingClientRect();
        const pxX = (p.x / W) * svgRect.width;
        const pxY = ((p.yHum ?? pad.top + plotH * 0.4) / H) * svgRect.height;

        chartTooltip.hidden = false;
        const tipW = chartTooltip.offsetWidth || 170;
        const left = pxX + 14 + tipW > svgRect.width ? Math.max(8, pxX - tipW - 14) : pxX + 14;
        const top = Math.max(8, pxY - 24);
        chartTooltip.style.left = `${left}px`;
        chartTooltip.style.top = `${top}px`;
      };

      const hideTip = () => {
        hoverGuide.setAttribute("visibility", "hidden");
        chartTooltip.hidden = true;
      };

      hit.addEventListener("mouseenter", showTip);
      hit.addEventListener("mousemove", showTip);
      hit.addEventListener("mouseleave", hideTip);
      historySvg.appendChild(hit);
    });
  }

  function renderLiveResult(data) {
    const pct = clamp(Number(data.probability_pct ?? Number(data.probability || 0) * 100), 0, 100);
    const level = data.level || (pct < 35 ? "low" : pct <= 65 ? "moderate" : "high");
    const features = data.features || {};

    applyLevelClass(liveVerdict, level);
    applyLevelClass(liveBadge, level);

    liveProb.textContent = `${pct.toFixed(1)}%`;
    liveBadge.textContent = data.label || "—";
    liveBarFill.style.width = `${pct.toFixed(1)}%`;

    const latStr = Number(data.latitude).toFixed(4);
    const lonStr = Number(data.longitude).toFixed(4);
    liveMetaLocal.textContent = `${data.city_name || "Local"} (${latStr}, ${lonStr})`;
    liveMetaDate.textContent = formatDateBR(data.reference_date);

    liveChipAmp.textContent = `${Number(features.amplitude_termica ?? 0).toFixed(1)} °C`;
    liveChipHum3d.textContent = `${Math.round(Number(features.umidade_media_3d ?? 0))}%`;
    liveChipRain.textContent = Number(features.chuva_hoje) === 1 ? "Sim" : "Não";

    kpiTempVal.textContent = `${Number(features.temp_max ?? 0).toFixed(1)} °C`;
    kpiTempSub.textContent = `Mínima: ${Number(features.temp_min ?? 0).toFixed(1)} °C · Δ ${Number(features.amplitude_termica ?? 0).toFixed(1)} °C`;

    kpiHumVal.textContent = `${Math.round(Number(features.umidade_media ?? 0))} %`;
    kpiHumSub.textContent = `Média móvel 3d: ${Math.round(Number(features.umidade_media_3d ?? 0))} %`;

    const dPress = Number(features.delta_pressao_24h ?? 0);
    const dPressSign = dPress >= 0 ? `+${dPress.toFixed(1)}` : dPress.toFixed(1);
    kpiPressCard.classList.remove("mint", "amber");
    kpiPressCard.classList.add(dPress < 0 ? "amber" : "mint");
    kpiPressVal.textContent = `${Number(features.pressao_media ?? 0).toFixed(1)} hPa`;
    kpiPressSub.textContent = `Variação 24h: ${dPressSign} hPa`;

    const rained = Number(features.chuva_hoje) === 1;
    kpiWindCard.classList.toggle("mint", rained);
    kpiWindVal.textContent = `${Number(features.vento_max ?? 0).toFixed(1)} km/h`;
    kpiWindSub.textContent = rained ? "Choveu hoje: Sim (> 1 mm)" : "Choveu hoje: Não";

    renderHistoryChart(data.series);
    liveResult.hidden = false;
  }

  async function fetchLivePrediction() {
    liveError.hidden = true;
    let loc;
    try {
      loc = getSelectedLocation();
    } catch (err) {
      liveErrorMsg.textContent = err.message;
      liveError.hidden = false;
      return;
    }

    setLiveLoading(true);
    try {
      const resp = await fetch("/api/predict/live", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(loc),
      });
      const payload = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(payload.detail || payload.error || `Erro HTTP ${resp.status}`);
      }
      renderLiveResult(payload);
    } catch (err) {
      liveErrorMsg.textContent = err.message || "Falha de comunicação com a API.";
      liveError.hidden = false;
    } finally {
      setLiveLoading(false);
    }
  }

  liveCitySelect.addEventListener("change", () => {
    const isCustom = liveCitySelect.value === "__custom__";
    liveCustomCoords.hidden = !isCustom;
  });

  liveFetchBtn.addEventListener("click", fetchLivePrediction);

  // --- SIMULATOR ---
  function updateSimulatorLabels() {
    const tmax = Number.parseFloat(simTmax.value);
    const tmin = Number.parseFloat(simTmin.value);
    const hum = Number.parseFloat(simHum.value);
    const hum3d = simHum3dToggle.checked ? Number.parseFloat(simHum3d.value) : hum;
    const press = Number.parseFloat(simPress.value);
    const dpress = Number.parseFloat(simDpress.value);
    const wind = Number.parseFloat(simWind.value);

    valTmax.textContent = `${tmax.toFixed(1)} °C`;
    valTmin.textContent = `${tmin.toFixed(1)} °C`;
    valHum.textContent = `${Math.round(hum)}%`;
    valHum3d.textContent = `${Math.round(hum3d)}%`;
    valPress.textContent = `${press.toFixed(1)} hPa`;
    valDpress.textContent = `${dpress >= 0 ? "+" : ""}${dpress.toFixed(1)} hPa`;
    valWind.textContent = `${Math.round(wind)} km/h`;
  }

  function getSimulatorPayload() {
    const hum = Number.parseFloat(simHum.value);
    const rainRadio = document.querySelector('input[name="sim-rain"]:checked');
    return {
      temp_max: Number.parseFloat(simTmax.value),
      temp_min: Number.parseFloat(simTmin.value),
      umidade_media: hum,
      umidade_media_3d: simHum3dToggle.checked ? Number.parseFloat(simHum3d.value) : hum,
      pressao_media: Number.parseFloat(simPress.value),
      delta_pressao_24h: Number.parseFloat(simDpress.value),
      vento_max: Number.parseFloat(simWind.value),
      chuva_hoje: rainRadio ? Number.parseInt(rainRadio.value, 10) : 0,
      mes: Number.parseInt(simMonth.value, 10),
    };
  }

  function renderSimulatorResult(data, payload) {
    const pct = clamp(Number(data.probability_pct ?? Number(data.probability || 0) * 100), 0, 100);
    const level = data.level || (pct < 35 ? "low" : pct <= 65 ? "moderate" : "high");

    applyLevelClass(simVerdict, level);
    applyLevelClass(simBadge, level);

    simProb.textContent = `${pct.toFixed(1)}%`;
    simBadge.textContent = data.label || "—";
    simBarFill.style.width = `${pct.toFixed(1)}%`;

    const monthNum = Number(data.mes ?? payload.mes);
    simMetaMonth.textContent = MONTHS[monthNum] || String(monthNum);

    const amp = Number(data.amplitude_termica ?? Math.max(0, payload.temp_max - payload.temp_min));
    const hum3d = Number(data.umidade_media_3d ?? payload.umidade_media_3d);
    const dpress = Number(payload.delta_pressao_24h);

    simChipAmp.textContent = `${amp.toFixed(1)} °C`;
    simChipHum3d.textContent = `${Math.round(hum3d)}%`;
    simChipDpress.textContent = `${dpress >= 0 ? "+" : ""}${dpress.toFixed(1)} hPa`;

    if (data.adjusted_temp_min === true) {
      const eff = Number(data.effective_temp_min ?? payload.temp_max).toFixed(1);
      simWarningMsg.textContent =
        `A temperatura mínima está maior que a máxima. Para manter a consistência física da simulação, ` +
        `a temperatura mínima efetiva foi ajustada para ${eff} °C e a amplitude térmica para 0,0 °C.`;
      simWarning.hidden = false;
    } else {
      simWarning.hidden = true;
    }
  }

  async function runSimulation() {
    simError.hidden = true;
    const payload = getSimulatorPayload();

    if (simAbortController) {
      simAbortController.abort();
    }
    simAbortController = new AbortController();

    try {
      const resp = await fetch("/api/predict/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: simAbortController.signal,
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || data.error || `Erro HTTP ${resp.status}`);
      }
      renderSimulatorResult(data, payload);
    } catch (err) {
      if (err.name === "AbortError") return;
      simErrorMsg.textContent = err.message || "Falha de comunicação com a API de simulação.";
      simError.hidden = false;
    }
  }

  function scheduleSimulation() {
    updateSimulatorLabels();
    window.clearTimeout(simDebounceTimer);
    simDebounceTimer = window.setTimeout(runSimulation, 120);
  }

  simHum3dToggle.addEventListener("change", () => {
    const enabled = simHum3dToggle.checked;
    simHum3dWrap.hidden = !enabled;
    if (enabled) {
      simHum3d.value = simHum.value;
    }
    scheduleSimulation();
  });

  [simTmax, simTmin, simHum, simHum3d, simPress, simDpress, simWind].forEach((el) => {
    el.addEventListener("input", scheduleSimulation);
  });

  simMonth.addEventListener("change", scheduleSimulation);
  simRainRadios.forEach((r) => r.addEventListener("change", scheduleSimulation));

  // Initial state
  updateSimulatorLabels();
  fetchLivePrediction();
})();