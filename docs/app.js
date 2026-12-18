/* Bright Light-Theme Controller for DH주가전망 (5 Horizons + AI Rationale Report) */

const HORIZON_NAMES = {
  5: "1주일",
  20: "1개월",
  60: "3개월",
  120: "6개월",
  250: "1년",
};

const state = {
  fileKey: localStorage.getItem("dh_file_key") || "005930.KS",
  horizon: Number(localStorage.getItem("dh_horizon") || 5),
  charts: {},
  deferredPrompt: null,
};

if (!HORIZON_NAMES[state.horizon]) state.horizon = 5;

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  });
}

window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  state.deferredPrompt = e;
  document.getElementById("installBtn").classList.remove("hidden");
  document.getElementById("installBtnSettings").classList.remove("hidden");
});

async function triggerInstall() {
  if (!state.deferredPrompt) return;
  state.deferredPrompt.prompt();
  await state.deferredPrompt.userChoice;
  state.deferredPrompt = null;
  document.getElementById("installBtn").classList.add("hidden");
  document.getElementById("installBtnSettings").classList.add("hidden");
}

function fmtPrice(val, currency) {
  if (val === null || val === undefined) return "-";
  if (currency === "KRW") return `${Math.round(val).toLocaleString("ko-KR")}원`;
  if (currency === "INDEX") return Number(val).toLocaleString("en-US", { maximumFractionDigits: 2 });
  return `$${Number(val).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function fmtPct(val, digits = 2) {
  if (val === null || val === undefined) return "-";
  const sign = val >= 0 ? "+" : "";
  return `${sign}${Number(val).toFixed(digits)}%`;
}

function destroyChart(id) {
  if (state.charts[id]) {
    state.charts[id].destroy();
    delete state.charts[id];
  }
}

function setLoading(isLoading) {
  document.getElementById("loadingBanner").classList.toggle("hidden", !isLoading);
}

function showError(msg) {
  const el = document.getElementById("errorBanner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.textContent = msg;
    el.classList.remove("hidden");
  }
}

async function loadPresets() {
  const select = document.getElementById("presetSelect");
  const res = await fetch(`./data/presets.json?t=${Date.now()}`);
  if (!res.ok) throw new Error("종목 목록을 불러올 수 없습니다. 잠시 후 새로고침해 주세요.");
  const data = await res.json();
  select.innerHTML = "";
  let matched = false;
  data.presets.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.file_key;
    opt.textContent = p.label;
    if (p.file_key === state.fileKey) {
      opt.selected = true;
      matched = true;
    }
    select.appendChild(opt);
  });
  if (!matched && data.presets.length > 0) {
    state.fileKey = data.presets[0].file_key;
    select.value = state.fileKey;
  }
  if (data.updated_at) {
    document.getElementById("autoUpdateInfo").textContent =
      `최근 자동 업데이트: ${data.updated_at} (UTC) · 평일 장 시작 전/마감 후 GitHub Actions가 5개 기간(1주~1년) 전망을 자동 갱신합니다.`;
  }
}

async function fetchForecast() {
  setLoading(true);
  showError("");
  try {
    const url = `./data/${encodeURIComponent(state.fileKey)}_${state.horizon}.json?t=${Date.now()}`;
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`해당 종목의 ${HORIZON_NAMES[state.horizon]} 전망 데이터가 아직 준비 중입니다. 잠시 후 새로고침해 주세요.`);
    }
    const data = await res.json();
    renderAll(data);
  } catch (err) {
    showError(err.message || "네트워크 오류가 발생했습니다.");
  } finally {
    setLoading(false);
  }
}

function renderAll(data) {
  const s = data.summary;
  const cur = data.currency;
  const hName = data.horizon_label || HORIZON_NAMES[data.horizon] || `${data.horizon}영업일`;

  document.getElementById("stockName").textContent = data.display_name;
  document.getElementById("asOfText").textContent =
    `기준일 ${data.as_of_date} · 피처 ${data.feature_count}개 · ${hName} 전망`;

  const badge = document.getElementById("signalBadge");
  badge.textContent = s.signal_label;
  badge.className = "signal-badge " + (s.up_probability >= 55 ? "signal-up" : s.up_probability <= 45 ? "signal-down" : "signal-neutral");

  document.getElementById("currentPrice").textContent = fmtPrice(s.current_price, cur);
  const prevEl = document.getElementById("prevRet");
  prevEl.textContent = `전일 대비 ${fmtPct(s.prev_day_return)}`;
  prevEl.className = "ret-chip " + (s.prev_day_return >= 0 ? "up" : "down");

  document.getElementById("horizonLabel").textContent = `향후 ${hName} 상승 확률`;
  document.getElementById("upProbText").textContent = `${s.up_probability.toFixed(1)}%`;
  const bar = document.getElementById("upProbBar");
  bar.style.width = `${Math.max(5, Math.min(98, s.up_probability))}%`;
  bar.style.background = s.up_probability >= 55
    ? "linear-gradient(90deg, #ff7b86, #f04452)"
    : s.up_probability <= 45
    ? "linear-gradient(90deg, #60a5fa, #3182f6)"
    : "linear-gradient(90deg, #fbbf24, #f59e0b)";

  document.getElementById("priceLow").textContent = fmtPrice(s.target_price_low, cur);
  const retLowEl = document.getElementById("retLow");
  retLowEl.textContent = fmtPct(s.expected_return_low);
  retLowEl.className = s.expected_return_low >= 0 ? "up" : "down";

  document.getElementById("priceMid").textContent = fmtPrice(s.target_price_mid, cur);
  const retMidEl = document.getElementById("retMid");
  retMidEl.textContent = fmtPct(s.expected_return_mid);
  retMidEl.className = s.expected_return_mid >= 0 ? "up" : "down";

  document.getElementById("priceHigh").textContent = fmtPrice(s.target_price_high, cur);
  const retHighEl = document.getElementById("retHigh");
  retHighEl.textContent = fmtPct(s.expected_return_high);
  retHighEl.className = s.expected_return_high >= 0 ? "up" : "down";

  // Render Trend Summary & 52W Gauge
  renderTrendSummary(data.trend_summary, cur);

  // Render AI Rationale Report
  renderAnalysisReport(data.analysis_report);

  // Source badges
  const badgeMap = {
    kr_exports: "한국 수출 ✅",
    kr_m2: "한국 M2 ✅",
    us_m2: "미국 M2 ✅",
    usdkrw: "원/달러 환율 ✅",
    sox: "반도체지수(SOX) ✅",
    vix: "VIX ✅",
  };
  const badgeWrap = document.getElementById("sourceBadges");
  badgeWrap.innerHTML = "";
  Object.entries(badgeMap).forEach(([k, label]) => {
    if (data.sources && data.sources[k]) {
      const span = document.createElement("span");
      span.className = "src-badge";
      span.textContent = label;
      badgeWrap.appendChild(span);
    }
  });

  // Top 5 feature importance
  const featList = document.getElementById("topFeaturesList");
  featList.innerHTML = "";
  const top5 = data.feature_importance.slice(0, 5);
  const maxImp = Math.max(...top5.map((f) => f.importance), 1);
  top5.forEach((f) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-meta">
        <span>${f.label}<span class="bar-cat">${f.category}</span></span>
        <strong>${f.importance.toFixed(1)}%</strong>
      </div>
      <div class="mini-track"><div class="mini-fill" style="width:${(f.importance / maxImp) * 100}%"></div></div>
    `;
    featList.appendChild(row);
  });

  // Category importance
  const catWrap = document.getElementById("categoryBars");
  catWrap.innerHTML = "";
  const colors = { "한국 수출": "#00b074", "통화량(M2)": "#f59e0b", "환율·글로벌 거시": "#3182f6", "기술적 지표": "#8b5cf6" };
  data.category_importance.forEach((c) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    const color = colors[c.category] || "#3182f6";
    row.innerHTML = `
      <div class="bar-meta">
        <span>${c.category}</span>
        <strong>${c.importance.toFixed(1)}%</strong>
      </div>
      <div class="mini-track"><div class="mini-fill" style="width:${c.importance}%;background:${color}"></div></div>
    `;
    catWrap.appendChild(row);
  });

  renderPriceChart(data);
  renderMacroCharts(data);
  renderBacktest(data);
}

function renderTrendSummary(ts, cur) {
  const maBadge = document.getElementById("maStatusBadge");
  if (!ts) {
    maBadge.textContent = "-";
    return;
  }
  maBadge.textContent = ts.ma_status || "-";
  maBadge.className = `mini-badge ${ts.ma_tone || "neutral"}`;

  const grid = document.getElementById("periodRetGrid");
  grid.innerHTML = "";
  const items = [
    { lbl: "1주", val: ts.ret_1w },
    { lbl: "1개월", val: ts.ret_1m },
    { lbl: "3개월", val: ts.ret_3m },
    { lbl: "6개월", val: ts.ret_6m },
    { lbl: "1년", val: ts.ret_1y },
  ];
  items.forEach((it) => {
    const box = document.createElement("div");
    box.className = "pret-box";
    const cls = it.val === null || it.val === undefined ? "" : it.val >= 0 ? "up" : "down";
    box.innerHTML = `<span>${it.lbl}</span><strong class="${cls}">${fmtPct(it.val, 1)}</strong>`;
    grid.appendChild(box);
  });

  document.getElementById("low52w").textContent = fmtPrice(ts.low_52w, cur);
  document.getElementById("high52w").textContent = fmtPrice(ts.high_52w, cur);
  const pos = Math.max(0, Math.min(100, ts.pos_52w ?? 50));
  document.getElementById("pos52w").textContent = `${pos.toFixed(0)}%`;
  document.getElementById("w52Fill").style.width = `${pos}%`;
  document.getElementById("w52Dot").style.left = `${pos}%`;

  const diag = document.getElementById("techDiagLine");
  const chips = [
    `20일선 ${fmtPct(ts.ma20_gap, 1)}`,
    `60일선 ${fmtPct(ts.ma60_gap, 1)}`,
  ];
  if (ts.rsi_14 !== null && ts.rsi_14 !== undefined) chips.push(`RSI ${ts.rsi_14}`);
  if (ts.vol_ratio_20 !== null && ts.vol_ratio_20 !== undefined) chips.push(`거래량 ${ts.vol_ratio_20}배`);
  if (ts.atr_14_pct !== null && ts.atr_14_pct !== undefined) chips.push(`일변동성 ${ts.atr_14_pct}%`);
  diag.innerHTML = chips.map((c) => `<span class="diag-chip">${c}</span>`).join("");
}

function renderAnalysisReport(report) {
  if (!report) return;
  document.getElementById("aiHeadline").textContent = report.headline || "";

  const bullEl = document.getElementById("bullishList");
  bullEl.innerHTML = (report.bullish_points || []).map((t) => `<li>${t}</li>`).join("");

  const riskEl = document.getElementById("riskList");
  riskEl.innerHTML = (report.risk_points || []).map((t) => `<li>${t}</li>`).join("");

  const pillarsEl = document.getElementById("pillarsContainer");
  pillarsEl.innerHTML = "";
  (report.pillars || []).forEach((p) => {
    const card = document.createElement("div");
    card.className = "pillar-card";
    const tagsHtml = (p.metrics || []).map((m) => `<span class="metric-tag">${m}</span>`).join("");
    card.innerHTML = `
      <div class="pillar-top">
        <span class="pillar-title">${p.icon || ""} ${p.title}</span>
        <span class="pillar-badge ${p.tone || "neutral"}">${p.badge || ""}</span>
      </div>
      <p class="pillar-summary">${p.summary || ""}</p>
      <div class="pillar-metrics">${tagsHtml}</div>
    `;
    pillarsEl.appendChild(card);
  });
}

function renderPriceChart(data) {
  destroyChart("priceChart");
  const hist = data.price_series;
  const cone = data.forecast_cone;
  const labels = [
    ...hist.map((p) => p.date.slice(2, 10)),
    ...cone.map((c) => c.date.slice(2, 10)),
  ];

  const closeArr = [...hist.map((p) => p.close), ...cone.map(() => null)];
  const ma20Arr = [...hist.map((p) => p.ma20), ...cone.map(() => null)];
  const ma60Arr = [...hist.map((p) => p.ma60), ...cone.map(() => null)];

  const pad = new Array(Math.max(0, hist.length - 1)).fill(null);
  const lastClose = hist.length ? hist[hist.length - 1].close : null;
  const midArr = [...pad, lastClose, ...cone.map((c) => c.mid)];
  const highArr = [...pad, lastClose, ...cone.map((c) => c.high)];
  const lowArr = [...pad, lastClose, ...cone.map((c) => c.low)];

  const ctx = document.getElementById("priceChart").getContext("2d");
  state.charts.priceChart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "종가", data: closeArr, borderColor: "#191f28", borderWidth: 2, pointRadius: 0, tension: 0.15 },
        { label: "20일선", data: ma20Arr, borderColor: "#f59e0b", borderWidth: 1.2, borderDash: [4, 4], pointRadius: 0 },
        { label: "60일선", data: ma60Arr, borderColor: "#8b5cf6", borderWidth: 1.2, borderDash: [2, 3], pointRadius: 0 },
        { label: "예상 상단", data: highArr, borderColor: "rgba(240,68,82,0.45)", borderWidth: 1, pointRadius: 0, fill: false },
        { label: "예상 하단", data: lowArr, borderColor: "rgba(49,130,246,0.45)", backgroundColor: "rgba(49,130,246,0.12)", borderWidth: 1, pointRadius: 0, fill: "-1" },
        { label: "중앙 전망", data: midArr, borderColor: "#f04452", borderWidth: 2.6, pointRadius: 2 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { color: "#4e5968", boxWidth: 10, font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#8b95a1", maxTicksLimit: 6, font: { size: 10 } }, grid: { display: false } },
        y: { ticks: { color: "#6b7684", font: { size: 10 } }, grid: { color: "#eef1f4" } },
      },
    },
  });
}

function renderDualChart(canvasId, labels, closeData, rightDatasets) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId).getContext("2d");
  state.charts[canvasId] = new Chart(ctx, {
    type: "line",
    data: {
      labels: labels.map((d) => d.slice(2, 7)),
      datasets: [
        { label: "주가", data: closeData, borderColor: "#191f28", borderWidth: 1.8, pointRadius: 0, yAxisID: "y" },
        ...rightDatasets.map((ds) => ({ ...ds, borderWidth: 1.9, pointRadius: 0, yAxisID: "y1" })),
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#4e5968", boxWidth: 10, font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#8b95a1", maxTicksLimit: 6, font: { size: 10 } }, grid: { display: false } },
        y: { position: "left", ticks: { color: "#6b7684", font: { size: 10 } }, grid: { color: "#eef1f4" } },
        y1: { position: "right", ticks: { color: "#3182f6", font: { size: 10 } }, grid: { display: false } },
      },
    },
  });
}

function renderMacroCharts(data) {
  const m = data.macro_series;
  if (!m || !m.dates || !m.dates.length) return;
  if (m.kr_exports_yoy.length) {
    renderDualChart("exportChart", m.dates, m.close, [
      { label: "한국 수출 YoY(%)", data: m.kr_exports_yoy, borderColor: "#00b074" },
    ]);
  }
  const m2Sets = [];
  if (m.kr_m2_yoy.length) m2Sets.push({ label: "한국 M2 YoY(%)", data: m.kr_m2_yoy, borderColor: "#f59e0b" });
  if (m.us_m2_yoy.length) m2Sets.push({ label: "미국 M2 YoY(%)", data: m.us_m2_yoy, borderColor: "#f04452" });
  if (m2Sets.length) renderDualChart("m2Chart", m.dates, m.close, m2Sets);

  if (m.usdkrw.length) {
    renderDualChart("fxChart", m.dates, m.close, [
      { label: "원/달러 환율", data: m.usdkrw, borderColor: "#3182f6" },
    ]);
  }
}

function renderBacktest(data) {
  const m = data.backtest.metrics;
  document.getElementById("btHitRate").textContent = `${m.hit_rate.toFixed(1)}%`;
  document.getElementById("btSamples").textContent = `검증 표본 ${Math.round(m.n_samples)}건`;
  document.getElementById("btHighConf").textContent = `${m.high_conf_hit_rate.toFixed(1)}%`;
  document.getElementById("btBandCov").textContent = `${m.band_coverage.toFixed(1)}%`;
  document.getElementById("btStratRet").textContent = fmtPct(m.strategy_return, 1);
  document.getElementById("btBhRet").textContent = `단순 보유 ${fmtPct(m.buy_hold_return, 1)}`;

  destroyChart("equityChart");
  const eq = data.backtest.equity_curve;
  if (eq && eq.length) {
    const ctx = document.getElementById("equityChart").getContext("2d");
    state.charts.equityChart = new Chart(ctx, {
      type: "line",
      data: {
        labels: eq.map((e) => e.date.slice(2, 7)),
        datasets: [
          { label: "AI 전략", data: eq.map((e) => e.strategy), borderColor: "#f04452", borderWidth: 2.2, pointRadius: 0 },
          { label: "단순 보유", data: eq.map((e) => e.buy_hold), borderColor: "#8b95a1", borderWidth: 1.6, borderDash: [4, 4], pointRadius: 0 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: "#4e5968", boxWidth: 10, font: { size: 11 } } } },
        scales: {
          x: { ticks: { color: "#8b95a1", maxTicksLimit: 6, font: { size: 10 } }, grid: { display: false } },
          y: { ticks: { color: "#6b7684", font: { size: 10 } }, grid: { color: "#eef1f4" } },
        },
      },
    });
  }

  const logWrap = document.getElementById("btLogList");
  logWrap.innerHTML = "";
  data.backtest.recent_log.forEach((row) => {
    const item = document.createElement("div");
    item.className = "bt-item";
    item.innerHTML = `
      <div class="bt-left">
        <strong>${row.date}</strong>
        <span style="color:#6b7684">상승확률 ${row.pred_prob.toFixed(1)}% · 범위 ${row.pred_low > 0 ? "+" : ""}${row.pred_low}%~${row.pred_high > 0 ? "+" : ""}${row.pred_high}%</span>
      </div>
      <div class="bt-right">
        <strong class="${row.actual_return >= 0 ? "up" : "down"}">${fmtPct(row.actual_return)}</strong>
        <span>${row.correct ? "✅ 적중" : "❌ 빗나감"}</span>
      </div>
    `;
    logWrap.appendChild(item);
  });
}

function bindEvents() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      document.getElementById(`tab-${target}`).classList.add("active");
    });
  });

  document.getElementById("presetSelect").addEventListener("change", (e) => {
    state.fileKey = e.target.value;
    localStorage.setItem("dh_file_key", state.fileKey);
    fetchForecast();
  });

  document.querySelectorAll(".h-btn").forEach((btn) => {
    if (Number(btn.dataset.horizon) === state.horizon) btn.classList.add("active");
    else btn.classList.remove("active");
    btn.addEventListener("click", () => {
      state.horizon = Number(btn.dataset.horizon);
      localStorage.setItem("dh_horizon", String(state.horizon));
      document.querySelectorAll(".h-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      fetchForecast();
    });
  });

  document.getElementById("refreshBtn").addEventListener("click", () => fetchForecast());
  document.getElementById("forceReloadBtn").addEventListener("click", async () => {
    await loadPresets();
    await fetchForecast();
    document.querySelector('.nav-btn[data-tab="forecast"]').click();
  });
  document.getElementById("installBtn").addEventListener("click", triggerInstall);
  document.getElementById("installBtnSettings").addEventListener("click", triggerInstall);
}

(async function init() {
  bindEvents();
  try {
    await loadPresets();
    await fetchForecast();
  } catch (err) {
    showError(err.message || "초기 데이터를 불러오는 중입니다. 잠시 후 새로고침해 주세요.");
  }
})();
