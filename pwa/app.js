/* Mobile PWA Controller for AI Stock Forecasting */

const state = {
  ticker: localStorage.getItem("sf_ticker") || "005930.KS",
  horizon: Number(localStorage.getItem("sf_horizon") || 5),
  years: Number(localStorage.getItem("sf_years") || 8),
  ecosKey: localStorage.getItem("sf_ecos_key") || "",
  charts: {},
  deferredPrompt: null,
};

// Register Service Worker for auto-update & Android WebAPK installability
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  });
}

// Capture Android Chrome PWA install prompt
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

function fmtPct(val) {
  if (val === null || val === undefined) return "-";
  const sign = val >= 0 ? "+" : "";
  return `${sign}${Number(val).toFixed(2)}%`;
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
  try {
    const res = await fetch("/api/presets");
    const data = await res.json();
    select.innerHTML = "";
    let found = false;
    data.presets.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.ticker;
      opt.textContent = p.label;
      if (p.ticker === state.ticker) {
        opt.selected = true;
        found = true;
      }
      select.appendChild(opt);
    });
    if (!found) {
      const opt = document.createElement("option");
      opt.value = state.ticker;
      opt.textContent = `사용자 지정 (${state.ticker})`;
      opt.selected = true;
      select.prepend(opt);
    }
  } catch (err) {
    console.error(err);
  }
}

async function fetchForecast(forceRefresh = false) {
  setLoading(true);
  showError("");
  try {
    const url = `/api/forecast?ticker=${encodeURIComponent(state.ticker)}&horizon=${state.horizon}&years=${state.years}&refresh=${forceRefresh}`;
    const headers = {};
    if (state.ecosKey) headers["X-ECOS-KEY"] = state.ecosKey;

    const res = await fetch(url, { headers });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "데이터를 불러올 수 없습니다.");
    }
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

  document.getElementById("stockName").textContent = data.display_name;
  document.getElementById("asOfText").textContent = `기준일 ${data.as_of_date} · 피처 ${data.feature_count}개 · 갱신 ${data.updated_at.slice(11, 16)}`;

  const badge = document.getElementById("signalBadge");
  badge.textContent = s.signal_label;
  badge.className = "signal-badge " + (s.up_probability >= 55 ? "signal-up" : s.up_probability <= 45 ? "signal-down" : "signal-neutral");

  document.getElementById("currentPrice").textContent = fmtPrice(s.current_price, cur);
  const prevEl = document.getElementById("prevRet");
  prevEl.textContent = `전일 대비 ${fmtPct(s.prev_day_return)}`;
  prevEl.className = "ret-chip " + (s.prev_day_return >= 0 ? "up" : "down");

  document.getElementById("horizonLabel").textContent = `향후 ${data.horizon}영업일 상승 확률`;
  document.getElementById("upProbText").textContent = `${s.up_probability.toFixed(1)}%`;
  const bar = document.getElementById("upProbBar");
  bar.style.width = `${Math.max(5, Math.min(98, s.up_probability))}%`;
  bar.style.background = s.up_probability >= 55
    ? "linear-gradient(90deg, #38bdf8, #2ecc71)"
    : s.up_probability <= 45
    ? "linear-gradient(90deg, #f97316, #f87171)"
    : "linear-gradient(90deg, #64748b, #fbbf24)";

  document.getElementById("priceLow").textContent = fmtPrice(s.target_price_low, cur);
  document.getElementById("retLow").textContent = fmtPct(s.expected_return_low);
  document.getElementById("priceMid").textContent = fmtPrice(s.target_price_mid, cur);
  document.getElementById("retMid").textContent = fmtPct(s.expected_return_mid);
  document.getElementById("priceHigh").textContent = fmtPrice(s.target_price_high, cur);
  document.getElementById("retHigh").textContent = fmtPct(s.expected_return_high);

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

  // Top 5 features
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
  const colors = { "한국 수출": "#2ecc71", "통화량(M2)": "#fbbf24", "환율·글로벌 거시": "#38bdf8", "기술적 지표": "#a78bfa" };
  data.category_importance.forEach((c) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    const color = colors[c.category] || "#38bdf8";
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

function renderPriceChart(data) {
  destroyChart("priceChart");
  const hist = data.price_series;
  const cone = data.forecast_cone;
  const labels = [...hist.map((p) => p.date.slice(5)), ...cone.map((c) => c.date.slice(5))];

  const closeArr = [...hist.map((p) => p.close), ...cone.map(() => null)];
  const ma20Arr = [...hist.map((p) => p.ma20), ...cone.map(() => null)];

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
        { label: "종가", data: closeArr, borderColor: "#38bdf8", borderWidth: 2, pointRadius: 0, tension: 0.15 },
        { label: "20일선", data: ma20Arr, borderColor: "#fbbf24", borderWidth: 1.2, borderDash: [4, 4], pointRadius: 0 },
        { label: "예상 상단", data: highArr, borderColor: "rgba(46,204,113,0.45)", borderWidth: 1, pointRadius: 0, fill: false },
        { label: "예상 하단", data: lowArr, borderColor: "rgba(46,204,113,0.45)", backgroundColor: "rgba(46,204,113,0.16)", borderWidth: 1, pointRadius: 0, fill: "-1" },
        { label: "중앙 전망", data: midArr, borderColor: "#2ecc71", borderWidth: 2.5, pointRadius: 2 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { color: "#cbd5e1", boxWidth: 10, font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#9ca3af", maxTicksLimit: 6, font: { size: 10 } }, grid: { display: false } },
        y: { ticks: { color: "#9ca3af", font: { size: 10 } }, grid: { color: "rgba(255,255,255,0.06)" } },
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
        { label: "주가", data: closeData, borderColor: "#38bdf8", borderWidth: 1.8, pointRadius: 0, yAxisID: "y" },
        ...rightDatasets.map((ds) => ({ ...ds, borderWidth: 1.8, pointRadius: 0, yAxisID: "y1" })),
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", boxWidth: 10, font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#9ca3af", maxTicksLimit: 6, font: { size: 10 } }, grid: { display: false } },
        y: { position: "left", ticks: { color: "#9ca3af", font: { size: 10 } }, grid: { color: "rgba(255,255,255,0.05)" } },
        y1: { position: "right", ticks: { color: "#fbbf24", font: { size: 10 } }, grid: { display: false } },
      },
    },
  });
}

function renderMacroCharts(data) {
  const m = data.macro_series;
  if (!m || !m.dates || !m.dates.length) return;
  if (m.kr_exports_yoy.length) {
    renderDualChart("exportChart", m.dates, m.close, [
      { label: "한국 수출 YoY(%)", data: m.kr_exports_yoy, borderColor: "#2ecc71" },
    ]);
  }
  const m2Sets = [];
  if (m.kr_m2_yoy.length) m2Sets.push({ label: "한국 M2 YoY(%)", data: m.kr_m2_yoy, borderColor: "#fbbf24" });
  if (m.us_m2_yoy.length) m2Sets.push({ label: "미국 M2 YoY(%)", data: m.us_m2_yoy, borderColor: "#f472b6" });
  if (m2Sets.length) renderDualChart("m2Chart", m.dates, m.close, m2Sets);

  if (m.usdkrw.length) {
    renderDualChart("fxChart", m.dates, m.close, [
      { label: "원/달러 환율", data: m.usdkrw, borderColor: "#f97316" },
    ]);
  }
}

function renderBacktest(data) {
  const m = data.backtest.metrics;
  document.getElementById("btHitRate").textContent = `${m.hit_rate.toFixed(1)}%`;
  document.getElementById("btSamples").textContent = `검증 표본 ${Math.round(m.n_samples)}건`;
  document.getElementById("btHighConf").textContent = `${m.high_conf_hit_rate.toFixed(1)}%`;
  document.getElementById("btBandCov").textContent = `${m.band_coverage.toFixed(1)}%`;
  document.getElementById("btStratRet").textContent = fmtPct(m.strategy_return);
  document.getElementById("btBhRet").textContent = `단순 보유 ${fmtPct(m.buy_hold_return)}`;

  // Equity chart
  destroyChart("equityChart");
  const eq = data.backtest.equity_curve;
  if (eq && eq.length) {
    const ctx = document.getElementById("equityChart").getContext("2d");
    state.charts.equityChart = new Chart(ctx, {
      type: "line",
      data: {
        labels: eq.map((e) => e.date.slice(2, 7)),
        datasets: [
          { label: "AI 전략", data: eq.map((e) => e.strategy), borderColor: "#2ecc71", borderWidth: 2.2, pointRadius: 0 },
          { label: "단순 보유", data: eq.map((e) => e.buy_hold), borderColor: "#94a3b8", borderWidth: 1.6, borderDash: [4, 4], pointRadius: 0 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: "#cbd5e1", boxWidth: 10, font: { size: 11 } } } },
        scales: {
          x: { ticks: { color: "#9ca3af", maxTicksLimit: 6, font: { size: 10 } }, grid: { display: false } },
          y: { ticks: { color: "#9ca3af", font: { size: 10 } }, grid: { color: "rgba(255,255,255,0.06)" } },
        },
      },
    });
  }

  // Recent log cards
  const logWrap = document.getElementById("btLogList");
  logWrap.innerHTML = "";
  data.backtest.recent_log.forEach((row) => {
    const item = document.createElement("div");
    item.className = "bt-item";
    item.innerHTML = `
      <div class="bt-left">
        <strong>${row.date}</strong>
        <span style="color:#9ca3af">상승확률 ${row.pred_prob.toFixed(1)}% · 범위 ${row.pred_low > 0 ? "+" : ""}${row.pred_low}%~${row.pred_high > 0 ? "+" : ""}${row.pred_high}%</span>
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
  // Bottom nav tabs
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      document.getElementById(`tab-${target}`).classList.add("active");
    });
  });

  // Preset select
  document.getElementById("presetSelect").addEventListener("change", (e) => {
    state.ticker = e.target.value;
    localStorage.setItem("sf_ticker", state.ticker);
    fetchForecast(false);
  });

  // Horizon toggle
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    if (Number(btn.dataset.horizon) === state.horizon) btn.classList.add("active");
    else btn.classList.remove("active");
    btn.addEventListener("click", () => {
      state.horizon = Number(btn.dataset.horizon);
      localStorage.setItem("sf_horizon", String(state.horizon));
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      fetchForecast(false);
    });
  });

  // Refresh
  document.getElementById("refreshBtn").addEventListener("click", () => fetchForecast(true));

  // Custom ticker search
  document.getElementById("customSearchBtn").addEventListener("click", async () => {
    const raw = document.getElementById("customTickerInput").value.trim();
    if (!raw) return;
    state.ticker = raw;
    localStorage.setItem("sf_ticker", state.ticker);
    await loadPresets();
    document.querySelector('.nav-btn[data-tab="forecast"]').click();
    fetchForecast(false);
  });

  // Settings save
  document.getElementById("yearsSelect").value = String(state.years);
  document.getElementById("ecosKeyInput").value = state.ecosKey;
  document.getElementById("saveSettingsBtn").addEventListener("click", () => {
    state.years = Number(document.getElementById("yearsSelect").value);
    state.ecosKey = document.getElementById("ecosKeyInput").value.trim();
    localStorage.setItem("sf_years", String(state.years));
    localStorage.setItem("sf_ecos_key", state.ecosKey);
    document.querySelector('.nav-btn[data-tab="forecast"]').click();
    fetchForecast(true);
  });

  // Install buttons
  document.getElementById("installBtn").addEventListener("click", triggerInstall);
  document.getElementById("installBtnSettings").addEventListener("click", triggerInstall);
}

(async function init() {
  bindEvents();
  await loadPresets();
  await fetchForecast(false);
})();
