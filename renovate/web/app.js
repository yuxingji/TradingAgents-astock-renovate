/* ==========================================================================
   CYQ 筹码哨兵 Renovate — Interactive Frontend Controller (Apache ECharts 5)
   ========================================================================== */

const state = {
  analysis: null,
  activeTf: "long", // Default to 3Y Monthly/Long-term to avoid daily-only traps!
  klineChart: null,
  cyqChart: null,
  searchTimer: null,
};

const API_PRESETS = {
  deepseek: { baseUrl: "https://api.deepseek.com/v1", model: "deepseek-chat" },
  qwen: { baseUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1", model: "qwen-plus" },
  zhipu: { baseUrl: "https://open.bigmodel.cn/api/paas/v4", model: "glm-4-plus" },
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getThemeColors() {
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  return {
    isLight,
    text: isLight ? "#0f172a" : "#e2e8f0",
    muted: isLight ? "#475569" : "#94a3b8",
    grid: isLight ? "rgba(15,23,42,0.08)" : "rgba(148,163,184,0.12)",
    up: isLight ? "#dc2626" : "#f43f5e",
    down: isLight ? "#059669" : "#10b981",
    profitBar: isLight ? "rgba(220, 38, 38, 0.78)" : "rgba(244, 63, 94, 0.82)",
    trapBar: isLight ? "rgba(37, 99, 235, 0.65)" : "rgba(56, 189, 248, 0.62)",
    avgLine: "#f59e0b",
    costLine: "#06b6d4",
    stopLine: "#ef4444",
    tooltipBg: isLight ? "rgba(255,255,255,0.96)" : "rgba(15,23,42,0.94)",
  };
}

function initTheme() {
  const saved = localStorage.getItem("renovate_theme") || "dark";
  applyTheme(saved);
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("renovate_theme", theme);
  $("theme-toggle").textContent = theme === "light" ? "🌙 暗夜终端模式" : "☀️ 长辈大字浅色";
  if (state.analysis) {
    renderDualCharts();
  }
}

function showLoading(msg) {
  $("loading-text").textContent = msg;
  $("loading-bar").classList.remove("hidden");
  $("analyze-btn").disabled = true;
}

function hideLoading() {
  $("loading-bar").classList.add("hidden");
  $("analyze-btn").disabled = false;
}

function showError(msg) {
  const el = $("error-banner");
  el.textContent = "⚠️ " + msg;
  el.classList.remove("hidden");
}

function clearError() {
  $("error-banner").classList.add("hidden");
}

/* ---------------- Market Weather Rendering ---------------- */

function renderMarketWeather(weather) {
  $("weather-date-label").textContent =
    (weather.is_historical ? `⏪ 历史复盘日期：${weather.as_of_date}（均线严格截断）` : `📅 市场日期：${weather.as_of_date} · 先看天吃饭，大盘破位一票否决`);

  const badge = $("weather-regime-badge");
  badge.textContent = weather.regime_label;
  badge.className = "status-pill " + (weather.regime === "bear_veto" ? "pill-red" : weather.regime === "caution" ? "pill-yellow" : "pill-green");

  const veto = $("veto-banner");
  if (weather.veto_active) {
    veto.textContent = "🚨 " + weather.veto_banner;
    veto.classList.remove("hidden");
  } else {
    veto.classList.add("hidden");
  }

  $("indices-grid").innerHTML = (weather.indices || [])
    .map((idx) => {
      const chgCls = idx.change_pct >= 0 ? "text-up" : "text-down";
      const chgStr = (idx.change_pct >= 0 ? "+" : "") + idx.change_pct.toFixed(2) + "%";
      return `
        <div class="index-tile">
          <div class="index-top">
            <span class="index-name">${escapeHtml(idx.name)} <small class="mono" style="color:var(--text-muted)">${idx.code}</small></span>
            <span class="${chgCls} mono">${chgStr}</span>
          </div>
          <div class="index-price mono">${idx.close.toFixed(2)}</div>
          <div class="index-ma-tags">
            <span class="ma-tag ${idx.above_ma20 ? "ma-ok" : "ma-bad"}">${idx.above_ma20 ? "✓ 站上MA20" : "✕ 破MA20"}</span>
            <span class="ma-tag ${idx.above_ma60 ? "ma-ok" : "ma-bad"}">${idx.above_ma60 ? "✓ 站上MA60" : "✕ 破MA60"}</span>
            <span class="ma-tag ${idx.above_ma120 ? "ma-ok" : "ma-bad"}">${idx.above_ma120 ? "✓ 半年线上" : "✕ 破半年线"}</span>
          </div>
        </div>`;
    })
    .join("");

  const breadthRow = $("breadth-row");
  if (weather.advance_ratio_pct !== null && weather.advance_ratio_pct !== undefined) {
    breadthRow.classList.remove("hidden");
    const upPct = weather.advance_ratio_pct;
    const downPct = Math.max(0, 100 - upPct);
    $("breadth-text").textContent = `两市涨跌宽度：上涨 ${weather.advancing} 家 (${upPct.toFixed(1)}%) vs 下跌 ${weather.declining} 家`;
    $("turnover-total").textContent = weather.total_amount_yi > 0 ? `两市成交约 ${weather.total_amount_yi.toFixed(0)} 亿元` : "";
    $("breadth-up").style.width = `${upPct}%`;
    $("breadth-down").style.width = `${downPct}%`;
  } else {
    breadthRow.classList.add("hidden");
  }

  $("weather-signals").innerHTML = (weather.signals || [])
    .map((s) => `<span class="weather-sig-pill">• ${escapeHtml(s)}</span>`)
    .join("");
}

/* ---------------- Main Stock Analysis Rendering ---------------- */

function renderAnalysis(data) {
  state.analysis = data;
  renderMarketWeather(data.market_weather);

  $("hero-section").classList.remove("hidden");
  $("chart-section").classList.remove("hidden");
  $("rules-section").classList.remove("hidden");
  $("ai-section").classList.remove("hidden");
  $("ai-content").classList.add("hidden");
  $("ai-disclaimer").classList.add("hidden");

  // Hero Identity
  $("stock-name").textContent = data.name;
  $("stock-code").textContent = data.code;
  $("historical-badge").classList.toggle("hidden", !data.is_historical);

  const q = data.quote;
  $("stock-price").textContent = q.price.toFixed(2);
  const chgEl = $("stock-chg");
  chgEl.textContent = `${q.change_pct >= 0 ? "+" : ""}${q.change_pct.toFixed(2)}%`;
  chgEl.className = "hero-chg mono " + (q.change_pct >= 0 ? "text-up" : "text-down");

  const metaParts = [`截至 ${data.as_of_date}`];
  if (q.turnover_pct > 0) metaParts.push(`换手 ${q.turnover_pct.toFixed(2)}%`);
  if (q.pe_ttm > 0) metaParts.push(`PE(TTM) ${q.pe_ttm.toFixed(1)}`);
  if (q.mcap_yi > 0) metaParts.push(`总市值 ${q.mcap_yi.toFixed(0)}亿`);
  $("stock-meta").textContent = metaParts.join(" · ");

  const snapWarn = $("snapshot-warning");
  if (q.snapshot_warning) {
    snapWarn.textContent = "⚠️ " + q.snapshot_warning;
    snapWarn.classList.remove("hidden");
  } else {
    snapWarn.classList.add("hidden");
  }

  // Hero Verdict
  const risk = data.risk;
  const vBox = $("hero-verdict-box");
  vBox.className = `hero-verdict-box verdict-${risk.overall_light}`;
  $("overall-light-label").textContent = risk.overall_label;
  $("overall-headline").textContent = risk.overall_headline;

  // KPI Tiles (using mid-term CYQ as default anchor)
  const mid = data.cyq.mid.latest;
  const bias = ((q.price / Math.max(mid.avg_cost, 0.01) - 1) * 100).toFixed(1);
  $("kpi-avg-cost").textContent = mid.avg_cost.toFixed(2) + " 元";
  $("kpi-cost-bias").textContent = `现价偏离 ${bias >= 0 ? "+" : ""}${bias}%`;

  $("kpi-profit").textContent = mid.profit_ratio.toFixed(1) + "%";
  $("kpi-profit-hint").textContent =
    mid.profit_ratio >= 88
      ? "几乎人人盈利，警惕获利砸盘"
      : mid.profit_ratio <= 15
      ? "上方套牢盘极重，警惕解套抛压"
      : "多空盈亏处于博弈区间";

  $("kpi-conc").textContent = mid.concentration_90.toFixed(1) + "%";
  $("kpi-conc-hint").textContent =
    mid.concentration_90 <= 12
      ? "筹码干净高度集中"
      : mid.concentration_90 >= 25
      ? "筹码发散混乱"
      : "筹码集中度中等";

  $("kpi-trap").textContent = mid.upper_trap_ratio.toFixed(1) + "%";
  $("kpi-trap-hint").textContent =
    mid.upper_trap_ratio >= 35 ? "上方套牢墙很厚，反弹阻力大" : "上方短期套牢压力可控";

  $("kpi-stop").textContent = risk.invalidation_price ? `${risk.invalidation_price.toFixed(2)} 元` : "--";
  const supTxt = risk.support_zone ? `支撑 ${risk.support_zone[0]}–${risk.support_zone[1]}` : "";
  const resTxt = risk.resistance_zone ? `阻力 ${risk.resistance_zone[0]}–${risk.resistance_zone[1]}` : "";
  $("kpi-zones").textContent = [supTxt, resTxt].filter(Boolean).join(" | ") || "--";

  // Pre-fill loss calculator if user is holding at a loss
  if (risk.position_assessment.holding_status === "holding" && risk.position_assessment.pnl_pct < 0) {
    $("calc-loss-pct").value = Math.min(90, Math.max(1, Math.round(Math.abs(risk.position_assessment.pnl_pct))));
    recalcLoss();
  }

  renderDualCharts();
  renderRulesDashboard(data);
}

/* ---------------- Dual Interactive ECharts (60fps Hover Sync!) ---------------- */

function renderDualCharts() {
  const data = state.analysis;
  if (!data || typeof echarts === "undefined") return;

  const tfData = data.cyq[state.activeTf] || data.cyq.long;
  const colors = getThemeColors();
  const isWeeklyMode = state.activeTf === "ultra" && Array.isArray(data.kline_weekly) && data.kline_weekly.length > 0;
  const kline = isWeeklyMode ? data.kline_weekly : data.kline;
  const kSeriesName = isWeeklyMode ? "5年周K" : "K线";
  const ma20Name = isWeeklyMode ? "20周线" : "MA20";
  const ma60Name = isWeeklyMode ? "60周线" : "MA60";

  // Map date -> CYQ snapshot for O(1) hover scrubbing
  const snapByDate = new Map();
  for (const s of tfData.history_snapshots) {
    snapByDate.set(s.date, s);
  }

  // Update chip migration panel for active timeframe
  renderMigrationPanel(tfData);

  // Shared value Y-axis min/max anchored to visible K-line range + nearby chip peaks
  // so K-lines are never squashed flat AND every price level aligns pixel-for-pixel!
  const priceGrid = tfData.price_grid;
  const kLow = Math.min(...kline.map((d) => d.low));
  const kHigh = Math.max(...kline.map((d) => d.high));
  const userCost = data.risk.position_assessment.user_cost;
  const anchors = [kLow, kHigh];
  // Include nearby p15/p85 only if they won't squash the visible K-line range
  if (tfData.latest.p15 >= kLow * 0.72) anchors.push(tfData.latest.p15);
  if (tfData.latest.p85 <= kHigh * 1.28) anchors.push(tfData.latest.p85);
  if (userCost) anchors.push(userCost);
  if (data.risk.invalidation_price) anchors.push(data.risk.invalidation_price);
  const rawMin = Math.min(...anchors);
  const rawMax = Math.max(...anchors);
  const yPad = Math.max((rawMax - rawMin) * 0.06, 0.5);
  const yMin = Number(Math.max(0.01, rawMin - yPad).toFixed(2));
  const yMax = Number((rawMax + yPad).toFixed(2));

  // Identical pixel top/bottom margins for main K-line grid and right-hand CYQ value axis
  const MAIN_GRID_TOP = 52;
  const MAIN_GRID_BOTTOM = 132;

  if (!state.klineChart) state.klineChart = echarts.init($("kline-chart"));
  if (!state.cyqChart) state.cyqChart = echarts.init($("cyq-chart"));

  const dates = kline.map((d) => d.date);
  const ohlc = kline.map((d) => [d.open, d.close, d.low, d.high]);
  const ma20 = kline.map((d) => d.ma20);
  const ma60 = kline.map((d) => d.ma60);
  const vols = kline.map((d) => ({
    value: d.volume,
    itemStyle: { color: d.close >= d.open ? "rgba(244,63,94,0.45)" : "rgba(16,185,129,0.45)" },
  }));

  const markLines = [];
  if (data.risk.invalidation_price) {
    markLines.push({
      yAxis: data.risk.invalidation_price,
      name: "止损证伪",
      lineStyle: { color: colors.stopLine, type: "dashed", width: 1.5 },
      label: { formatter: `止损线 ${data.risk.invalidation_price}`, color: colors.stopLine, position: "insideEndTop" },
    });
  }
  if (userCost) {
    markLines.push({
      yAxis: userCost,
      name: "我的成本",
      lineStyle: { color: colors.costLine, type: "solid", width: 2 },
      label: { formatter: `我的成本 ${userCost}`, color: colors.costLine, position: "insideStartTop" },
    });
  }

  state.klineChart.setOption(
    {
      animation: false,
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "cross", lineStyle: { color: colors.muted, type: "dashed" } },
        backgroundColor: colors.tooltipBg,
        borderColor: colors.grid,
        textStyle: { color: colors.text, fontSize: 12 },
        formatter: (params) => {
          const kItem = params.find((p) => p.seriesName === kSeriesName);
          if (!kItem) return "";
          const row = kline[kItem.dataIndex];
          if (!row) return "";
          return [
            `<strong>${row.date}${isWeeklyMode ? "（周K收盘）" : ""}</strong>`,
            `开 ${row.open} · 高 ${row.high} · 低 ${row.low} · 收 <b>${row.close}</b>`,
            `涨跌 <span style="color:${row.pct_chg >= 0 ? colors.up : colors.down}">${row.pct_chg >= 0 ? "+" : ""}${row.pct_chg}%</span> · ${isWeeklyMode ? "周" : ""}换手 ${row.turnover_pct}%`,
            `${ma20Name} ${row.ma20} · ${ma60Name} ${row.ma60}`,
          ].join("<br/>");
        },
      },
      legend: {
        top: 6,
        left: 8,
        textStyle: { color: colors.muted, fontSize: 12 },
        data: [kSeriesName, ma20Name, ma60Name],
      },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      grid: [
        { left: 58, right: 12, top: MAIN_GRID_TOP, bottom: MAIN_GRID_BOTTOM },
        { left: 58, right: 12, height: 74, bottom: 34 },
      ],
      xAxis: [
        {
          type: "category",
          data: dates,
          axisLine: { lineStyle: { color: colors.grid } },
          axisLabel: { color: colors.muted, fontSize: 11 },
        },
        {
          type: "category",
          gridIndex: 1,
          data: dates,
          axisLabel: { show: false },
          axisLine: { lineStyle: { color: colors.grid } },
        },
      ],
      yAxis: [
        {
          type: "value",
          min: yMin,
          max: yMax,
          splitLine: { lineStyle: { color: colors.grid } },
          axisLabel: { color: colors.muted, fontSize: 11 },
        },
        {
          type: "value",
          gridIndex: 1,
          splitNumber: 2,
          splitLine: { show: false },
          axisLabel: { show: false },
        },
      ],
      dataZoom: [
        { type: "inside", xAxisIndex: [0, 1], start: isWeeklyMode ? 0 : 20, end: 100 },
        { type: "slider", xAxisIndex: [0, 1], bottom: 4, height: 18, start: isWeeklyMode ? 0 : 20, end: 100 },
      ],
      series: [
        {
          name: kSeriesName,
          type: "candlestick",
          data: ohlc,
          itemStyle: {
            color: colors.up,
            color0: colors.down,
            borderColor: colors.up,
            borderColor0: colors.down,
          },
          markLine: { symbol: "none", silent: true, data: markLines },
        },
        {
          name: ma20Name,
          type: "line",
          data: ma20,
          showSymbol: false,
          lineStyle: { color: "#f59e0b", width: 1.5 },
        },
        {
          name: ma60Name,
          type: "line",
          data: ma60,
          showSymbol: false,
          lineStyle: { color: "#818cf8", width: 1.8 },
        },
        {
          name: "成交量",
          type: "bar",
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: vols,
        },
      ],
    },
    true
  );

  // Helper to update right-hand horizontal CYQ chart on exact shared value Y-axis
  function updateCyqPanel(snap) {
    if (!snap) return;
    $("hud-date").textContent = snap.date;
    $("hud-close").textContent = snap.close.toFixed(2);
    $("hud-profit").textContent = snap.profit_ratio.toFixed(1) + "%";
    $("hud-avg").textContent = snap.avg_cost.toFixed(2);
    $("hud-peak").textContent = snap.main_peak_price.toFixed(2);
    $("hud-conc").textContent = snap.concentration_90.toFixed(1) + "%";
    $("hud-trap").textContent = snap.upper_trap_ratio.toFixed(1) + "%";
    $("hud-est-tag").classList.toggle("hidden", !tfData.turnover_estimated);

    // Build true HORIZONTAL bar slices [pct, price, prevPrice, nextPrice] inside [yMin, yMax]
    // Using ECharts `custom` rect series guarantees bars always grow left-to-right from x=0
    // (ECharts `bar` with dual `value` axes defaults to vertical bars from y=0!).
    const barData = [];
    let maxBinPct = 1;
    for (let idx = 0; idx < priceGrid.length; idx++) {
      const p = priceGrid[idx];
      if (p < yMin || p > yMax) continue;
      const pct = snap.bins[idx];
      if (pct > maxBinPct) maxBinPct = pct;
      const prevP = idx > 0 ? priceGrid[idx - 1] : p - (priceGrid[1] - priceGrid[0]);
      const nextP = idx < priceGrid.length - 1 ? priceGrid[idx + 1] : p + (priceGrid[idx] - priceGrid[idx - 1]);
      const isProfit = p <= snap.close;
      barData.push({
        value: [pct, p, prevP, nextP],
        itemStyle: {
          color: isProfit ? colors.profitBar : colors.trapBar,
        },
      });
    }

    const cyqMarks = [
      {
        yAxis: snap.close,
        lineStyle: { color: colors.text, type: "solid", width: 1.6 },
        label: { formatter: `现价 ${snap.close}`, color: colors.text, position: "insideEndTop", fontSize: 11, fontWeight: 700 },
      },
      {
        yAxis: snap.avg_cost,
        lineStyle: { color: colors.avgLine, type: "dashed", width: 1.6 },
        label: { formatter: `均价 ${snap.avg_cost}`, color: colors.avgLine, position: "insideEndBottom", fontSize: 11, fontWeight: 700 },
      },
    ];
    if (userCost && userCost >= yMin && userCost <= yMax) {
      cyqMarks.push({
        yAxis: userCost,
        lineStyle: { color: colors.costLine, type: "solid", width: 2 },
        label: { formatter: `我的成本 ${userCost}`, color: colors.costLine, position: "insideStartTop", fontSize: 11, fontWeight: 700 },
      });
    }

    state.cyqChart.setOption(
      {
        animation: false,
        backgroundColor: "transparent",
        title: {
          text: `${tfData.label} 筹码峰`,
          subtext: `红=获利盘 ${snap.profit_ratio}% · 蓝=套牢盘 ${(100 - snap.profit_ratio).toFixed(1)}%`,
          left: 8,
          top: 2,
          itemGap: 4,
          textStyle: { color: colors.text, fontSize: 12, fontWeight: 800 },
          subtextStyle: { color: colors.muted, fontSize: 11 },
        },
        grid: { left: 52, right: 16, top: MAIN_GRID_TOP, bottom: MAIN_GRID_BOTTOM },
        tooltip: {
          trigger: "item",
          backgroundColor: colors.tooltipBg,
          borderColor: colors.grid,
          textStyle: { color: colors.text, fontSize: 12 },
          formatter: (p) => {
            if (!p || !Array.isArray(p.value)) return "";
            const [pct, price] = p.value;
            const kind = price <= snap.close ? "获利盘（下方盈利）" : "套牢盘（上方阻力）";
            return `价位 <b>${Number(price).toFixed(2)}</b> 元<br/>该价位筹码占比：<b>${Number(pct).toFixed(2)}%</b><br/>性质：${kind}`;
          },
        },
        xAxis: {
          type: "value",
          min: 0,
          max: Number((maxBinPct * 1.15).toFixed(2)),
          splitNumber: 3,
          splitLine: { lineStyle: { color: colors.grid } },
          axisLabel: { color: colors.muted, fontSize: 10, formatter: (v) => `${Number(v).toFixed(1)}%` },
        },
        yAxis: {
          type: "value",
          min: yMin,
          max: yMax,
          splitLine: { lineStyle: { color: colors.grid } },
          axisLabel: { color: colors.muted, fontSize: 10, showMinLabel: false, showMaxLabel: false },
          axisLine: { lineStyle: { color: colors.grid } },
        },
        series: [
          {
            name: "筹码峰",
            type: "custom",
            clip: true,
            renderItem: (params, api) => {
              const pct = api.value(0);
              const price = api.value(1);
              const prevP = api.value(2);
              const nextP = api.value(3);
              const start = api.coord([0, price]);
              const end = api.coord([pct, price]);
              const yTop = api.coord([0, (price + nextP) / 2])[1];
              const yBot = api.coord([0, (price + prevP) / 2])[1];
              const rawH = Math.abs(yBot - yTop);
              const height = Math.max(1.8, rawH - 0.6);
              const y = Math.min(yTop, yBot) + (rawH - height) / 2;
              const width = Math.max(0, end[0] - start[0]);
              return {
                type: "rect",
                shape: { x: start[0], y, width, height },
                style: api.style(),
              };
            },
            data: barData,
            markLine: { symbol: "none", silent: true, data: cyqMarks },
          },
        ],
      },
      true
    );
  }

  // Initial render = latest snapshot
  updateCyqPanel(tfData.latest);

  // 60fps Hover Sync: strictly filter axisDim === "x" so Y-axis price values are never read as date indices
  state.klineChart.off("updateAxisPointer");
  state.klineChart.on("updateAxisPointer", (evt) => {
    const axesInfo = evt.axesInfo;
    if (!axesInfo || !axesInfo.length) return;
    const xAxisInfo = axesInfo.find((a) => a.axisDim === "x");
    if (!xAxisInfo) return;
    const idx = xAxisInfo.value;
    if (typeof idx === "number" && dates[idx]) {
      const snap = snapByDate.get(dates[idx]);
      if (snap) updateCyqPanel(snap);
    }
  });
}

function renderMigrationPanel(tfData) {
  const mig = tfData.migration;
  const badge = $("migration-badge");
  const statusMap = {
    distributing: { text: "🔴 高位派发搬家", cls: "pill-red" },
    locked: { text: "🟢 低位主峰锁仓", cls: "pill-green" },
    accumulating: { text: "🟡 低位聚集换手", cls: "pill-yellow" },
    neutral: { text: "⚪ 温和换手", cls: "pill-neutral" },
  };
  const st = statusMap[mig.status] || statusMap.neutral;
  badge.textContent = st.text;
  badge.className = "status-pill " + st.cls;

  $("migration-summary").textContent = mig.summary;
  $("mig-low").textContent = `${mig.low_zone_prev_pct}% → ${mig.low_zone_curr_pct}% (${mig.low_zone_delta_pct >= 0 ? "+" : ""}${mig.low_zone_delta_pct}%)`;
  $("mig-high").textContent = `${mig.high_zone_prev_pct}% → ${mig.high_zone_curr_pct}% (${mig.high_zone_delta_pct >= 0 ? "+" : ""}${mig.high_zone_delta_pct}%)`;
  $("mig-peaks").textContent =
    (tfData.peak_zones || [])
      .map((z) => `${z.price}元(${z.kind === "resistance" ? "压" : z.kind === "support" ? "撑" : "中"} ${z.share_pct}%)`)
      .join(" · ") || "--";
}

/* ---------------- Rules Dashboard Rendering ---------------- */

function renderRulesDashboard(data) {
  const risk = data.risk;
  const pvb = risk.pullback_vs_breakdown;

  const pvbBadge = $("pvb-badge");
  pvbBadge.textContent = pvb.verdict_label;
  pvbBadge.className = `status-pill pill-${pvb.risk_level}`;
  $("pvb-summary").textContent = pvb.summary;

  $("pvb-checklist").innerHTML = pvb.checklist
    .map(
      (item) => `
      <div class="rule-row rule-${item.severity}">
        <div class="rule-head">
          <span>${escapeHtml(item.category)} · ${escapeHtml(item.title)}</span>
          <span class="mono">${escapeHtml(item.metric_value)}</span>
        </div>
        <div class="rule-detail">${escapeHtml(item.detail)}</div>
      </div>`
    )
    .join("");

  $("right-side-gate").innerHTML = risk.right_side_conditions
    .map(
      (c) => `
      <div class="gate-item ${c.passed ? "gate-pass" : "gate-fail"}">
        <div>
          <div style="font-weight:700">${c.passed ? "✅" : "❌"} ${escapeHtml(c.label)}</div>
          <div class="rule-detail mono">${escapeHtml(c.detail)}</div>
        </div>
        <span class="status-pill ${c.passed ? "pill-green" : "pill-red"}">${c.passed ? "通过" : "未达标"}</span>
      </div>`
    )
    .join("");

  // Position assessment
  const pos = risk.position_assessment;
  $("pos-zone").textContent = pos.zone_description;
  $("pos-rule").textContent = "👉 " + pos.action_rule;
  const avgWarn = $("pos-avg-warn");
  if (pos.averaging_down_warning) {
    avgWarn.textContent = pos.averaging_down_warning;
    avgWarn.classList.remove("hidden");
  } else {
    avgWarn.classList.add("hidden");
  }

  // Hard warnings
  $("hard-warnings-list").innerHTML = risk.hard_warnings.length
    ? risk.hard_warnings
        .map(
          (w) => `
          <div class="rule-row rule-${w.severity}">
            <div class="rule-head">
              <span>${w.severity === "red" ? "🔴" : w.severity === "yellow" ? "🟡" : "🟢"} ${escapeHtml(w.title)}</span>
              <span class="mono">${escapeHtml(w.metric_value)}</span>
            </div>
            <div class="rule-detail">${escapeHtml(w.detail)}</div>
          </div>`
        )
        .join("")
    : `<div class="rule-row rule-green"><div class="rule-head">🟢 暂未触发高危硬红灯</div><div class="rule-detail">请仍严格遵守分批轻仓与止损底线。</div></div>`;

  // Extras summary
  const ex = data.extras;
  const pills = [];
  if (ex.holders.length) {
    const h = ex.holders[0];
    pills.push(`👥 最新股东户数(${h.end_date}): ${h.holder_num.toLocaleString()} 户${h.change_pct !== null ? ` (${h.change_pct >= 0 ? "+" : ""}${h.change_pct}%)` : ""}`);
  }
  if (ex.lockups.length) {
    pills.push(`🔓 近期/未来90天解禁: ${ex.lockups.length} 批（最近 ${ex.lockups[0].free_date}）`);
  } else {
    pills.push("🔓 未来90天无大额限售解禁记录");
  }
  if (ex.fund_flow_5d_net_wan !== null) {
    pills.push(`💰 近5日主力净流入: ${(ex.fund_flow_5d_net_wan / 10000).toFixed(2)} 亿元`);
  }
  if (ex.dragon_tiger.length) {
    pills.push(`🐉 近45日龙虎榜上榜 ${ex.dragon_tiger.length} 次`);
  }
  $("extras-strip").innerHTML = pills.map((p) => `<span class="weather-sig-pill">${escapeHtml(p)}</span>`).join("");
}

/* ---------------- API Calls ---------------- */

async function loadAnalysis() {
  clearError();
  const ticker = $("ticker-input").value.trim();
  if (!ticker) return;
  const asOfDate = $("date-input").value.trim();
  const holdingStatus = $("holding-select").value;
  const userCost = $("cost-input").value.trim();

  const params = new URLSearchParams({ ticker, holding_status: holdingStatus });
  if (asOfDate) params.set("as_of_date", asOfDate);
  if (holdingStatus === "holding" && userCost && Number(userCost) > 0) {
    params.set("user_cost", userCost);
  }

  showLoading(`正在分析 ${ticker}${asOfDate ? `（历史复盘 ${asOfDate}）` : ""} 的三周期筹码与硬规则预警...`);
  try {
    const resp = await fetch(`/api/analyze?${params.toString()}`);
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || "分析请求失败");
    renderAnalysis(body);
  } catch (err) {
    showError(err.message);
  } finally {
    hideLoading();
  }
}

async function runAiDiagnosis() {
  if (!state.analysis) return;
  clearError();
  $("ai-loading").classList.remove("hidden");
  $("ai-content").classList.add("hidden");
  $("ai-diagnose-btn").disabled = true;

  const savedCfg = getSavedLlmConfig();
  const payload = {
    ticker: state.analysis.code,
    as_of_date: $("date-input").value.trim() || null,
    holding_status: $("holding-select").value,
    user_cost: $("holding-select").value === "holding" && Number($("cost-input").value) > 0 ? Number($("cost-input").value) : null,
    llm_base_url: savedCfg.baseUrl || null,
    llm_model: savedCfg.model || null,
    llm_api_key: savedCfg.apiKey || null,
  };

  try {
    const resp = await fetch("/api/diagnose", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || "AI 诊断失败");

    $("ai-model-tag").textContent = body.model;
    $("ai-risks").innerHTML = body.red_team_risks.map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    $("ai-chip").textContent = body.chip_interpretation;
    $("ai-invalidation").textContent = body.invalidation_rule;
    $("ai-action").textContent = body.action_plan;
    $("ai-disclaimer").textContent = body.disclaimer;

    $("ai-content").classList.remove("hidden");
    $("ai-disclaimer").classList.remove("hidden");
    $("ai-section").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    showError(err.message);
  } finally {
    $("ai-loading").classList.add("hidden");
    $("ai-diagnose-btn").disabled = false;
  }
}

/* ---------------- Paper Bottom-Fish Journal ---------------- */

async function loadJournal() {
  try {
    const resp = await fetch("/api/journal");
    if (!resp.ok) return;
    const rows = await resp.json();
    renderJournal(rows);
  } catch (_) {}
}

function renderJournal(rows) {
  const tbody = $("journal-tbody");
  const statsEl = $("journal-stats");

  if (!rows.length) {
    statsEl.textContent = "0 笔记录";
    statsEl.className = "status-pill pill-neutral";
    tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">暂无记录。点击上方「🛡️ 手痒模拟抄底 10万」即可记一笔！</td></tr>`;
    return;
  }

  const totalPnl = rows.reduce((acc, r) => acc + (r.pnl_yuan || 0), 0);
  if (totalPnl < 0) {
    statsEl.textContent = `共 ${rows.length} 笔 · 幸好没买！少亏 ${Math.abs(totalPnl).toLocaleString()} 元`;
    statsEl.className = "status-pill pill-green";
  } else {
    statsEl.textContent = `共 ${rows.length} 笔 · 模拟合计 +${totalPnl.toLocaleString()} 元`;
    statsEl.className = "status-pill pill-yellow";
  }

  const fmtPct = (v) => {
    if (v === null || v === undefined) return `<span style="color:var(--text-muted)">待结算</span>`;
    return `<span class="${v >= 0 ? "text-up" : "text-down"} mono">${v >= 0 ? "+" : ""}${v.toFixed(1)}%</span>`;
  };

  tbody.innerHTML = rows
    .map((r) => {
      const lightEmoji = r.overall_light === "red" ? "🔴" : r.overall_light === "yellow" ? "🟡" : "🟢";
      const pnlStr =
        r.pnl_yuan !== null && r.pnl_yuan !== undefined
          ? `<span class="${r.pnl_yuan >= 0 ? "text-up" : "text-down"} mono">${r.pnl_yuan >= 0 ? "+" : ""}${r.pnl_yuan.toLocaleString()}元</span>`
          : "--";
      return `
        <tr>
          <td><b>${escapeHtml(r.name)}</b> <span class="mono" style="color:var(--text-muted)">${r.code}</span><br/><small class="mono" style="color:var(--text-muted)">${r.entry_date}</small></td>
          <td>${lightEmoji}</td>
          <td class="mono">${r.entry_price.toFixed(2)}</td>
          <td>${fmtPct(r.return_5d_pct)}</td>
          <td>${fmtPct(r.return_15d_pct)}</td>
          <td>${fmtPct(r.return_pct)}<br/><small>${pnlStr}</small></td>
          <td><button class="del-btn" data-del-id="${r.id}" title="删除">✕</button></td>
        </tr>`;
    })
    .join("");
}

async function logPaperBottomFish() {
  if (!state.analysis) return;
  const a = state.analysis;
  try {
    const resp = await fetch("/api/journal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        code: a.code,
        name: a.name,
        entry_date: a.as_of_date,
        entry_price: a.quote.price,
        amount_yuan: 100000,
        market_regime: a.market_weather.regime,
        overall_light: a.risk.overall_light,
        note: "手痒模拟抄底 10万",
      }),
    });
    if (!resp.ok) throw new Error("记录模拟单失败");
    await loadJournal();
    $("journal-tbody").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    showError(err.message);
  }
}

/* ---------------- Brutal Loss & Averaging-Down Calculator ---------------- */

function recalcLoss() {
  const principal = Math.max(0.1, Number($("calc-principal").value) || 20);
  const lossPct = Math.min(95, Math.max(1, Number($("calc-loss-pct").value) || 25));
  const addMoney = Math.max(0, Number($("calc-add-money").value) || 0);
  const extraDrop = Math.min(90, Math.max(1, Number($("calc-extra-drop").value) || 20));

  const currentVal = principal * (1 - lossPct / 100);
  const currentLoss = principal - currentVal;
  const recoveryGain = (1 / (1 - lossPct / 100) - 1) * 100;

  // If NOT averaging down vs averaging down, then drops another `extraDrop`%
  const noAddFinalLoss = principal - currentVal * (1 - extraDrop / 100);
  const afterAddTotalCost = principal + addMoney;
  const afterAddValNow = currentVal + addMoney;
  const afterAddValDrop = afterAddValNow * (1 - extraDrop / 100);
  const afterAddFinalLoss = afterAddTotalCost - afterAddValDrop;
  const extraCashLost = afterAddFinalLoss - noAddFinalLoss;
  const newRecoveryGain = (afterAddTotalCost / Math.max(afterAddValDrop, 0.01) - 1) * 100;

  $("calc-results").innerHTML = `
    <div class="calc-box">
      <div>① 当前账面已亏 <b class="mono">${currentLoss.toFixed(1)} 万元</b>，仅靠现有仓位回本需要暴涨：</div>
      <div class="calc-big mono">+${recoveryGain.toFixed(1)}%</div>
    </div>
    <div class="calc-box calc-box-danger">
      <div>② 如果此刻逆势补仓 <b class="mono">${addMoney.toFixed(1)} 万元</b>，万一股价再跌 <b class="mono">${extraDrop}%</b>：</div>
      <div style="margin-top:4px;">
        你的真实总亏损会直接暴增到 <span class="calc-big mono">${afterAddFinalLoss.toFixed(1)} 万元</span>
        （比不补仓多亏 <b class="mono">${extraCashLost.toFixed(1)} 万元</b> 真金白银！且此时回本需涨 <b class="mono">+${newRecoveryGain.toFixed(0)}%</b>）
      </div>
    </div>`;
}

/* ---------------- Autocomplete & Settings Modal ---------------- */

function setupAutocomplete() {
  const input = $("ticker-input");
  const dropdown = $("search-dropdown");

  input.addEventListener("input", () => {
    clearTimeout(state.searchTimer);
    const q = input.value.trim();
    if (!q) {
      dropdown.classList.add("hidden");
      return;
    }
    state.searchTimer = setTimeout(async () => {
      try {
        const resp = await fetch(`/api/search?q=${encodeURIComponent(q)}`);
        const items = await resp.json();
        if (!items.length) {
          dropdown.classList.add("hidden");
          return;
        }
        dropdown.innerHTML = items
          .map(
            (it) =>
              `<div class="search-item" data-code="${it.code}"><span><b>${escapeHtml(it.name)}</b></span><span class="mono" style="color:var(--accent)">${it.code} · ${it.market}</span></div>`
          )
          .join("");
        dropdown.classList.remove("hidden");
      } catch (_) {}
    }, 240);
  });

  dropdown.addEventListener("click", (e) => {
    const row = e.target.closest(".search-item");
    if (!row) return;
    input.value = row.dataset.code;
    dropdown.classList.add("hidden");
    loadAnalysis();
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-wrap")) dropdown.classList.add("hidden");
  });
}

function getSavedLlmConfig() {
  try {
    return JSON.parse(localStorage.getItem("renovate_llm_cfg") || "{}");
  } catch {
    return {};
  }
}

function setupSettingsModal() {
  const modal = $("settings-modal");
  const openModal = () => {
    const cfg = getSavedLlmConfig();
    $("cfg-base-url").value = cfg.baseUrl || "https://api.deepseek.com/v1";
    $("cfg-model").value = cfg.model || "deepseek-chat";
    $("cfg-api-key").value = cfg.apiKey || "";
    modal.classList.remove("hidden");
  };
  const closeModal = () => modal.classList.add("hidden");

  $("settings-btn").addEventListener("click", openModal);
  $("close-modal-btn").addEventListener("click", closeModal);
  $("modal-backdrop").addEventListener("click", closeModal);

  document.querySelectorAll("[data-api-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = API_PRESETS[btn.dataset.apiPreset];
      if (!p) return;
      $("cfg-base-url").value = p.baseUrl;
      $("cfg-model").value = p.model;
    });
  });

  $("save-settings-btn").addEventListener("click", () => {
    localStorage.setItem(
      "renovate_llm_cfg",
      JSON.stringify({
        baseUrl: $("cfg-base-url").value.trim(),
        model: $("cfg-model").value.trim(),
        apiKey: $("cfg-api-key").value.trim(),
      })
    );
    closeModal();
  });

  $("clear-settings-btn").addEventListener("click", () => {
    localStorage.removeItem("renovate_llm_cfg");
    $("cfg-api-key").value = "";
    closeModal();
  });
}

/* ---------------- Bootstrap ---------------- */

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  setupAutocomplete();
  setupSettingsModal();
  recalcLoss();
  loadJournal();

  $("theme-toggle").addEventListener("click", () => {
    const curr = document.documentElement.getAttribute("data-theme");
    applyTheme(curr === "light" ? "dark" : "light");
  });

  $("holding-select").addEventListener("change", (e) => {
    $("cost-field-group").classList.toggle("hidden", e.target.value !== "holding");
  });

  $("query-form").addEventListener("submit", (e) => {
    e.preventDefault();
    loadAnalysis();
  });

  document.querySelectorAll("[data-ticker]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("ticker-input").value = btn.dataset.ticker;
      loadAnalysis();
    });
  });

  document.querySelectorAll("[data-date]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("date-input").value = btn.dataset.date;
      loadAnalysis();
    });
  });

  $("tf-tabs").addEventListener("click", (e) => {
    const tab = e.target.closest(".tf-tab");
    if (!tab) return;
    document.querySelectorAll(".tf-tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    state.activeTf = tab.dataset.tf;
    renderDualCharts();
  });

  $("paper-fish-btn").addEventListener("click", logPaperBottomFish);
  $("ai-diagnose-btn").addEventListener("click", runAiDiagnosis);

  ["calc-principal", "calc-loss-pct", "calc-add-money", "calc-extra-drop"].forEach((id) => {
    $(id).addEventListener("input", recalcLoss);
  });

  $("journal-tbody").addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-del-id]");
    if (!btn) return;
    await fetch(`/api/journal/${btn.dataset.delId}`, { method: "DELETE" });
    loadJournal();
  });

  window.addEventListener("resize", () => {
    state.klineChart && state.klineChart.resize();
    state.cyqChart && state.cyqChart.resize();
  });

  // Initial load on default flagship stock (600519)
  loadAnalysis();
});
