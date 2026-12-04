/* ==========================================================================
   CYQ Terminal — frontend controller (Apache ECharts 5)

   Display philosophy: show structure, levels, reward/risk and a position cap.
   No verdict lights, no exhortations. A weak market lowers the position cap;
   only an acute crash day (>=2 indices -2% or <20% advancers) escalates.

   Reward/risk, position cap and acute-day rules come from the backend
   (risk.risk_reward / risk.position_sizing / market_weather.is_acute_crash_day).
   The client-side versions below are only a fallback for older responses.
   ========================================================================== */

const state = {
  analysis: null,
  activeTf: localStorage.getItem("cyq_tf") || "long",
  boll: localStorage.getItem("cyq_boll") === "1",
  klineChart: null,
  cyqChart: null,
  searchTimer: null,
};

const WATCHLIST = [
  ["688981", "中芯国际"],
  ["300476", "胜宏科技"],
  ["301308", "江波龙"],
  ["600519", "贵州茅台"],
];

const TF_LABEL = { ultra: "5年·周", long: "3年", mid: "1年", short: "90日新筹" };

// Position-cap rules (percent of total capital)
const REGIME = {
  bull: { name: "趋势健康", cap: 20, color: "var(--pos)" },
  caution: { name: "震荡分化", cap: 15, color: "var(--warn)" },
  bear_veto: { name: "弱势破位", cap: 10, color: "var(--risk)" },
};
const RISK_PER_TRADE = 0.01; // loss at stop must not exceed 1% of capital

const VERDICT = {
  top_breakdown: ["见顶瓦解", "大周期筹码松动，伴随放量下跌与均线破位。"],
  downtrend_knife: ["下降通道", "20/60 日均线同步向下，价格仍在创新低区间。"],
  uptrend_extended: ["短期过热", "价格显著偏离 20 日线，短线获利盘集中。"],
  healthy_pullback: ["温和回踩", "中期均线未破，回调量能收敛。"],
  neutral_consolidation: ["震荡整理", "价格在筹码中枢附近震荡，方向未定。"],
};

const MIGRATION = {
  distributing: ["高位派发", "tag-risk"],
  locked: ["低位锁仓", "tag-pos"],
  accumulating: ["低位换手", "tag-info"],
  neutral: ["温和换手", ""],
};

const C = {
  text: "#d1d4dc",
  text2: "#9ca1ab",
  muted: "#6b717c",
  faint: "#444a55",
  line: "#1f252e",
  line2: "#2a313c",
  panel2: "#171c23",
  up: "#f23645",
  down: "#089981",
  warn: "#d9a441",
  accent: "#5b8def",
  ma20: "#c9b27c",
  ma60: "#8a7fd6",
  profitBar: "rgba(242, 54, 69, 0.58)",
  trapBar: "rgba(91, 141, 239, 0.42)",
  volUp: "rgba(242, 54, 69, 0.45)",
  volDown: "rgba(8, 153, 129, 0.45)",
  fontNum: '"JetBrains Mono", "Cascadia Mono", Consolas, monospace',
};

const API_PRESETS = {
  deepseek: { baseUrl: "https://api.deepseek.com/v1", model: "deepseek-chat" },
  qwen: { baseUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1", model: "qwen-plus" },
  zhipu: { baseUrl: "https://open.bigmodel.cn/api/paas/v4", model: "glm-4-plus" },
};

/* ---------------- Helpers ---------------- */

const $ = (id) => document.getElementById(id);

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Backend copy still carries emoji; strip them for display.
const EMOJI_RE = /[\u{1F000}-\u{1FAFF}\u{2300}-\u{23FF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{FE0F}\u{200D}]/gu;
function clean(s) {
  return String(s ?? "").replace(EMOJI_RE, "").replace(/\s{2,}/g, " ").trim();
}

const num = (v) => typeof v === "number" && Number.isFinite(v);
const fx = (v, d = 2) => (num(v) ? v.toFixed(d) : "—");
const sgn = (v, d = 1, suffix = "%") => (num(v) ? `${v >= 0 ? "+" : ""}${v.toFixed(d)}${suffix}` : "—");
const dirCls = (v) => (num(v) ? (v > 0 ? "up" : v < 0 ? "down" : "") : "");

function boardOf(code) {
  if (/^(688|689)/.test(code)) return ["科创板", 20];
  if (/^(300|301)/.test(code)) return ["创业板", 20];
  if (/^(8|4|92)/.test(code)) return ["北交所", 30];
  return ["主板", 10];
}

function fmtAmountYi(yi) {
  if (!num(yi) || yi <= 0) return "";
  return yi >= 10000 ? `${(yi / 10000).toFixed(2)} 万亿` : `${yi.toFixed(0)} 亿`;
}

function setProgress(on) {
  $("progress").classList.toggle("hidden", !on);
  $("analyze-btn").disabled = on;
}

function showError(msg) {
  const el = $("error-bar");
  el.textContent = msg;
  el.classList.remove("hidden");
}
const clearError = () => $("error-bar").classList.add("hidden");

/* ---------------- Derived decision numbers ---------------- */

function marketContext(w) {
  if (typeof w.is_acute_crash_day === "boolean") {
    const base = REGIME[w.regime] || REGIME.caution;
    const cap = num(w.regime_position_cap_pct) && !w.is_acute_crash_day ? w.regime_position_cap_pct : base.cap;
    return { acute: w.is_acute_crash_day, reasons: (w.acute_crash_reasons || []).map(clean), regime: { ...base, cap } };
  }
  const sharpDrops = (w.indices || []).filter((i) => i.change_pct <= -2.0).length;
  const lowBreadth = num(w.advance_ratio_pct) && w.advance_ratio_pct < 20;
  const acute = sharpDrops >= 2 || lowBreadth;
  const reasons = [];
  if (sharpDrops >= 2) reasons.push(`${sharpDrops} 个指数单日跌幅超过 2%`);
  if (lowBreadth) reasons.push(`上涨家数仅 ${w.advance_ratio_pct.toFixed(1)}%`);
  const regime = REGIME[w.regime] || REGIME.caution;
  return { acute, reasons, regime };
}

function computeLevels(data) {
  const price = data.quote.price;
  const mid = data.cyq.mid;
  const rp = data.risk.risk_reward;
  const stop = rp && num(rp.stop_price) ? rp.stop_price : data.risk.invalidation_price;

  let targets = (mid.peak_zones || [])
    .filter((z) => z.kind === "resistance" && z.price > price * 1.005)
    .sort((a, b) => a.price - b.price);
  if (!targets.length && data.risk.resistance_zone && data.risk.resistance_zone[0] > price * 1.005) {
    targets = [{ price: data.risk.resistance_zone[0], share_pct: null }];
  }
  const supports = (mid.peak_zones || [])
    .filter((z) => z.price < price * 0.995)
    .sort((a, b) => b.price - a.price);

  if (rp) {
    // Backend is the source of truth for levels and R:R.
    const tgt = [rp.target_1, rp.target_2].filter(num).map((p) => ({ price: p }));
    if (tgt.length || rp.target_source === "none") targets = tgt;
    return {
      price, stop, targets, supports,
      up: num(rp.upside_pct) ? rp.upside_pct / 100 : null,
      down: num(rp.downside_pct) ? rp.downside_pct / 100 : null,
      rr: num(rp.risk_reward_ratio) ? rp.risk_reward_ratio : null,
      atr: num(rp.atr14_pct) ? rp.atr14_pct / 100 : null,
      atrMult: rp.stop_in_atr_multiple,
      floorEnforced: !!rp.stop_floor_enforced,
      stopInsideAtr: false,
      rrAtAtr: null,
      avgCost: mid.latest.avg_cost,
    };
  }

  const t1 = targets[0] ? targets[0].price : null;
  const up = num(t1) ? t1 / price - 1 : null;
  const down = num(stop) && stop < price ? 1 - stop / price : null;
  const rr = num(up) && num(down) && down > 0 ? up / down : null;

  // A stop inside one average daily range gets hit by noise, which inflates R:R.
  // Report the R:R you'd get with the stop pushed out to 1x ATR14 as well.
  const atr = atrPct(data.kline, 14);
  const stopInsideAtr = num(down) && num(atr) && down < atr;
  const rrAtAtr = num(up) && num(atr) && atr > 0 ? up / Math.max(down || 0, atr) : null;
  const atrMult = num(down) && num(atr) && atr > 0 ? down / atr : null;
  return { price, stop, targets, supports, up, down, rr, atr, atrMult, stopInsideAtr, rrAtAtr, avgCost: mid.latest.avg_cost };
}

function atrPct(kline, n) {
  if (!Array.isArray(kline) || kline.length < n + 1) return null;
  const rows = kline.slice(-(n + 1));
  let sum = 0;
  for (let i = 1; i < rows.length; i++) {
    const { high, low } = rows[i];
    const pc = rows[i - 1].close;
    sum += Math.max(high - low, Math.abs(high - pc), Math.abs(low - pc));
  }
  return sum / n / rows[rows.length - 1].close;
}

function positionCap(ctx, lv) {
  if (ctx.acute) return { cap: 0, riskCap: null };
  // A stop inside one ATR understates real risk, so size against at least 1x ATR.
  const effDown = Math.max(lv.down || 0, lv.atr || 0);
  const riskCap = effDown > 0 ? Math.min(100, (RISK_PER_TRADE / effDown) * 100) : null;
  const cap = num(riskCap) ? Math.min(ctx.regime.cap, riskCap) : ctx.regime.cap;
  return { cap, riskCap };
}

/* ---------------- Market strip ---------------- */

function renderMarket(w) {
  $("ms-indices").innerHTML = (w.indices || [])
    .map((i) => {
      const ma = [
        ["20", i.above_ma20],
        ["60", i.above_ma60],
        ["120", i.above_ma120],
      ]
        .map(([k, on]) => `<span class="${on ? "on" : ""}" title="${on ? "站上" : "低于"} MA${k}">${k}</span>`)
        .join("");
      return `<div class="ms-idx">
        <span class="ms-idx-name">${esc(i.name)}</span>
        <span class="ms-idx-px">${fx(i.close)}</span>
        <span class="mono ${dirCls(i.change_pct)}">${sgn(i.change_pct, 2)}</span>
        <span class="ms-ma">${ma}</span>
      </div>`;
    })
    .join("");

  if (num(w.advance_ratio_pct)) {
    const amt = fmtAmountYi(w.total_amount_yi);
    $("ms-breadth").innerHTML = `
      <span>涨 <b class="mono up">${w.advancing}</b> 跌 <b class="mono down">${w.declining}</b></span>
      <span class="breadth-track"><span class="breadth-fill" style="width:${w.advance_ratio_pct}%;display:block"></span></span>
      ${amt ? `<span>成交 <b class="mono">${amt}</b></span>` : ""}`;
  } else {
    $("ms-breadth").innerHTML = w.is_historical ? `<span class="muted">复盘 ${esc(w.as_of_date)} · 历史涨跌家数不可回溯</span>` : "";
  }

  const ctx = marketContext(w);
  const capTxt = ctx.acute ? "0%" : `${ctx.regime.cap}%`;
  $("ms-regime").innerHTML = `
    <span class="regime-dot" style="background:${ctx.acute ? "var(--risk)" : ctx.regime.color}"></span>
    <span>大盘 ${ctx.acute ? "急跌日" : ctx.regime.name}</span>
    <span class="muted">仓位上限 <b class="mono" style="color:var(--text)">${capTxt}</b></span>`;

  const banner = $("acute-banner");
  if (ctx.acute) {
    banner.innerHTML = `<b>急跌日</b>${esc(ctx.reasons.join("，"))}。按规则当日仓位上限为 0，等待波动回落后再评估。`;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }
}

/* ---------------- Side panel ---------------- */

function renderSide(data) {
  const q = data.quote;
  const risk = data.risk;

  $("stock-name").textContent = data.name;
  $("stock-code").textContent = data.code;
  const [board, limit] = boardOf(data.code);
  $("board-tag").textContent = `${board} ±${limit}%`;
  $("hist-tag").classList.toggle("hidden", !data.is_historical);

  $("stock-price").textContent = fx(q.price);
  const chg = $("stock-chg");
  chg.textContent = sgn(q.change_pct, 2);
  chg.className = `chg mono ${dirCls(q.change_pct)}`;

  const meta = [`<span>${esc(data.as_of_date)}</span>`];
  if (q.turnover_pct > 0) meta.push(`<span>换手 ${fx(q.turnover_pct)}%</span>`);
  if (q.pe_ttm > 0) meta.push(`<span>PE ${fx(q.pe_ttm, 1)}</span>`);
  if (q.mcap_yi > 0) meta.push(`<span>市值 ${fmtAmountYi(q.mcap_yi)}</span>`);
  const pos = risk.position_assessment;
  if (pos.holding_status === "holding" && num(pos.pnl_pct)) {
    meta.push(`<span>持仓 <b class="${dirCls(pos.pnl_pct)}">${sgn(pos.pnl_pct)}</b></span>`);
    if (pos.recovery_gain_needed_pct > 0) meta.push(`<span>回本需 ${sgn(pos.recovery_gain_needed_pct)}</span>`);
  }
  $("stock-meta").innerHTML = meta.join("");

  const sw = $("snapshot-warning");
  sw.textContent = data.is_historical ? "复盘：K 线与筹码截断至该日；PE、市值为当前快照；价格为前复权。" : "";
  sw.classList.toggle("hidden", !data.is_historical);

  // Structure
  const pvb = risk.pullback_vs_breakdown;
  const [vLabel, vSummary] = VERDICT[pvb.verdict] || [clean(pvb.verdict_label), ""];
  $("verdict").dataset.level = pvb.risk_level;
  $("verdict-label").textContent = vLabel;
  $("verdict-summary").textContent = vSummary;

  // Reward / risk
  const lv = computeLevels(data);
  const rrEl = $("rr-value");
  if (num(lv.rr)) {
    rrEl.innerHTML = `${lv.rr.toFixed(2)}<small>:1</small>`;
    rrEl.style.color = lv.rr >= 2 ? "var(--pos)" : lv.rr < 1 ? "var(--warn)" : "var(--text)";
  } else {
    rrEl.textContent = "—";
    rrEl.style.color = "var(--muted)";
  }
  $("rr-up").textContent = num(lv.up) ? sgn(lv.up * 100) : "—";
  $("rr-up-to").textContent = lv.targets[0] ? `阻力 ${fx(lv.targets[0].price)}` : "上方无明显套牢峰";
  $("rr-down").textContent = num(lv.down) ? sgn(-lv.down * 100) : "—";
  $("rr-down-to").textContent = num(lv.stop) ? `止损 ${fx(lv.stop)}` : "";
  const note = [];
  if (num(lv.atr)) {
    note.push(`ATR14 <b>${(lv.atr * 100).toFixed(1)}%</b>${num(lv.atrMult) ? `，止损距离 = <b>${fx(lv.atrMult)}</b> 倍 ATR` : ""}`);
  }
  if (lv.floorEnforced) note.push("结构止损在一日波动之内，已下移到 1 倍 ATR。");
  if (lv.stopInsideAtr) {
    note.push(`<span class="warn">止损在一日正常波动之内，容易被噪音触发。</span>按 1 倍 ATR 止损时 R:R 为 <b>${fx(lv.rrAtAtr)}</b>`);
    rrEl.style.color = "var(--warn)";
  }
  $("rr-note").innerHTML = note.join("<br/>");

  const total = (lv.up || 0) + (lv.down || 0);
  $("rr-gauge-down").style.width = total > 0 ? `${((lv.down || 0) / total) * 100}%` : "0";
  $("rr-gauge-up").style.width = total > 0 ? `${((lv.up || 0) / total) * 100}%` : "0";

  renderLadder(lv, pos);

  // Position cap
  const why = [];
  const ps = risk.position_sizing;
  if (ps) {
    renderBackendCap(ps, data.market_weather, why);
  } else {
  const ctx = marketContext(data.market_weather);
  const pc = positionCap(ctx, lv);
  $("cap-value").textContent = `${pc.cap.toFixed(0)}%`;
  if (ctx.acute) {
    why.push(`急跌日 → <b>0%</b>`);
  } else {
    why.push(`大盘${ctx.regime.name} → <b>${ctx.regime.cap}%</b>`);
    if (num(pc.riskCap)) {
      const basis = lv.stopInsideAtr ? `按 1×ATR <b>${(lv.atr * 100).toFixed(1)}%</b> 计` : `止损距离 <b>${((lv.down || 0) * 100).toFixed(1)}%</b>`;
      why.push(`${basis}，单笔亏损 ≤1% → <b>${pc.riskCap.toFixed(1)}%</b>`);
    }
    why.push("取较小值");
  }
  const [, limitPct] = boardOf(data.code);
  if (limitPct >= 20) why.push(`±${limitPct}% 板块，跳空可能穿越止损`);
  }
  $("cap-why").innerHTML = why.join("<br/>");
  renderLotBox();

  renderPatterns(risk);
  renderChipKpis(data);
}

function renderBackendCap(ps, w, why) {
  const cap = ps.max_position_pct;
  $("cap-value").textContent = `${fx(cap, Number.isInteger(cap) ? 0 : 1)}%`;
  if (ps.is_acute_crash_day || ps.binding_constraint === "acute_crash") {
    why.push("急跌日 → <b>0%</b>");
  } else {
    const bind = (k) => (ps.binding_constraint === k ? "bind" : "");
    const regimeName = (REGIME[w.regime] || REGIME.caution).name;
    why.push(`<span class="${bind("market_regime")}">大盘${regimeName} → <b>${fx(ps.market_regime_cap_pct, 0)}%</b></span>`);
    if (num(ps.risk_budget_cap_pct)) {
      why.push(
        `<span class="${bind("risk_budget")}">风险距离 <b>${fx(ps.effective_risk_dist_pct)}%</b>${num(ps.empirical_p95_slippage_pct) ? `（含滑点 P95 ${fx(ps.empirical_p95_slippage_pct)}%）` : ""}，单笔亏损 ≤${fx(ps.risk_per_trade_pct, 0)}% → <b>${fx(ps.risk_budget_cap_pct, 1)}%</b></span>`
      );
    }
    why.push("取较小值");
  }
  if (ps.board_limit_pct >= 20) {
    const stress = num(ps.stress_loss_at_cap_pct) && cap > 0 ? `；满上限时极端亏损约 <b>${fx(ps.stress_loss_at_cap_pct)}%</b> 总资金` : "";
    why.push(`±${ps.board_limit_pct}% 板块，回测止损滑点最差 <b>${fx(ps.empirical_worst_slippage_pct, 1)}%</b>${stress}`);
  }
}

/* ---------------- Account size & lot math (browser only) ---------------- */

// Total account (holdings + cash) lives only in localStorage; it is never sent to the server.
const EQUITY_KEY = "cyq_equity_wan";
const getEquity = () => {
  const v = Number(localStorage.getItem(EQUITY_KEY));
  return v > 0 ? v * 1e4 : null;
};
const fmtYuan = (v) => (num(v) ? `¥${Math.round(v).toLocaleString("en-US")}` : "—");

// Exchange lot rules: each order needs ≥ minLot shares; size grows by `step`.
// capPct / riskPct are percentages; riskPct already includes slippage.
function lotPlan({ price, minLot, step, capPct, riskPct, equity, budgetPct = 1 }) {
  if (!(price > 0) || !(minLot > 0)) return null;
  const lotCost = price * minLot;
  const out = { lotCost, minLot, step };
  if (!(equity > 0)) return out;
  const capAmt = (equity * Math.max(capPct || 0, 0)) / 100;
  const maxShares = capAmt < lotCost ? 0 : minLot + Math.floor((capAmt - lotCost) / (price * step)) * step;
  out.lotPct = (lotCost / equity) * 100;
  out.overCap = num(capPct) && out.lotPct > capPct;
  out.maxShares = maxShares;
  out.orders = Math.floor(maxShares / minLot);
  if (num(riskPct)) {
    out.lotLoss = (lotCost * riskPct) / 100;
    out.lotLossPct = (out.lotLoss / equity) * 100;
    out.overBudget = out.lotLossPct > budgetPct + 1e-9;
  }
  return out;
}

function renderLotBox() {
  const box = $("lot-box");
  const data = state.analysis;
  const ps = data && data.risk && data.risk.position_sizing;
  const price = data && data.quote && data.quote.price;
  if (!ps || !(price > 0)) {
    box.innerHTML = "";
    return;
  }
  const equity = getEquity();
  const lv = computeLevels(data);
  const riskPct = num(ps.effective_risk_dist_pct) ? ps.effective_risk_dist_pct : num(lv.down) ? lv.down * 100 : null;
  const p = lotPlan({
    price,
    minLot: ps.min_lot_shares || 100,
    step: ps.lot_step_shares || 100,
    capPct: ps.max_position_pct,
    riskPct,
    equity,
    budgetPct: ps.risk_per_trade_pct || 1,
  });
  if (!p) {
    box.innerHTML = "";
    return;
  }
  const stepTxt = p.step === 1 ? `${p.minLot} 股起，1 股递增` : `${p.minLot} 股`;
  const rows = [`<div class="lot-row"><span class="muted">1 手</span><span class="mono">${fmtYuan(p.lotCost)}<small>${stepTxt}</small></span></div>`];
  if (equity) {
    rows.push(
      `<div class="lot-row ${p.overCap ? "bad" : ""}"><span class="muted">1 手占总资金</span><span class="mono">${fx(p.lotPct, 1)}%<small>上限 ${fx(ps.max_position_pct, 1)}%</small></span></div>`
    );
    if (num(p.lotLossPct)) {
      rows.push(
        `<div class="lot-row ${p.overBudget ? "bad" : ""}"><span class="muted">1 手止损亏损</span><span class="mono">${fmtYuan(p.lotLoss)} · ${fx(p.lotLossPct, 2)}%<small>预算 ${fx(ps.risk_per_trade_pct || 1, 0)}%</small></span></div>`
      );
    }
    const sizeTxt =
      p.maxShares > 0 ? `${p.maxShares.toLocaleString("en-US")} 股${p.orders >= 2 ? ` · 可分 ${p.orders} 笔` : " · 只能一次买入"}` : "0 股";
    rows.push(`<div class="lot-row ${p.maxShares === 0 && ps.max_position_pct > 0 ? "bad" : ""}"><span class="muted">上限内可买</span><span class="mono">${sizeTxt}</span></div>`);
    if (p.maxShares === 0 && ps.max_position_pct > 0) {
      rows.push(`<div class="lot-row"><span></span><button class="link-btn" id="lot-subs-link">同板块平替 →</button></div>`);
    }
  }
  box.innerHTML = rows.join("");
  const link = $("lot-subs-link");
  if (link) link.addEventListener("click", () => switchTab("subs"));
  // One lot does not fit the cap: start the substitute scan in the background.
  if (equity && p.maxShares === 0 && ps.max_position_pct > 0) loadSubs();
}

/* ---------------- Valuation & fundamentals ---------------- */

const val = { key: null, data: null, loading: false, ctrl: null, error: null };

async function loadValuation() {
  const key = subsKey();
  if (!key) return;
  if (val.key === key && (val.data || val.loading || val.error)) return;
  if (val.ctrl) val.ctrl.abort();
  const ctrl = new AbortController();
  Object.assign(val, { key, data: null, loading: true, ctrl, error: null });
  renderValuation();
  const [code, asOf] = key.split("|");
  const params = new URLSearchParams({ ticker: code });
  if (asOf) params.set("as_of_date", asOf);
  try {
    const resp = await fetch(`/api/valuation?${params}`, { signal: ctrl.signal });
    const body = await resp.json();
    if (val.key !== key) return;
    if (!resp.ok) throw new Error(body.detail || "估值数据获取失败");
    val.data = body;
  } catch (err) {
    if (err.name === "AbortError" || val.key !== key) return;
    val.error = err.message;
  } finally {
    if (val.key === key) {
      val.loading = false;
      val.ctrl = null;
      renderValuation();
    }
  }
}

function resetValIfStale() {
  if (val.key && val.key !== subsKey()) {
    if (val.ctrl) val.ctrl.abort();
    Object.assign(val, { key: null, data: null, loading: false, ctrl: null, error: null });
    renderValuation();
  }
}

const VAL_METRIC = { PE_TTM: "PE-TTM", PB_MRQ: "PB-MRQ" };

function anchorCard(a, primary) {
  if (!a) return "";
  const ok = a.applicability === "normal";
  const tagCls = ok ? "tag-pos" : a.applicability === "insufficient_history" ? "" : "tag-warn";
  const pctl = num(a.current_percentile_pct) ? `${fx(a.current_percentile_pct, 1)}%` : "—";
  const row = (label, m, p) =>
    `<tr><td class="muted">${label}</td><td class="num mono">${num(m) ? `${fx(m, 2)}x` : "—"}</td><td class="num mono">${num(p) ? fx(p) : "—"}</td></tr>`;
  return `<div class="val-card ${primary ? "primary" : ""} ${ok ? "" : "distorted"}">
    <div class="val-card-head">
      <span class="val-metric">${VAL_METRIC[a.metric] || esc(a.metric)}</span>
      ${primary ? '<span class="tag">主锚</span>' : ""}
      <span class="tag ${tagCls}">${esc(clean(a.applicability_label))}</span>
    </div>
    <div class="val-now mono">${num(a.current_multiple) ? `${fx(a.current_multiple, 2)}x` : "—"}<small>历史分位 ${pctl}</small></div>
    <table class="val-band">
      <thead><tr><th></th><th class="num">倍数</th><th class="num">隐含价</th></tr></thead>
      <tbody>${row("P75", a.p75_multiple, a.implied_price_p75)}${row("P50", a.p50_multiple, a.implied_price_p50)}${row("P25", a.p25_multiple, a.implied_price_p25)}</tbody>
    </table>
    <div class="fineprint">${esc(clean(a.applicability_note))}</div>
    <div class="fineprint faint">${esc(a.date_range)} · ${a.positive_days}/${a.sample_days} 日有效</div>
  </div>`;
}

// One price ladder: chip levels from /api/analyze next to valuation anchors.
function valLadder(d) {
  const price = d.current_price;
  const lv = state.analysis && state.analysis.code === d.code ? computeLevels(state.analysis) : null;
  const rows = [];
  if (lv) {
    lv.targets.forEach((t, i) => rows.push({ p: t.price, label: `阻力 ${i + 1}`, kind: "chip" }));
    if (num(lv.stop)) rows.push({ p: lv.stop, label: "止损", kind: "chip" });
  }
  for (const a of [d.pe_anchor, d.pb_anchor]) {
    if (!a) continue;
    const off = a.applicability !== "normal";
    [["P75", a.implied_price_p75], ["P50", a.implied_price_p50], ["P25", a.implied_price_p25]].forEach(([k, p]) => {
      if (num(p)) rows.push({ p, label: `${VAL_METRIC[a.metric]} ${k}`, kind: "val", off, why: a.applicability_label });
    });
  }
  rows.push({ p: price, label: "现价", kind: "now" });
  rows.sort((a, b) => b.p - a.p);
  return `<table class="table val-ladder"><tbody>${rows
    .map((r) => {
      const dist = r.kind === "now" ? "" : sgn(((r.p - price) / price) * 100);
      return `<tr class="vl-${r.kind} ${r.off ? "off" : ""}">
        <td>${esc(r.label)}${r.off ? ` <span class="muted">· ${esc(clean(r.why))}</span>` : ""}</td>
        <td class="num mono">${fx(r.p)}</td><td class="num mono muted">${dist}</td></tr>`;
    })
    .join("")}</tbody></table>`;
}

function renderValuation() {
  const box = $("val-body");
  const msg = (m) => (box.innerHTML = `<div class="r-empty-msg">${m}</div>`);
  if (val.loading) return msg("拉取财报与估值历史…");
  if (val.error) return msg(esc(val.error));
  const d = val.data;
  if (!d) return msg("打开此页时拉取财报与 3–5 年估值历史。");

  const yi = (v) => (num(v) ? fx(v, Math.abs(v) >= 100 ? 0 : 1) : "—");
  const yoy = (v) => (num(v) ? `<small class="${v < 0 ? "down" : ""}">${sgn(v, 0)}</small>` : "");
  const pct = (v) => (num(v) ? `${fx(v, 1)}%` : "—");
  const fin = (d.financial_periods || [])
    .map(
      (p) => `<tr>
      <td>${esc(p.report_name)}<small>${esc(p.notice_date)} 公告</small></td>
      <td class="num mono">${yi(p.revenue_yi)} ${yoy(p.revenue_yoy_pct)}</td>
      <td class="num mono">${yi(p.net_profit_yi)} ${yoy(p.net_profit_yoy_pct)}</td>
      <td class="num mono">${yi(p.deduct_profit_yi)} ${yoy(p.deduct_profit_yoy_pct)}</td>
      <td class="num mono">${pct(p.gross_margin_pct)}</td>
      <td class="num mono">${pct(p.net_margin_pct)}</td>
      <td class="num mono">${pct(num(p.roe_ttm_pct) ? p.roe_ttm_pct : p.roe_pct)}${num(p.roe_single_q_pct) ? `<small>单季 ${fx(p.roe_single_q_pct, 1)}%</small>` : ""}</td>
      <td class="num mono ${num(p.ocf_to_net_profit) && p.ocf_to_net_profit < 0.5 ? "warn" : ""}">${num(p.ocf_to_net_profit) ? `${fx(p.ocf_to_net_profit, 2)}x` : "—"}</td>
      <td class="num mono">${pct(p.debt_ratio_pct)}</td>
    </tr>`
    )
    .join("");

  const flags = (d.financial_red_flags || [])
    .map(
      (f) => `<div class="val-flag"><span class="sev sev-${esc(f.severity)}"></span><div><b>${esc(clean(f.title))}</b> <span class="mono muted">${esc(clean(f.metric_value))}</span><div class="fineprint">${esc(clean(f.detail))}</div></div></div>`
    )
    .join("");

  const c = d.consensus || {};
  const cons = c.available
    ? `<div class="val-cons-head muted">${c.org_count} 家机构 · 买入 ${c.buy_count} · 增持 ${c.add_count} · 中性 ${c.neutral_count}</div>
       <table class="table val-cons"><thead><tr><th>年度</th><th class="num">EPS</th><th class="num">现价对应 PE</th></tr></thead><tbody>${(c.items || [])
         .map(
           (it) =>
             `<tr><td class="mono">${it.year}${it.year_mark === "A" ? " 实际" : " 预期"}</td><td class="num mono">${fx(it.eps, 2)}</td><td class="num mono">${num(it.implied_pe) ? `${fx(it.implied_pe, 1)}x` : "—"}</td></tr>`
         )
         .join("")}</tbody></table>`
    : "";

  const pePrimary = d.primary_anchor_metric === "PE_TTM";
  const extra = [
    num(d.total_market_cap_yi) ? `总市值 ${fx(d.total_market_cap_yi, 0)} 亿${num(d.float_market_cap_a_yi) ? `（A 股流通 ${fx(d.float_market_cap_a_yi, 0)}）` : ""}` : "",
    num(d.ps_ttm) ? `PS-TTM ${fx(d.ps_ttm, 2)}x` : "",
    num(d.pcf_ocf_ttm) ? `PCF ${fx(d.pcf_ocf_ttm, 1)}x` : "",
  ]
    .filter(Boolean)
    .join(" · ");
  box.innerHTML = `
    <div class="val-top">
      <div class="val-summary">${esc(clean(d.anchor_applicability_summary))}</div>
      <div class="muted mono val-meta">${esc(d.industry_name || "")}${d.is_cyclical_industry ? " · 周期" : ""}${extra ? ` · ${extra}` : ""} · 最新财报 ${esc(d.latest_report_name || "—")}（${esc(d.latest_notice_date || "—")} 公告）</div>
    </div>
    <div class="val-grid">
      <div class="val-cards">${anchorCard(pePrimary ? d.pe_anchor : d.pb_anchor, true)}${anchorCard(pePrimary ? d.pb_anchor : d.pe_anchor, false)}</div>
      <div class="val-side">
        <div class="val-h">价位对照 <span class="muted">筹码 × 估值</span></div>
        ${valLadder(d)}
        ${c.available || c.note ? `<div class="val-h">机构一致预期 <span class="muted">不参与估值锚</span></div>${cons}<div class="fineprint">${esc(clean(c.note || ""))}</div>` : ""}
      </div>
    </div>
    ${flags ? `<div class="val-h">财报红旗</div><div class="val-flags">${flags}</div>` : ""}
    <div class="val-h">财报 <span class="muted">亿元 · 同比 · 金额与利润率为报告期累计口径，ROE 为滚动 12 个月</span></div>
    <table class="table val-fin">
      <thead><tr><th>报告期</th><th class="num">营收</th><th class="num">归母净利</th><th class="num">扣非净利</th><th class="num">毛利率</th><th class="num">净利率</th><th class="num" title="滚动 12 个月；单季未年化">ROE TTM</th><th class="num">现金流/净利</th><th class="num">负债率</th></tr></thead>
      <tbody>${fin || '<tr class="r-empty"><td colspan="9">截至该日没有已公告的财报。</td></tr>'}</tbody>
    </table>
    <p class="fineprint">${esc(clean(d.pit_alignment_note))}</p>
    <p class="fineprint">${esc(clean(d.disclaimer))}</p>
    ${(d.data_warnings || []).map((w) => `<p class="fineprint warn">${esc(clean(w))}</p>`).join("")}`;
}

/* ---------------- Substitutes ---------------- */

const subs = { key: null, data: null, loading: false, ctrl: null, sort: "corr120", cheaper: false };

const subsKey = () => (state.analysis ? `${state.analysis.code}|${$("date-input").value.trim()}` : null);

async function loadSubs(force = false) {
  const key = subsKey();
  if (!key) return;
  if (!force && subs.key === key && (subs.data || subs.loading)) return;
  if (subs.ctrl) subs.ctrl.abort();
  const ctrl = new AbortController();
  Object.assign(subs, { key, data: null, loading: true, ctrl, error: null });
  renderSubs();
  const [code, asOf] = key.split("|");
  const params = new URLSearchParams({ ticker: code, limit: "30" });
  if (asOf) params.set("as_of_date", asOf);
  try {
    const resp = await fetch(`/api/substitutes?${params}`, { signal: ctrl.signal });
    const body = await resp.json();
    if (subs.key !== key) return;
    if (!resp.ok) throw new Error(body.detail || "平替检索失败");
    subs.data = body;
  } catch (err) {
    if (err.name === "AbortError" || subs.key !== key) return;
    subs.error = err.message;
  } finally {
    if (subs.key === key) {
      subs.loading = false;
      subs.ctrl = null;
      renderSubs();
    }
  }
}

function resetSubsIfStale() {
  if (subs.key && subs.key !== subsKey()) {
    if (subs.ctrl) subs.ctrl.abort();
    Object.assign(subs, { key: null, data: null, loading: false, ctrl: null, error: null });
    $("subs-count").textContent = "";
    renderSubs();
  }
}

function renderSubs() {
  const tb = $("subs-tbody");
  const meta = $("subs-meta");
  const note = $("subs-note");
  const equity = getEquity();
  $("subs-acct-th").textContent = equity ? "上限内可买" : "起买 / 步长";
  const empty = (msg) => {
    tb.innerHTML = `<tr class="r-empty"><td colspan="11">${msg}</td></tr>`;
  };
  if (subs.loading) {
    meta.textContent = "";
    note.textContent = "";
    return empty("扫描中，约 10–20 秒…");
  }
  if (subs.error) {
    meta.textContent = "";
    note.textContent = "";
    return empty(esc(subs.error));
  }
  const d = subs.data;
  if (!d) {
    meta.textContent = "";
    note.textContent = "";
    return empty("打开此页时扫描同行业、概念与行业 ETF，约 10–20 秒。");
  }
  $("subs-count").textContent = d.items.length ? String(d.items.length) : "";
  meta.textContent = `${d.name} 1 手 ${fmtYuan(d.target_min_lot_cost_yuan)} · 扫描 ${d.candidates_scanned} · 通过 ${d.candidates_passed} · ${d.as_of_date}`;

  let items = d.items.slice();
  if (subs.cheaper) items = items.filter((x) => x.min_lot_cost_yuan < d.target_min_lot_cost_yuan);
  const rrKey = (x) => (num(x.risk_reward_ratio) ? x.risk_reward_ratio : -1);
  if (subs.sort === "lot") items.sort((a, b) => a.min_lot_cost_yuan - b.min_lot_cost_yuan || b.corr120 - a.corr120);
  else if (subs.sort === "rr") items.sort((a, b) => rrKey(b) - rrKey(a) || b.corr120 - a.corr120);
  else items.sort((a, b) => b.corr120 - a.corr120 || b.corr60 - a.corr60);

  if (!items.length) {
    empty(d.upstream_failed ? "行情源暂不可用，平替无法扫描，稍后再试。" : d.items.length ? "没有 1 手更便宜的候选。" : `相关性 ≥ ${fx(d.min_corr_threshold, 2)} 且日均成交 ≥ ${fx(d.min_avg_amount_20d_yi, 0)} 亿的候选为 0。`);
  } else {
    tb.innerHTML = items
      .map((x) => {
        const pxd = x.asset_type === "etf" ? 3 : 2;
        const src = (x.sources || []).map((s) => clean(s).replace(/^(行业|概念|行业ETF):/, "")).slice(0, 2).join(" · ");
        const srcKind = (x.sources || [])[0] ? clean(x.sources[0]).split(":")[0] : "";
        const betaCls = x.beta_flag === "跌多涨少" ? "tag-warn" : x.beta_flag === "涨多跌少" ? "tag-pos" : "";
        const rr = x.risk_reward_ratio;
        const rrCls = num(rr) ? (rr >= 2 ? "pos" : rr < 1 ? "warn" : "") : "";
        let acct;
        if (equity) {
          const p = lotPlan({
            price: x.price,
            minLot: x.min_lot_shares,
            step: x.lot_step_shares,
            capPct: x.max_position_pct,
            riskPct: num(x.downside_pct) ? x.downside_pct : null,
            equity,
          });
          // Fits: loss if the full cap is bought and stopped. Does not fit: loss of a single lot.
          if (p.maxShares > 0) {
            const full = num(x.downside_pct) ? ((p.maxShares * x.price * x.downside_pct) / 100 / equity) * 100 : null;
            acct = `${p.maxShares.toLocaleString("en-US")} 股<br/><small>满额止损 ${num(full) ? `${fx(full, 2)}%` : "—"}</small>`;
          } else {
            acct = `<span class="bad">0 股</span><br/><small class="${p.overBudget ? "bad" : ""}">1 手止损 ${num(p.lotLossPct) ? `${fx(p.lotLossPct, 2)}%` : "—"}</small>`;
          }
        } else {
          acct = `<span class="muted">${x.min_lot_shares} / ${x.lot_step_shares}</span>`;
        }
        return `<tr data-code="${esc(x.code)}" class="light-${esc(x.overall_light)}">
          <td class="stk"><b>${esc(x.name)}</b><span>${esc(x.code)}</span>${x.asset_type === "etf" ? ' <span class="tag">ETF</span>' : ""}</td>
          <td class="src" title="${esc((x.sources || []).join("；"))}"><span class="muted">${esc(srcKind)}</span> ${esc(src)}</td>
          <td class="num mono">${fmtYuan(x.min_lot_cost_yuan)}</td>
          <td class="num mono">${fx(x.corr60, 2)} / <b>${fx(x.corr120, 2)}</b></td>
          <td class="num mono">${fx(x.up_beta, 2)} / ${fx(x.down_beta, 2)}${x.beta_flag !== "弹性均衡" ? ` <span class="tag ${betaCls}">${esc(x.beta_flag)}</span>` : ""}</td>
          <td><span class="sev sev-${esc(x.overall_light)}"></span>${esc(clean(x.structure_label))}</td>
          <td class="num mono">${fx(x.stop_price, pxd)}${num(x.downside_pct) ? `<small> −${fx(x.downside_pct, 1)}%</small>` : ""}</td>
          <td class="num mono">${num(x.target_1) ? fx(x.target_1, pxd) : '<span class="muted">无</span>'}</td>
          <td class="num mono ${rrCls}">${fx(rr, 2)}</td>
          <td class="num mono">${fx(x.max_position_pct, 1)}%</td>
          <td class="num mono">${acct}</td>
        </tr>`;
      })
      .join("");
  }
  const notes = [];
  notes.push(esc(clean(d.disclaimer)));
  notes.push("涨 β / 跌 β：目标股上涨日 / 下跌日，该候选跟随的幅度（1.00 = 同幅）。止损、阻力、R:R、上限由同一套筹码风控引擎对候选单独计算。");
  if (equity) notes.push("上限内可买：按本机保存的总资金与该候选的仓位上限换算；止损亏损按止损距离计，不含滑点。");
  (d.data_warnings || []).forEach((w) => notes.push(`<span class="warn">${esc(clean(w))}</span>`));
  note.innerHTML = notes.join("<br/>");
}

function renderPatterns(risk) {
  const box = $("patterns");
  const list = risk.historical_patterns;
  if (!Array.isArray(list)) {
    box.innerHTML = `<div class="fineprint">后端未返回统计结果。</div>`;
    return;
  }
  if (!list.length) {
    box.innerHTML = `<div class="fineprint">${esc(clean(risk.historical_patterns_summary || "当前未命中已回测形态。"))}</div>`;
    return;
  }
  const pp = (v) => (num(v) ? `${v > 0 ? "+" : ""}${v.toFixed(2)}` : "—");
  const pct = (v) => (num(v) ? `${v.toFixed(1)}%` : "—");
  const ci = (r) => (Array.isArray(r) && r.length === 2 ? `${r[0].toFixed(1)}–${r[1].toFixed(1)}` : "—");
  box.innerHTML = list
    .map(
      (p) => `<div class="pat">
      <div class="pat-head">
        <span class="pat-name">${esc(clean(p.pattern_label))}</span>
        <span class="tag ${p.oos_confirmed ? "tag-pos" : ""}">${esc(p.status_label)}</span>
      </div>
      <table class="pat-table">
        <thead><tr><th></th><th>样本外 25–26</th><th>样本内 21–24</th></tr></thead>
        <tbody>
          <tr><td>笔数 / 信号日</td><td>${p.oos_n} / ${p.oos_distinct_signal_dates}</td><td>${p.is_n}</td></tr>
          <tr><td>${p.horizon_days}日胜率</td><td>${pct(p.oos_win_rate_pct)}</td><td>${pct(p.is_win_rate_pct)}</td></tr>
          <tr><td>95% 区间</td><td>${ci(p.oos_win_rate_ci95_range)}</td><td>${ci(p.is_win_rate_ci95_range)}</td></tr>
          <tr><td>随机基准胜率</td><td>${pct(p.oos_baseline_win_rate_pct)}</td><td></td></tr>
          <tr><td>均值 − 基准</td><td>${pp(p.oos_mean_diff_pp)}</td><td>${pp(p.is_mean_diff_pp)}</td></tr>
          <tr><td>中位 − 基准</td><td>${pp(p.oos_median_diff_pp)}</td><td>${pp(p.is_median_diff_pp)}</td></tr>
        </tbody>
      </table>
      <div class="fineprint">${p.oos_top3_months_share_pct >= 30 ? `样本外信号 ${p.oos_top3_months_share_pct.toFixed(0)}% 集中在 3 个月内。` : ""}沪深300当前成分股，后复权，含幸存者偏差；区间按月分块自举。</div>
    </div>`
    )
    .join("");
}

function renderLadder(lv, pos) {
  const rows = [];
  lv.targets.slice(0, 2).forEach((t, i) => rows.push({ name: `阻力 ${i + 1}`, px: t.price, cls: "is-target" }));
  rows.push({ name: "现价", px: lv.price, cls: "is-price" });
  if (num(lv.avgCost)) rows.push({ name: "中期均价", px: lv.avgCost, cls: "" });
  if (lv.supports[0]) rows.push({ name: "支撑峰", px: lv.supports[0].price, cls: "" });
  if (num(lv.stop)) rows.push({ name: "止损", px: lv.stop, cls: "is-stop" });
  if (pos.holding_status === "holding" && num(pos.user_cost)) rows.push({ name: "我的成本", px: pos.user_cost, cls: "is-cost" });

  rows.sort((a, b) => b.px - a.px);
  $("ladder").innerHTML = rows
    .map((r) => {
      const d = r.cls === "is-price" ? "" : sgn((r.px / lv.price - 1) * 100);
      return `<tr class="${r.cls}">
        <td class="l-mark"><i></i></td>
        <td class="l-name">${r.name}${r.note ? ` <span class="muted mono">${r.note}</span>` : ""}</td>
        <td class="l-px">${fx(r.px)}</td>
        <td class="l-dist">${d}</td>
      </tr>`;
    })
    .join("");
}

function renderChipKpis(data) {
  const tf = data.cyq[state.activeTf] || data.cyq.long;
  const s = tf.latest;
  $("chip-tf-label").textContent = TF_LABEL[tf.key] || tf.label;
  $("kpi-profit").textContent = `${fx(s.profit_ratio, 1)}%`;
  $("kpi-avg").textContent = fx(s.avg_cost);
  $("kpi-conc").textContent = `${fx(s.concentration_90, 1)}%`;
  $("kpi-trap").textContent = `${fx(s.upper_trap_ratio, 1)}%`;
  $("kpi-support").textContent = `${fx(s.lower_support_ratio, 1)}%`;
  const [mName, mCls] = MIGRATION[tf.migration.status] || MIGRATION.neutral;
  $("kpi-mig").innerHTML = `<span class="tag ${mCls}">${mName}</span>`;
}

/* ---------------- Detail tabs ---------------- */

const SEV_ORDER = { red: 0, yellow: 1, green: 2 };

function renderSignals(data) {
  const risk = data.risk;
  const items = [...risk.pullback_vs_breakdown.checklist, ...risk.hard_warnings.filter((w) => w.code !== "MARKET_BEAR_VETO")];
  const seen = new Set();
  const rows = items
    .filter((w) => (seen.has(w.code) ? false : seen.add(w.code)))
    .sort((a, b) => SEV_ORDER[a.severity] - SEV_ORDER[b.severity]);

  $("signals-tbody").innerHTML = rows.length
    ? rows
        .map(
          (w) => `<tr>
          <td class="col-sev"><span class="sev sev-${w.severity}"></span></td>
          <td class="td-dim">${esc(clean(w.category))}</td>
          <td><div class="td-title">${esc(clean(w.title))}</div><div class="td-detail">${esc(clean(w.detail))}</div></td>
          <td class="num">${esc(clean(w.metric_value))}</td>
        </tr>`
        )
        .join("")
    : `<tr><td colspan="4" class="empty">无触发信号</td></tr>`;

  $("gate-tbody").innerHTML = risk.right_side_conditions
    .map(
      (c) => `<tr>
      <td class="col-sev"><span class="sev ${c.passed ? "sev-green" : "sev-none"}"></span></td>
      <td class="td-title">${esc(clean(c.label).replace(/^[①②③④⑤]\s*/, ""))}</td>
      <td class="td-dim mono">${esc(clean(c.detail))}</td>
      <td class="num"><span class="tag ${c.passed ? "tag-pos" : ""}">${c.passed ? "满足" : "未满足"}</span></td>
    </tr>`
    )
    .join("");
}

function renderMigration(tf) {
  const mig = tf.migration;
  const [mName, mCls] = MIGRATION[mig.status] || MIGRATION.neutral;
  const st = $("migration-status");
  st.textContent = mName;
  st.className = `tag ${mCls}`;
  $("migration-tf").textContent = `${TF_LABEL[tf.key] || tf.label} · 近 ${mig.lookback_days} 日`;
  $("migration-summary").textContent = clean(mig.summary);
  $("mig-low").textContent = `${mig.low_zone_prev_pct}% → ${mig.low_zone_curr_pct}%  (${sgn(mig.low_zone_delta_pct)})`;
  $("mig-high").textContent = `${mig.high_zone_prev_pct}% → ${mig.high_zone_curr_pct}%  (${sgn(mig.high_zone_delta_pct)})`;
  $("mig-peaks").textContent =
    (tf.peak_zones || [])
      .map((z) => `${fx(z.price)} ${z.kind === "resistance" ? "压" : z.kind === "support" ? "撑" : "中"} ${z.share_pct}%`)
      .join("  ·  ") || "—";
}

function renderEvents(data) {
  const ex = data.extras;
  const cells = [];
  if (ex.holders.length) {
    const h = ex.holders[0];
    cells.push(["股东户数", `${h.holder_num.toLocaleString()}${num(h.change_pct) ? `  ${sgn(h.change_pct)}` : ""}`, `截至 ${h.end_date}`]);
  } else {
    cells.push(["股东户数", "—", ""]);
  }
  if (ex.lockups.length) {
    const l = ex.lockups[0];
    const total = ex.lockups.reduce((a, x) => a + (x.free_ratio_pct || 0), 0);
    cells.push(["限售解禁", `${ex.lockups.length} 批 · ${fx(total, 1)}%`, `最近 ${l.free_date}`]);
  } else {
    cells.push(["限售解禁", "无", "前 30 天至后 90 天"]);
  }
  cells.push([
    "主力净流入 5日",
    num(ex.fund_flow_5d_net_wan) ? sgn(ex.fund_flow_5d_net_wan / 1e4, 2, " 亿") : "—",
    "东财大单拆分估算",
  ]);
  cells.push(["主力净流入 当日", num(ex.fund_flow_today_net_wan) ? sgn(ex.fund_flow_today_net_wan / 1e4, 2, " 亿") : "—", "东财大单拆分估算"]);
  cells.push(["龙虎榜 45日", `${ex.dragon_tiger.length} 次`, ex.dragon_tiger[0] ? clean(ex.dragon_tiger[0].reason) : ""]);
  if (ex.data_warnings.length) cells.push(["数据缺失", ex.data_warnings.length + " 项", ex.data_warnings.join("；")]);

  $("events-grid").innerHTML = cells
    .map(
      ([k, v, note]) => `<div class="kv">
        <span class="kv-k">${esc(k)}</span>
        <span class="kv-v mono">${esc(v)}</span>
        ${note ? `<span class="fineprint">${esc(note)}</span>` : ""}
      </div>`
    )
    .join("");
}

function switchTab(pane) {
  document.querySelectorAll("#detail-tabs .tab").forEach((t) => t.classList.toggle("active", t.dataset.pane === pane));
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active", p.dataset.pane === pane));
  if (pane === "subs") loadSubs();
  if (pane === "val") loadValuation();
}

/* ---------------- Charts ---------------- */

const tooltipBase = {
  backgroundColor: C.panel2,
  borderColor: C.line2,
  borderWidth: 1,
  padding: [6, 8],
  textStyle: { color: C.text, fontSize: 11, fontFamily: C.fontNum },
  extraCssText: "box-shadow:none;border-radius:3px;",
};

// Bollinger(20, 2) on closes: a volatility picture only, never a stop level.
function bollinger(kline, n = 20, k = 2) {
  const up = [];
  const dn = [];
  for (let i = 0; i < kline.length; i++) {
    if (i < n - 1) {
      up.push(null);
      dn.push(null);
      continue;
    }
    let sum = 0;
    for (let j = i - n + 1; j <= i; j++) sum += kline[j].close;
    const mean = sum / n;
    let v = 0;
    for (let j = i - n + 1; j <= i; j++) v += (kline[j].close - mean) ** 2;
    const sd = Math.sqrt(v / n);
    up.push(Number((mean + k * sd).toFixed(3)));
    dn.push(Number((mean - k * sd).toFixed(3)));
  }
  return [up, dn];
}

function bollSeries(kline) {
  if (!state.boll) return [];
  const [up, dn] = bollinger(kline);
  const line = { color: C.faint, width: 1, type: [3, 3] };
  const s = (data) => ({ name: "BOLL", type: "line", data, showSymbol: false, silent: true, itemStyle: { color: C.faint }, lineStyle: line });
  return [s(up), s(dn)];
}

function renderCharts() {
  const data = state.analysis;
  if (!data || typeof echarts === "undefined") return;

  const tf = data.cyq[state.activeTf] || data.cyq.long;
  const weekly = state.activeTf === "ultra" && Array.isArray(data.kline_weekly) && data.kline_weekly.length > 0;
  const kline = weekly ? data.kline_weekly : data.kline;
  const kName = weekly ? "周K" : "日K";
  const ma20Name = weekly ? "MA20周" : "MA20";
  const ma60Name = weekly ? "MA60周" : "MA60";

  renderMigration(tf);
  renderChipKpis(data);

  const snapByDate = new Map(tf.history_snapshots.map((s) => [s.date, s]));
  const priceGrid = tf.price_grid;
  const lv = computeLevels(data);
  const userCost = data.risk.position_assessment.user_cost;

  // Shared Y range so K-line and chip bars align row-for-row. Recomputed from
  // the visible window on every zoom/pan, like a terminal's auto-scale.
  let yMin = 0;
  let yMax = 1;
  function computeY(i0, i1) {
    let seg = kline.slice(Math.max(0, i0), Math.min(kline.length, i1 + 1));
    if (!seg.length) seg = kline;
    const kLow = Math.min(...seg.map((d) => d.low));
    const kHigh = Math.max(...seg.map((d) => d.high));
    const near = (p) => num(p) && p >= kLow * 0.85 && p <= kHigh * 1.15;
    const anchors = [kLow, kHigh];
    [lv.stop, lv.targets[0] && lv.targets[0].price, userCost].forEach((p) => near(p) && anchors.push(p));
    const rawMin = Math.min(...anchors);
    const rawMax = Math.max(...anchors);
    const pad = Math.max((rawMax - rawMin) * 0.06, rawMax * 0.002);
    yMin = Number(Math.max(0.01, rawMin - pad).toFixed(2));
    yMax = Number((rawMax + pad).toFixed(2));
  }
  const initialBars = weekly ? kline.length : Math.min(kline.length, 120);
  const zoomStart = ((kline.length - initialBars) / kline.length) * 100;
  computeY(kline.length - initialBars, kline.length - 1);

  const GRID_TOP = 30;
  const GRID_BOTTOM = 122;

  if (!state.klineChart) state.klineChart = echarts.init($("kline-chart"), null, { renderer: "canvas" });
  if (!state.cyqChart) state.cyqChart = echarts.init($("cyq-chart"), null, { renderer: "canvas" });

  const dates = kline.map((d) => d.date);
  const levelLabel = (txt, color, pos = "insideEndTop") => ({
    formatter: txt,
    color,
    position: pos,
    fontSize: 10,
    fontFamily: C.fontNum,
  });

  // Price tags sit on the right price axis (terminal style), not over the candles.
  const axisTag = (value, bg) => ({
    formatter: fx(value),
    position: "end",
    distance: 4,
    color: "#0b0e11",
    backgroundColor: bg,
    padding: [2, 4],
    borderRadius: 2,
    fontSize: 10,
    fontFamily: C.fontNum,
  });
  // Levels in priority order; a tag that would collide with one already placed
  // falls back to a small inline label at the left edge.
  const levels = [];
  if (num(lv.stop)) levels.push(["止损", lv.stop, C.up, [4, 3]]);
  if (lv.targets[0]) levels.push(["阻力", lv.targets[0].price, C.warn, [4, 3]]);
  if (userCost) levels.push(["成本", userCost, C.accent, "solid"]);
  // Rebuilt on every zoom: levels outside the visible price range are dropped,
  // and collision checks use the current scale.
  function buildMarks() {
    const plotH = Math.max(100, $("kline-chart").clientHeight - GRID_TOP - GRID_BOTTOM);
    const pxPerUnit = plotH / (yMax - yMin);
    const placed = [];
    return levels
      .filter(([, value]) => value >= yMin && value <= yMax)
      .map(([name, value, color, dash]) => {
        const collides = placed.some((p) => Math.abs(p - value) * pxPerUnit < 15);
        placed.push(value);
        return {
          name,
          yAxis: value,
          lineStyle: { color, type: dash, width: 1 },
          label: collides ? levelLabel(`${name} ${fx(value)}`, color, "insideStartTop") : axisTag(value, color),
        };
      });
  }
  const marks = buildMarks();

  const axisLabel = { color: C.muted, fontSize: 10, fontFamily: C.fontNum, alignMinLabel: "left", alignMaxLabel: "right" };

  state.klineChart.setOption(
    {
      animation: false,
      backgroundColor: "transparent",
      textStyle: { fontFamily: C.fontNum },
      tooltip: {
        ...tooltipBase,
        trigger: "axis",
        axisPointer: {
          type: "cross",
          lineStyle: { color: C.faint, type: [3, 3] },
          crossStyle: { color: C.faint },
          label: { backgroundColor: C.line2, color: C.text, fontFamily: C.fontNum, fontSize: 10 },
        },
        formatter: (params) => {
          const k = params.find((p) => p.seriesName === kName);
          const row = k && kline[k.dataIndex];
          if (!row) return "";
          const chgColor = row.pct_chg >= 0 ? C.up : C.down;
          return [
            `<span style="color:${C.muted}">${row.date}</span>`,
            `开 ${row.open}  高 ${row.high}  低 ${row.low}  收 <b>${row.close}</b>`,
            `<span style="color:${chgColor}">${row.pct_chg >= 0 ? "+" : ""}${row.pct_chg}%</span>  换手 ${row.turnover_pct}%`,
            `<span style="color:${C.ma20}">${ma20Name} ${row.ma20}</span>  <span style="color:${C.ma60}">${ma60Name} ${row.ma60}</span>`,
          ].join("<br/>");
        },
      },
      legend: {
        top: 8,
        left: 12,
        itemWidth: 12,
        itemHeight: 2,
        icon: "rect",
        textStyle: { color: C.muted, fontSize: 10 },
        data: state.boll ? [ma20Name, ma60Name, "BOLL"] : [ma20Name, ma60Name],
      },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      grid: [
        { left: 12, right: 56, top: GRID_TOP, bottom: GRID_BOTTOM },
        { left: 12, right: 56, height: 64, bottom: 34 },
      ],
      xAxis: [
        {
          type: "category",
          data: dates,
          boundaryGap: true,
          axisLine: { lineStyle: { color: C.line } },
          axisTick: { show: false },
          axisLabel: { show: false },
          splitLine: { show: false },
        },
        {
          type: "category",
          gridIndex: 1,
          data: dates,
          axisLine: { lineStyle: { color: C.line } },
          axisTick: { show: false },
          axisLabel,
        },
      ],
      yAxis: [
        {
          type: "value",
          position: "right",
          min: yMin,
          max: yMax,
          splitNumber: 6,
          splitLine: { lineStyle: { color: C.line } },
          axisLine: { show: false },
          axisLabel,
        },
        {
          type: "value",
          gridIndex: 1,
          position: "right",
          splitNumber: 2,
          splitLine: { show: false },
          axisLabel: { show: false },
          axisLine: { show: false },
        },
      ],
      dataZoom: [
        { type: "inside", xAxisIndex: [0, 1], start: zoomStart, end: 100 },
        {
          type: "slider",
          xAxisIndex: [0, 1],
          bottom: 6,
          height: 14,
          start: zoomStart,
          end: 100,
          borderColor: C.line,
          backgroundColor: "transparent",
          fillerColor: "rgba(91,141,239,0.10)",
          dataBackground: { lineStyle: { color: C.line2 }, areaStyle: { color: C.line } },
          selectedDataBackground: { lineStyle: { color: C.faint }, areaStyle: { color: C.line2 } },
          handleStyle: { color: C.faint, borderColor: C.faint },
          moveHandleSize: 0,
          textStyle: { color: C.muted, fontSize: 10 },
        },
      ],
      series: [
        {
          name: kName,
          type: "candlestick",
          data: kline.map((d) => [d.open, d.close, d.low, d.high]),
          barMaxWidth: 9,
          itemStyle: { color: C.up, color0: C.down, borderColor: C.up, borderColor0: C.down, borderWidth: 1 },
          markLine: { symbol: "none", silent: true, data: marks },
        },
        { name: ma20Name, type: "line", data: kline.map((d) => d.ma20), showSymbol: false, itemStyle: { color: C.ma20 }, lineStyle: { color: C.ma20, width: 1 } },
        { name: ma60Name, type: "line", data: kline.map((d) => d.ma60), showSymbol: false, itemStyle: { color: C.ma60 }, lineStyle: { color: C.ma60, width: 1 } },
        ...bollSeries(kline),
        {
          name: "成交量",
          type: "bar",
          xAxisIndex: 1,
          yAxisIndex: 1,
          barMaxWidth: 9,
          data: kline.map((d) => ({ value: d.volume, itemStyle: { color: d.close >= d.open ? C.volUp : C.volDown } })),
        },
      ],
    },
    true
  );

  let currentSnap = tf.latest;
  function drawCyq(snap) {
    if (!snap) return;
    currentSnap = snap;
    $("hud-date").textContent = snap.date;
    $("hud-close").textContent = fx(snap.close);
    $("hud-profit").textContent = `${fx(snap.profit_ratio, 1)}%`;
    $("hud-avg").textContent = fx(snap.avg_cost);
    $("hud-peak").textContent = fx(snap.main_peak_price);
    $("hud-conc").textContent = `${fx(snap.concentration_90, 1)}%`;
    $("hud-trap").textContent = `${fx(snap.upper_trap_ratio, 1)}%`;
    $("hud-est-tag").classList.toggle("hidden", !tf.turnover_estimated);

    const bars = [];
    let maxPct = 0.5;
    for (let i = 0; i < priceGrid.length; i++) {
      const p = priceGrid[i];
      if (p < yMin || p > yMax) continue;
      const pct = snap.bins[i];
      if (pct > maxPct) maxPct = pct;
      const prev = i > 0 ? priceGrid[i - 1] : p - (priceGrid[1] - priceGrid[0]);
      const next = i < priceGrid.length - 1 ? priceGrid[i + 1] : p + (priceGrid[i] - priceGrid[i - 1]);
      bars.push({ value: [pct, p, prev, next], itemStyle: { color: p <= snap.close ? C.profitBar : C.trapBar } });
    }

    const inView = (p) => num(p) && p >= yMin && p <= yMax;
    const cyqMarks = [
      [snap.close, { color: C.text, width: 1 }, levelLabel(fx(snap.close), C.text, "insideEndTop")],
      [snap.avg_cost, { color: C.muted, type: [4, 3], width: 1 }, levelLabel(`均 ${fx(snap.avg_cost)}`, C.text2, "insideEndBottom")],
      [userCost, { color: C.accent, width: 1 }, levelLabel(`成本 ${fx(userCost)}`, C.accent, "insideStartTop")],
    ]
      .filter(([p]) => inView(p))
      .map(([p, lineStyle, label]) => ({ yAxis: p, lineStyle, label }));

    state.cyqChart.setOption(
      {
        animation: false,
        backgroundColor: "transparent",
        textStyle: { fontFamily: C.fontNum },
        title: {
          text: `筹码 · ${TF_LABEL[tf.key] || tf.label}`,
          subtext: `获利 ${fx(snap.profit_ratio, 1)}%   套牢 ${fx(100 - snap.profit_ratio, 1)}%`,
          left: 12,
          top: 2,
          itemGap: 2,
          textStyle: { color: C.text2, fontSize: 11, fontWeight: 500, fontFamily: "inherit" },
          subtextStyle: { color: C.muted, fontSize: 10, fontFamily: C.fontNum },
        },
        grid: { left: 8, right: 12, top: GRID_TOP, bottom: GRID_BOTTOM },
        tooltip: {
          ...tooltipBase,
          trigger: "item",
          formatter: (p) => {
            if (!p || !Array.isArray(p.value)) return "";
            const [pct, price] = p.value;
            return `${Number(price).toFixed(2)}  <b>${Number(pct).toFixed(2)}%</b>  <span style="color:${C.muted}">${price <= snap.close ? "获利" : "套牢"}</span>`;
          },
        },
        xAxis: {
          type: "value",
          min: 0,
          max: Number((maxPct * 1.12).toFixed(2)),
          inverse: false,
          splitNumber: 2,
          splitLine: { show: false },
          axisLine: { show: false },
          axisTick: { show: false },
          axisLabel: { show: false },
        },
        yAxis: {
          type: "value",
          min: yMin,
          max: yMax,
          splitNumber: 6,
          splitLine: { lineStyle: { color: C.line } },
          axisLine: { show: false },
          axisLabel: { show: false },
        },
        series: [
          {
            name: "筹码",
            type: "custom",
            clip: true,
            renderItem: (params, api) => {
              const pct = api.value(0);
              const price = api.value(1);
              const start = api.coord([0, price]);
              const end = api.coord([pct, price]);
              const yTop = api.coord([0, (price + api.value(3)) / 2])[1];
              const yBot = api.coord([0, (price + api.value(2)) / 2])[1];
              const rawH = Math.abs(yBot - yTop);
              const h = Math.max(1, rawH - 0.5);
              return {
                type: "rect",
                shape: { x: start[0], y: Math.min(yTop, yBot) + (rawH - h) / 2, width: Math.max(0, end[0] - start[0]), height: h },
                style: api.style(),
              };
            },
            data: bars,
            markLine: { symbol: "none", silent: true, data: cyqMarks },
          },
        ],
      },
      true
    );
  }

  drawCyq(tf.latest);

  state.klineChart.off("updateAxisPointer");
  state.klineChart.on("updateAxisPointer", (evt) => {
    const x = (evt.axesInfo || []).find((a) => a.axisDim === "x");
    if (!x || typeof x.value !== "number" || !dates[x.value]) return;
    const snap = snapByDate.get(dates[x.value]);
    if (snap) drawCyq(snap);
  });
  state.klineChart.getZr().off("globalout");
  state.klineChart.getZr().on("globalout", () => drawCyq(tf.latest));

  // Auto-scale price axis to the visible window; keep chip chart on the same scale.
  state.klineChart.off("datazoom");
  state.klineChart.on("datazoom", () => {
    const dz = state.klineChart.getOption().dataZoom[0];
    const i0 = num(dz.startValue) ? dz.startValue : Math.floor((dz.start / 100) * (kline.length - 1));
    const i1 = num(dz.endValue) ? dz.endValue : Math.ceil((dz.end / 100) * (kline.length - 1));
    computeY(i0, i1);
    state.klineChart.setOption({
      yAxis: [{ min: yMin, max: yMax }, {}],
      series: [{ name: kName, markLine: { data: buildMarks() } }],
    });
    drawCyq(currentSnap);
  });
}

/* ---------------- Render all ---------------- */

function renderAnalysis(data) {
  state.analysis = data;
  resetSubsIfStale();
  resetValIfStale();
  localStorage.setItem("cyq_last_ticker", data.code);
  document.title = `${data.name} ${data.code} · CYQ Terminal`;
  renderMarket(data.market_weather);
  renderSide(data);
  renderSignals(data);
  renderEvents(data);
  renderCharts();
  renderWatchlist();
  $("ai-content").classList.add("hidden");
  $("ai-disclaimer").classList.add("hidden");
  $("ai-model-tag").textContent = data.llm_configured ? "未运行" : "未运行 · 需在设置中配置 API";
  if (document.querySelector('#detail-tabs .tab.active[data-pane="subs"]')) loadSubs();
  if (document.querySelector('#detail-tabs .tab.active[data-pane="val"]')) {
    loadValuation();
  } else if (val.data) {
    renderValuation(); // keep the chip ladder in sync if analysis was refreshed
  }
}

function renderWatchlist() {
  const current = state.analysis ? state.analysis.code : "";
  $("watchlist").innerHTML = wl.list
    .slice(0, 6)
    .map(({ code, name }) => `<button class="wl-item ${code === current ? "active" : ""}" data-ticker="${code}" title="${code}">${esc(name || code)}</button>`)
    .join("");
  $("wl-star").classList.toggle("hidden", !current || !wlCodeOk(current) || wl.list.some((w) => w.code === current));
}

/* ---------------- API ---------------- */

// Holding cost is remembered per stock so switching tickers never carries
// one stock's cost onto another.
const costKey = (code) => `cyq_cost_${code}`;
let costEdited = false;

function selectTicker(code) {
  if (state.view !== "stock") setView("stock");
  $("ticker-input").value = code;
  $("cost-input").value = localStorage.getItem(costKey(code)) || "";
  costEdited = false;
  loadAnalysis();
}

let reqSeq = 0;
let inflight = null;

async function loadAnalysis() {
  clearError();
  const ticker = $("ticker-input").value.trim();
  if (!ticker) return;

  // Typed a different stock without touching the cost field: don't reuse the old cost.
  const current = state.analysis ? state.analysis.code : null;
  if (!costEdited && current && ticker !== current) {
    $("cost-input").value = /^\d{6}$/.test(ticker) ? localStorage.getItem(costKey(ticker)) || "" : "";
  }

  const asOf = $("date-input").value.trim();
  const cost = Number($("cost-input").value);
  const params = new URLSearchParams({ ticker, holding_status: cost > 0 ? "holding" : "watching" });
  if (asOf) params.set("as_of_date", asOf);
  if (cost > 0) params.set("user_cost", String(cost));

  // Only the latest request may render; older ones are aborted and ignored.
  const seq = ++reqSeq;
  if (inflight) inflight.abort();
  inflight = new AbortController();
  setProgress(true);
  try {
    const resp = await fetch(`/api/analyze?${params}`, { signal: inflight.signal });
    const body = await resp.json();
    if (seq !== reqSeq) return;
    if (!resp.ok) throw new Error(body.detail || "请求失败");
    if (cost > 0) localStorage.setItem(costKey(body.code), String(cost));
    else if (costEdited) localStorage.removeItem(costKey(body.code));
    costEdited = false;
    renderAnalysis(body);
  } catch (err) {
    if (seq !== reqSeq || err.name === "AbortError") return;
    showError(err.message);
  } finally {
    if (seq === reqSeq) {
      setProgress(false);
      inflight = null;
    }
  }
}

async function runAiDiagnosis() {
  if (!state.analysis) return;
  switchTab("ai");
  clearError();
  $("ai-loading").classList.remove("hidden");
  $("ai-content").classList.add("hidden");
  $("ai-run-btn").disabled = true;
  $("ai-btn").disabled = true;

  const cfg = getSavedLlmConfig();
  const cost = Number($("cost-input").value);
  try {
    const resp = await fetch("/api/diagnose", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ticker: state.analysis.code,
        as_of_date: $("date-input").value.trim() || null,
        holding_status: cost > 0 ? "holding" : "watching",
        user_cost: cost > 0 ? cost : null,
        llm_base_url: cfg.baseUrl || null,
        llm_model: cfg.model || null,
        llm_api_key: cfg.apiKey || null,
      }),
    });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || "AI 诊断失败");
    $("ai-model-tag").textContent = body.model;
    // Backend tags numbers it could not find in the fact pack with [未核验].
    const marked = (s) => esc(clean(s)).replace(/\[未核验\]/g, '<span class="unverified" title="事实包中找不到这个数字">未核验</span>');
    $("ai-risks").innerHTML = body.red_team_risks.map((r) => `<li>${marked(r)}</li>`).join("");
    $("ai-chip").innerHTML = marked(body.chip_interpretation);
    $("ai-val").innerHTML = marked(body.valuation_interpretation || "");
    $("ai-val-block").classList.toggle("hidden", !body.valuation_interpretation);
    $("ai-invalidation").innerHTML = marked(body.invalidation_rule);
    $("ai-action").innerHTML = marked(body.action_plan).replace(/\n/g, "<br/>");
    $("ai-disclaimer").textContent = body.disclaimer;
    $("ai-content").classList.remove("hidden");
    $("ai-disclaimer").classList.remove("hidden");
  } catch (err) {
    showError(err.message);
  } finally {
    $("ai-loading").classList.add("hidden");
    $("ai-run-btn").disabled = false;
    $("ai-btn").disabled = false;
  }
}

/* ---------------- Paper journal ---------------- */

async function loadJournal() {
  try {
    const resp = await fetch("/api/journal");
    if (resp.ok) renderJournal(await resp.json());
  } catch (_) {}
}

// Plan at entry is kept per journal id in localStorage so discipline can be judged later.
const planKey = (id) => `cyq_plan_${id}`;
const getPlan = (id) => {
  try {
    return JSON.parse(localStorage.getItem(planKey(id)) || "null");
  } catch (_) {
    return null;
  }
};

// Entry plan: stored by the server since Batch 8; localStorage only for trades logged before that.
function journalPlan(r) {
  if ([r.stop_price, r.cap_pct, r.risk_reward_ratio, r.stop_dist_pct].some(num)) {
    return {
      server: true,
      stop: r.stop_price,
      stopDistPct: r.stop_dist_pct,
      target1: r.target_1,
      rr: r.risk_reward_ratio,
      capPct: r.cap_pct,
      weightPct: r.weight_pct,
      acute: !!r.acute_crash_day,
      structure: r.structure_label,
    };
  }
  const p = getPlan(r.id);
  if (!p) return null;
  return { ...p, weightPct: p.equity > 0 ? (r.amount_yuan / p.equity) * 100 : null };
}

// Objective rule checks against the system's own numbers at entry.
function journalDiscipline(r) {
  const plan = journalPlan(r);
  const v = [];
  if (r.overall_light === "red") v.push("红灯入场");
  if (plan) {
    if (plan.acute) v.push("急跌日入场");
    if (num(plan.weightPct) && num(plan.capPct) && plan.weightPct > plan.capPct + 0.05) {
      v.push(`超仓位上限 ${plan.weightPct.toFixed(1)}%>${fx(plan.capPct, 1)}%`);
    }
    if (num(plan.rr) && plan.rr < 1) v.push(`盈亏比 ${fx(plan.rr)}`);
  }
  const group = v.length ? "bad" : plan ? "ok" : "unknown";
  const dist = plan && num(plan.stopDistPct) && plan.stopDistPct > 0 ? plan.stopDistPct : null;
  const R = dist && num(r.return_pct) ? r.return_pct / dist : null;
  // Server checks every bar's low since T+1 (gap-downs fill at the open); old local plans only have the close.
  const stopHit = r.stop_hit_date ? true : !!(plan && !plan.server && num(plan.stop) && num(r.latest_price) && r.latest_price <= plan.stop);
  // Result had the stop been executed as planned.
  const planRet = r.stop_hit_date && num(r.exit_if_stopped_pct) ? r.exit_if_stopped_pct : r.return_pct;
  const planR = dist && num(planRet) ? planRet / dist : null;
  return { plan, v, group, R, stopHit, planRet, planR };
}

const JOURNAL_GROUPS = [
  ["ok", "守纪律", "入场时非红灯、非急跌日、未超仓位上限、盈亏比 ≥ 1"],
  ["bad", "违规", "红灯 / 急跌日 / 超上限 / 盈亏比 < 1 任一成立"],
  ["unknown", "无计划记录", "本功能上线前记录的单子，入场时没有保存止损与上限"],
];

const signedYuan = (v) => `${v >= 0 ? "+" : ""}${Math.round(v).toLocaleString("en-US")}`;
const fmtR = (v) => (num(v) ? `${v >= 0 ? "+" : ""}${v.toFixed(2)}R` : "—");

function journalStats(list) {
  // A trade has a result only once a later close exists.
  const settled = list.filter((x) => num(x.r.return_pct) && x.r.latest_date && x.r.latest_date > x.r.entry_date);
  const n = settled.length;
  if (!n) return null;
  const wins = settled.filter((x) => x.r.return_pct > 0).length;
  const Rs = settled.filter((x) => num(x.d.R)).map((x) => x.d.R);
  const pRs = settled.filter((x) => num(x.d.planR)).map((x) => x.d.planR);
  return {
    n,
    win: (wins / n) * 100,
    avg: settled.reduce((a, x) => a + x.r.return_pct, 0) / n,
    avgR: Rs.length ? Rs.reduce((a, b) => a + b, 0) / Rs.length : null,
    avgPlanR: pRs.length ? pRs.reduce((a, b) => a + b, 0) / pRs.length : null,
    stopped: settled.filter((x) => x.d.stopHit).length,
    pnl: settled.reduce((a, x) => a + (x.r.pnl_yuan || 0), 0),
    worst: Math.min(...settled.map((x) => x.r.return_pct)),
  };
}

function renderJournal(rows) {
  $("journal-count").textContent = rows.length;
  const enriched = rows.map((r) => ({ r, d: journalDiscipline(r) }));

  const statRows = JOURNAL_GROUPS.map(([key, label, tip]) => {
    const s = journalStats(enriched.filter((x) => x.d.group === key));
    if (!s) return "";
    return `<tr title="${esc(tip)}"><td>${label}</td><td class="num">${s.n}</td><td class="num">${s.win.toFixed(0)}%</td>
      <td class="num ${dirCls(s.avg)}">${sgn(s.avg)}</td><td class="num">${fmtR(s.avgR)}</td><td class="num">${fmtR(s.avgPlanR)}</td><td class="num">${s.stopped}</td>
      <td class="num ${dirCls(s.worst)}">${sgn(s.worst)}</td><td class="num ${dirCls(s.pnl)}">${signedYuan(s.pnl)}</td></tr>`;
  }).join("");
  const all = journalStats(enriched);
  const vCount = {};
  enriched.forEach((x) =>
    x.d.v.forEach((t) => {
      const k = t.split(" ")[0];
      vCount[k] = (vCount[k] || 0) + 1;
    })
  );
  const foot = [];
  if (Object.keys(vCount).length) foot.push(`违规分布：${Object.entries(vCount).map(([k, n]) => `${esc(k)} ${n}`).join(" · ")}。`);
  foot.push("R = 至今收益 / 入场时止损距离（含滑点），−1R 即一笔完整止损。“触及止损”按入场次日起每日最低价判断，跳空低开按开盘价成交；“按止损执行 R”与“平均 R”的差距就是没执行止损的代价（或运气）。");
  if (all && all.n < 20) foot.push(`已结算 ${all.n} 笔，少于 20 笔时组间差异主要是运气。`);
  $("journal-summary").innerHTML = all
    ? `<table class="jr-stats"><thead><tr><th></th><th class="num">笔数</th><th class="num">胜率</th><th class="num">平均收益</th><th class="num">平均 R</th><th class="num" title="触及止损的单子按止损成交计（跳空按开盘价）">按止损执行 R</th><th class="num">触及止损</th><th class="num">最差</th><th class="num">合计盈亏</th></tr></thead>
        <tbody>${statRows}</tbody></table><div class="fineprint">${foot.join(" ")}</div>`
    : "";

  const dash = '<span class="muted">—</span>';
  $("journal-tbody").innerHTML = rows.length
    ? enriched
        .map(({ r, d }) => {
          const p = d.plan;
          const planTxt = p ? `${num(p.stop) ? fx(p.stop) : "—"}<small>${num(p.rr) ? ` R:R ${fx(p.rr)}` : ""}</small>` : dash;
          const tags = d.v.length
            ? d.v.map((t) => `<span class="tag tag-warn">${esc(t)}</span>`).join("")
            : d.group === "ok"
              ? '<span class="tag tag-pos">守纪律</span>'
              : '<span class="muted">无计划</span>';
          return `<tr>
          <td class="mono td-dim">${esc(r.entry_date)}</td>
          <td>${esc(r.name)} <span class="mono muted">${esc(r.code)}</span></td>
          <td class="num">${fx(r.entry_price)}</td>
          <td class="num">${num(r.amount_yuan) ? `${(r.amount_yuan / 1e4).toFixed(1)}万` : "—"}</td>
          <td class="num mono">${planTxt}</td>
          <td><div class="tags">${tags}${
            d.stopHit
              ? `<span class="tag tag-risk" title="${r.stop_hit_date ? `按止损成交 ${sgn(r.exit_if_stopped_pct)}` : "按最新收盘价判断"}">${r.stop_hit_date ? `${esc(r.stop_hit_date.slice(5))} 触及止损` : "已破止损"}</span>`
              : ""
          }</div></td>
          <td class="num ${dirCls(r.return_5d_pct)}">${num(r.return_5d_pct) ? sgn(r.return_5d_pct) : dash}</td>
          <td class="num ${dirCls(r.return_15d_pct)}">${num(r.return_15d_pct) ? sgn(r.return_15d_pct) : dash}</td>
          <td class="num mono">${num(r.mae_pct) ? `<span class="down">${sgn(r.mae_pct)}</span> / <span class="up">${sgn(r.mfe_pct)}</span>` : dash}</td>
          <td class="num ${dirCls(r.return_pct)}">${sgn(r.return_pct)}</td>
          <td class="num ${dirCls(d.R)}">${fmtR(d.R)}${r.stop_hit_date && num(d.planR) ? `<small title="按止损执行">计划 ${fmtR(d.planR)}</small>` : ""}</td>
          <td class="num ${dirCls(r.pnl_yuan)}">${num(r.pnl_yuan) ? signedYuan(r.pnl_yuan) : "—"}</td>
          <td class="num"><button class="del-btn" data-del-id="${r.id}" title="删除" aria-label="删除">×</button></td>
        </tr>`;
        })
        .join("")
    : `<tr><td colspan="13" class="empty">暂无模拟单。在右侧点击「记录模拟单」，会同时保存入场时的止损、盈亏比与仓位上限，用于纪律复盘。</td></tr>`;
}

async function logPaperTrade() {
  if (!state.analysis) return;
  const a = state.analysis;
  const ps = a.risk.position_sizing;
  const lv = computeLevels(a);
  const equity = getEquity();
  const price = a.quote.price;
  const capPct = ps ? ps.max_position_pct : null;
  const stopDistPct = ps && num(ps.effective_risk_dist_pct) ? ps.effective_risk_dist_pct : num(lv.down) ? lv.down * 100 : null;
  // Amount: what was typed, else the cap-sized position (at least one lot), else 100k.
  let amount = Number($("paper-amt").value) * 1e4;
  if (!(amount > 0)) {
    const p =
      equity && ps
        ? lotPlan({ price, minLot: ps.min_lot_shares || 100, step: ps.lot_step_shares || 100, capPct, riskPct: stopDistPct, equity })
        : null;
    amount = p ? (p.maxShares > 0 ? p.maxShares * price : p.lotCost) : 100000;
  }
  const stop = num(lv.stop) ? lv.stop : null;
  const target1 = lv.targets[0] ? lv.targets[0].price : null;
  const rr = num(lv.rr) ? lv.rr : null;
  const acute = !!(ps && (ps.is_acute_crash_day || ps.max_position_pct <= 0));
  const structure = clean(a.risk.pullback_vs_breakdown.verdict_label);
  const weightPct = equity ? Math.round((amount / equity) * 10000) / 100 : null;
  try {
    const resp = await fetch("/api/journal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        code: a.code,
        name: a.name,
        entry_date: a.as_of_date,
        entry_price: price,
        amount_yuan: Math.round(amount),
        market_regime: a.market_weather.regime,
        overall_light: a.risk.overall_light,
        note: "模拟单",
        stop_price: stop,
        stop_dist_pct: stopDistPct,
        target_1: target1,
        risk_reward_ratio: rr,
        cap_pct: capPct,
        weight_pct: weightPct,
        acute_crash_day: acute,
        structure_label: structure || null,
      }),
    });
    if (!resp.ok) throw new Error("记录模拟单失败");
    await resp.json();
    $("paper-amt").value = "";
    await loadJournal();
    switchTab("journal");
  } catch (err) {
    showError(err.message);
  }
}

/* ---------------- Search & settings ---------------- */

function setupSearch() {
  const input = $("ticker-input");
  const dd = $("search-dropdown");
  input.addEventListener("input", () => {
    clearTimeout(state.searchTimer);
    const q = input.value.trim();
    if (!q || /^\d{6}$/.test(q)) {
      dd.classList.add("hidden");
      return;
    }
    state.searchTimer = setTimeout(async () => {
      try {
        const items = await (await fetch(`/api/search?q=${encodeURIComponent(q)}`)).json();
        if (!items.length) return dd.classList.add("hidden");
        dd.innerHTML = items
          .map((it) => `<div class="dropdown-item" data-code="${esc(it.code)}"><span>${esc(it.name)}</span><span class="mono muted">${esc(it.code)} ${esc(it.market)}</span></div>`)
          .join("");
        dd.classList.remove("hidden");
      } catch (_) {}
    }, 220);
  });
  dd.addEventListener("click", (e) => {
    const row = e.target.closest(".dropdown-item");
    if (!row) return;
    dd.classList.add("hidden");
    selectTicker(row.dataset.code);
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search")) dd.classList.add("hidden");
  });
}

function getSavedLlmConfig() {
  try {
    return JSON.parse(localStorage.getItem("renovate_llm_cfg") || "{}");
  } catch {
    return {};
  }
}

function setupSettings() {
  const modal = $("settings-modal");
  const open = () => {
    const cfg = getSavedLlmConfig();
    $("cfg-base-url").value = cfg.baseUrl || "";
    $("cfg-model").value = cfg.model || "";
    $("cfg-api-key").value = cfg.apiKey || "";
    modal.classList.remove("hidden");
  };
  const close = () => modal.classList.add("hidden");
  $("settings-btn").addEventListener("click", open);
  $("close-modal-btn").addEventListener("click", close);
  $("modal-backdrop").addEventListener("click", close);
  document.addEventListener("keydown", (e) => e.key === "Escape" && close());
  document.querySelectorAll("[data-api-preset]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const p = API_PRESETS[btn.dataset.apiPreset];
      $("cfg-base-url").value = p.baseUrl;
      $("cfg-model").value = p.model;
    })
  );
  $("save-settings-btn").addEventListener("click", () => {
    localStorage.setItem(
      "renovate_llm_cfg",
      JSON.stringify({ baseUrl: $("cfg-base-url").value.trim(), model: $("cfg-model").value.trim(), apiKey: $("cfg-api-key").value.trim() })
    );
    close();
  });
  $("clear-settings-btn").addEventListener("click", () => {
    localStorage.removeItem("renovate_llm_cfg");
    $("cfg-api-key").value = "";
    close();
  });
}

/* ---------------- Fund-flow radar ---------------- */

const radar = { core: null, spec: null, universe: "csi300", sort: "net_inflow_5d", pane: "core", seq: 0 };

const yi = (v, d = 2) => (num(v) ? `${v > 0 ? "+" : ""}${v.toFixed(d)}` : "—");

function setView(view) {
  state.view = view;
  document.querySelectorAll("#view-tabs .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $("workspace").classList.toggle("hidden", view !== "stock");
  $("radar-view").classList.toggle("hidden", view !== "radar");
  $("pf-view").classList.toggle("hidden", view !== "pf");
  $("wl-view").classList.toggle("hidden", view !== "wl");
  const url = new URL(location.href);
  if (view === "stock") url.searchParams.delete("v");
  else url.searchParams.set("v", view);
  history.replaceState(null, "", url);
  if (view === "wl") {
    renderWlScan();
    if (!wl.data && !wl.loading && wl.list.length) {
      loadWlSnapshot().then((ok) => {
        const have = ok && wl.data && wl.list.every((w) => wl.data.items.some((x) => x.code === w.code));
        if (!have && !wl.loading) loadWatchlistScan();
        else renderWlScan();
      });
    }
    refreshWlStatus();
    clearInterval(wl.statusTimer);
    wl.statusTimer = setInterval(() => state.view === "wl" && refreshWlStatus(), 30000);
  }
  if (view === "pf") {
    renderPortfolio();
    if (!pf.data && pf.holdings.length) loadPortfolio();
  }
  if (view === "radar") {
    if (radar.pane === "core" && !radar.core) loadRadarCore();
    if (radar.pane === "spec" && !radar.spec) loadRadarSpec();
  } else {
    // Charts were laid out while hidden; size them to the visible container.
    state.klineChart && state.klineChart.resize();
    state.cyqChart && state.cyqChart.resize();
  }
}

/* ---------------- Watchlist scan (list stays in the browser) ---------------- */

const WL_KEY = "cyq_watchlist";
const WL_MAX = 30;
const wl = {
  list: (() => {
    try {
      const v = JSON.parse(localStorage.getItem(WL_KEY) || "null");
      if (Array.isArray(v)) return v.filter((x) => x && /^\d{6}$/.test(x.code)).slice(0, WL_MAX);
    } catch (_) {
      /* fall through to defaults */
    }
    return WATCHLIST.map(([code, name]) => ({ code, name }));
  })(),
  data: null,
  loading: false,
  error: null,
  ctrl: null,
  started: 0,
  timer: null,
  sort: { key: null, dir: 1 },
  diff: null, // server day-over-day comparison for the snapshot on screen
  summary: null,
  cfg: null, // server watchlist config + scheduler status
  synced: false,
  statusTimer: null,
};
// Codes are saved by the local server (needed for the after-close scan); names are cached here.
// Same code ranges the server accepts: SH/SZ/BJ stocks and on-exchange ETFs.
const wlCodeOk = (c) => /^(60|68|00|30|8|4|92|51|56|58|15|16)\d+$/.test(c) && c.length === 6;
let wlPutTimer = null;
const saveWl = () => {
  localStorage.setItem(WL_KEY, JSON.stringify(wl.list));
  if (!wl.synced) return;
  clearTimeout(wlPutTimer);
  wlPutTimer = setTimeout(() => putWatchlist({ codes: wl.list.map((w) => w.code) }), 400);
};

async function putWatchlist(body) {
  try {
    const resp = await fetch("/api/watchlist", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await resp.json();
    if (!resp.ok) {
      // Keep the page on the server's list so the two never drift apart.
      if (body.codes && wl.cfg) {
        const names = Object.fromEntries(wl.list.map((w) => [w.code, w.name]));
        wl.list = wl.cfg.codes.map((code) => ({ code, name: names[code] || "" }));
        localStorage.setItem(WL_KEY, JSON.stringify(wl.list));
        renderWatchlist();
        renderWlScan();
      }
      throw new Error(typeof data.detail === "string" ? data.detail : "保存自选失败");
    }
    wl.cfg = data;
    renderWlSchedule();
    return true;
  } catch (err) {
    showError(err.message);
    return false;
  }
}

// Server list wins; a browser-only list from before is uploaded once.
async function syncWatchlist() {
  try {
    const resp = await fetch("/api/watchlist");
    if (!resp.ok) return;
    const cfg = await resp.json();
    wl.cfg = cfg;
    wl.synced = true;
    if (!cfg.codes.length && wl.list.length) {
      wl.list = wl.list.filter((w) => wlCodeOk(w.code));
      localStorage.setItem(WL_KEY, JSON.stringify(wl.list));
      if (wl.list.length) await putWatchlist({ codes: wl.list.map((w) => w.code) });
    } else if (cfg.codes.length) {
      const names = {};
      wl.list.forEach((w) => (names[w.code] = w.name));
      wl.list = cfg.codes.map((code) => ({ code, name: names[code] || "" }));
      localStorage.setItem(WL_KEY, JSON.stringify(wl.list));
    }
    renderWatchlist();
    renderWlSchedule();
    if (state.view === "wl") renderWlScan();
  } catch (_) {
    /* offline: keep the local list */
  }
}

// Latest saved snapshot opens instantly; it also carries the comparison with the previous trading day.
async function loadWlSnapshot() {
  try {
    const resp = await fetch("/api/watchlist/snapshots/latest");
    if (!resp.ok) return false;
    const d = await resp.json();
    if (d.scheduler && wl.cfg) wl.cfg.scheduler = d.scheduler;
    if (!d.has_snapshot || !d.snapshot) return false;
    if (wl.data && wl.data.as_of_date > d.snapshot.as_of_date) return false;
    wl.data = { ...d.snapshot, snapshot_created_at: d.snapshot_created_at, snapshot_source: d.snapshot_source };
    fillWlNames(d.snapshot.items);
    wl.diff = d.diff && d.diff.has_previous ? d.diff : null;
    wl.summary = d.diff ? d.diff.summary_lines : null;
    return true;
  } catch (_) {
    return false;
  }
}

// Names come from scan results; the server stores codes only.
function fillWlNames(items) {
  let named = false;
  (items || []).forEach((x) => {
    const e = wl.list.find((w) => w.code === x.code);
    if (e && x.name && x.name !== x.code && e.name !== x.name) {
      e.name = x.name;
      named = true;
    }
  });
  if (named) {
    localStorage.setItem(WL_KEY, JSON.stringify(wl.list));
    renderWatchlist();
  }
}

const SRC_LABEL = { scheduled: "盘后自动", scheduled_retry: "盘后自动", manual_trigger: "手动", manual_scan: "手动", api_scan: "手动" };

function renderWlSchedule() {
  const cfg = wl.cfg;
  const box = $("wl-sched");
  if (!cfg) return box.classList.add("hidden");
  box.classList.remove("hidden");
  $("wl-sched-on").checked = !!cfg.schedule_enabled;
  if (document.activeElement !== $("wl-sched-time")) $("wl-sched-time").value = cfg.schedule_time || "15:30";
  const st = cfg.scheduler || {};
  const bits = [];
  if (st.is_running) bits.push("后台扫描中…");
  else if (st.last_run_at) {
    const fail = st.last_run_failed ? ` · ${st.last_run_failed} 只失败` : "";
    bits.push(`上次 ${esc(st.last_run_at.slice(5, 16))}${st.last_run_duration_sec ? ` · ${Math.round(st.last_run_duration_sec)}s` : ""}${fail}`);
  }
  if (cfg.schedule_enabled && st.next_run_at) bits.push(`下次 ${esc(st.next_run_at.slice(5))}`);
  $("wl-sched-status").innerHTML = bits.join(" · ");
  $("wl-sched-status").title = "时间均为北京时间";
}

async function refreshWlStatus() {
  try {
    const resp = await fetch("/api/watchlist/schedule/status");
    if (!resp.ok) return;
    const st = await resp.json();
    const was = wl.cfg && wl.cfg.scheduler && wl.cfg.scheduler.is_running;
    if (wl.cfg) wl.cfg.scheduler = st;
    renderWlSchedule();
    // A background run just finished: show its snapshot.
    if (was && !st.is_running && (await loadWlSnapshot())) renderWlScan();
  } catch (_) {
    /* ignore */
  }
}

// Short labels for hard-warning codes. Market-wide ones are shown once in the banner, not per row.
const WARN_LABEL = {
  OVERHEAD_TRAP_WALL: "套牢墙",
  OVERHEAD_TRAP_MED: "上方套牢盘",
  CHIP_DISPERSED: "筹码发散",
  CHIP_MIGRATION_TOP: "筹码高位派发",
  CHIP_MIGRATION_NEUTRAL: "筹码迁移未定",
  LONG_TERM_DISTRIBUTION: "3 年派发",
  CHASING_RISK_HIGH: "追高",
  CHASING_RISK_MED: "偏高",
  HEAVY_SELL_VOLUME: "放量下杀",
  VOLUME_NEUTRAL: "量能未确认",
  VOLATILITY_SPIKE: "下杀烈度",
  LOCKUP_HAZARD: "解禁",
  HOLDERS_SURGE: "户数激增",
  FUND_OUTFLOW: "主力流出",
};
const WARN_RED = new Set(["OVERHEAD_TRAP_WALL", "CHIP_MIGRATION_TOP", "LONG_TERM_DISTRIBUTION", "CHASING_RISK_HIGH", "HEAVY_SELL_VOLUME", "VOLATILITY_SPIKE", "HOLDERS_SURGE"]);
const MARKET_WARNS = new Set(["MARKET_BEAR_VETO"]);
const BIND_LABEL = { acute_crash: "急跌日", market_regime: "大盘", risk_budget: "止损距离" };
const PATTERN_LABEL = { pattern_a: "形态A", pattern_b: "形态B" };
const LIGHT_RANK = { red: 0, yellow: 1, green: 2 };
const LIGHT_CN = { red: "红", yellow: "黄", green: "绿" };

// Same exchange rules as the backend: STAR 200 + 1, BSE 100 + 1, others 100 / 100.
function lotRulesFor(code) {
  if (/^68[89]/.test(code)) return [200, 1];
  if (/^(8|4|92)/.test(code)) return [100, 1];
  return [100, 100];
}

function wlTick() {
  if (!wl.loading) return;
  const s = Math.round((Date.now() - wl.started) / 1000);
  $("wl-time").textContent = `扫描中 ${s}s${s >= 8 ? " · 当日首次扫描每只约 7 秒，之后当天秒开" : ""}`;
}

async function loadWatchlistScan() {
  const codes = wl.list.map((x) => x.code);
  if (wl.ctrl) wl.ctrl.abort();
  if (!codes.length) {
    Object.assign(wl, { data: null, loading: false, error: null, ctrl: null });
    return renderWlScan();
  }
  const ctrl = new AbortController();
  const timeout = setTimeout(() => ctrl.abort(), 360000);
  Object.assign(wl, { loading: true, error: null, ctrl, started: Date.now() });
  clearInterval(wl.timer);
  wl.timer = setInterval(wlTick, 1000);
  renderWlScan();
  wlTick();
  try {
    const resp = await fetch(`/api/watchlist-scan?codes=${codes.join(",")}`, { signal: ctrl.signal });
    const body = await resp.json();
    if (wl.ctrl !== ctrl) return;
    if (!resp.ok) throw new Error(typeof body.detail === "string" ? body.detail : "自选扫描失败");
    wl.data = body;
    wl.diff = null;
    wl.summary = null;
    fillWlNames(body.items);
    // A full, clean scan of the saved list is stored as today's snapshot; fetch it for the comparison.
    await loadWlSnapshot();
    refreshWlStatus();
  } catch (err) {
    if (wl.ctrl !== ctrl) return;
    wl.error = err.name === "AbortError" ? "扫描超时（6 分钟），请稍后重试或减少自选数量" : err.message;
  } finally {
    clearTimeout(timeout);
    if (wl.ctrl === ctrl) {
      clearInterval(wl.timer);
      wl.loading = false;
      wl.ctrl = null;
      renderWlScan();
    }
  }
}

function wlSortVal(x, key) {
  if (!x || !x.data_ok) return null;
  if (key === "light") return LIGHT_RANK[x.overall_light];
  if (key === "code") return x.code;
  return x[key];
}

function renderWlScan() {
  const d = wl.data;
  const byCode = {};
  (d ? d.items : []).forEach((x) => (byCode[x.code] = x));
  const chg = {};
  if (wl.diff) wl.diff.changes.forEach((c) => (chg[c.code] = c));
  const equity = getEquity();
  $("wl-run").disabled = wl.loading || !wl.list.length;
  if (!wl.loading) $("wl-time").textContent = d ? `截至 ${d.as_of_date}${d.snapshot_created_at ? ` · ${SRC_LABEL[d.snapshot_source] || "已保存"}扫描于 ${d.snapshot_created_at.slice(5, 16)}` : ""}` : "";
  $("wl-head").textContent = `自选 ${wl.list.length}/${WL_MAX}`;
  $("wl-lot-th").textContent = equity ? "1 手占比" : "1 手";

  document.querySelectorAll("#wl-view th[data-wsort]").forEach((th) => {
    th.classList.toggle("sorted", th.dataset.wsort === wl.sort.key);
    th.dataset.dir = th.dataset.wsort === wl.sort.key ? (wl.sort.dir > 0 ? "asc" : "desc") : "";
  });

  let entries = wl.list.map((w, idx) => ({ w, idx, x: byCode[w.code] }));
  if (wl.sort.key) {
    const k = wl.sort.key;
    entries = entries.slice().sort((a, b) => {
      const va = wlSortVal(a.x, k);
      const vb = wlSortVal(b.x, k);
      if (va === null || va === undefined) return vb === null || vb === undefined ? 0 : 1;
      if (vb === null || vb === undefined) return -1;
      return (va < vb ? -1 : va > vb ? 1 : 0) * wl.sort.dir;
    });
  }

  const tb = $("wl-tbody");
  if (!wl.list.length) {
    tb.innerHTML = '<tr class="r-empty"><td colspan="12">输入代码添加自选，或在个股页点顶栏的 + 加入当前标的。</td></tr>';
  } else {
    tb.innerHTML = entries
      .map(({ w, idx, x }) => {
        const nm = x && x.name && x.name !== x.code ? x.name : w.name || "";
        const etf = x && x.asset_type === "etf";
        const stk = `<td class="stk"><b>${esc(nm || w.code)}</b><span>${esc(w.code)}</span>${etf ? ' <span class="tag">ETF</span>' : ""}</td>`;
        const del = `<td class="num"><button class="btn btn-icon wl-del" title="移出自选" aria-label="移出自选">×</button></td>`;
        if (!x) {
          const msg = wl.loading ? "扫描中…" : d ? "尚未扫描，点「扫描」更新" : "";
          return `<tr data-code="${w.code}" data-idx="${idx}">${stk}<td colspan="10" class="muted">${msg}</td>${del}</tr>`;
        }
        if (!x.data_ok) {
          return `<tr data-code="${w.code}" data-idx="${idx}">${stk}<td colspan="10"><span class="warn">${esc(clean(x.error_reason || "数据获取失败"))}</span></td>${del}</tr>`;
        }
        const d2 = etf ? 3 : 2;
        const c = chg[x.code];
        const lightChg = c && c.light_change !== "unchanged" && c.prev_light;
        const newCodes = new Set(c ? c.new_warnings.map((w) => w.code) : []);
        // Prefer the server's severity/title; fall back to codes for older responses.
        const briefs = (x.hard_warnings && x.hard_warnings.length
          ? x.hard_warnings.filter((w) => w.severity !== "green")
          : (x.hard_warning_codes || []).map((c) => ({ code: c, severity: WARN_RED.has(c) ? "red" : "yellow", title: "" }))
        ).filter((w) => !MARKET_WARNS.has(w.code));
        const warns = briefs
          .map((w) => {
            const isNew = newCodes.has(w.code);
            const cls = w.severity === "red" ? "tag-risk" : "tag-warn";
            const tip = `${clean(w.title || w.code)}${isNew ? " · 较上一交易日新增" : ""}`;
            return `<span class="tag ${cls}${isNew ? " tag-new" : ""}" title="${esc(tip)}">${esc(WARN_LABEL[w.code] || w.code)}${isNew ? "<i>新</i>" : ""}</span>`;
          })
          .join("");
        const rrBad = num(x.risk_reward_ratio) && x.risk_reward_ratio < 1;
        let lot = '<span class="muted">—</span>';
        const [minLot, step] = x.min_lot_shares > 0 ? [x.min_lot_shares, x.lot_step_shares || x.min_lot_shares] : lotRulesFor(x.code);
        const lp = lotPlan({ price: x.price, minLot, step, capPct: x.max_position_pct, equity });
        if (lp) {
          lot = equity
            ? `<span class="${lp.overCap ? "bad" : ""}" title="${minLot} 股 ${fmtYuan(lp.lotCost)}${lp.overCap ? "，超过仓位上限" : `，上限内最多 ${lp.maxShares} 股`}">${lp.lotPct < 0.1 ? "<0.1" : fx(lp.lotPct, 1)}%</span>`
            : `<span title="${minLot} 股">${fmtYuan(lp.lotCost)}</span>`;
        }
        const patName = clean(x.historical_pattern_label || "").split(" · ")[0] || PATTERN_LABEL[x.historical_pattern_hit] || x.historical_pattern_hit;
        const pat = !x.historical_pattern_hit
          ? ""
          : x.historical_pattern_oos_confirmed === true
            ? `<span title="${esc(clean(x.historical_pattern_label || ""))} · 样本外已证实">${esc(patName)}</span>`
            : `<span class="muted" title="${esc(clean(x.historical_pattern_label || ""))} · 样本外未证实稳定超额，不作为买入依据">${esc(patName)} · 未验证</span>`;
        const fin = x.asset_type === "etf" || x.fin_red_flag_count === null || x.fin_red_flag_count === undefined
          ? '<span class="muted">—</span>'
          : x.fin_red_flag_count > 0
            ? `<span class="bad">${x.fin_red_flag_count}${c && c.fin_red_flag_increased ? `<small title="上一交易日 ${num(c.prev_fin_red_flag_count) ? c.prev_fin_red_flag_count : "—"}">新增</small>` : ""}</span>`
            : '<span class="muted">0</span>';
        return `<tr data-code="${w.code}" data-idx="${idx}">
          ${stk}
          <td class="num mono">${fx(x.price, d2)}<small class="${dirCls(x.change_pct)}">${sgn(x.change_pct, 2)}</small></td>
          <td><span class="sev sev-${esc(x.overall_light)}"></span>${esc(clean(x.structure_label))}${lightChg ? ` <span class="tag tag-new ${c.light_change === "worsened" ? "tag-risk" : "tag-pos"}" title="上一交易日 ${esc(wl.diff.prev_as_of_date)}">${LIGHT_CN[c.prev_light] || c.prev_light}→${LIGHT_CN[c.curr_light] || ""}</span>` : ""}${c && c.breached_prev_stop ? ` <span class="tag tag-risk tag-new" title="昨日止损 ${fx(c.prev_stop_price, d2)}">收盘跌破昨日止损</span>` : ""}</td>
          <td class="num mono">${num(x.stop_price) ? `${fx(x.stop_price, d2)}<small>−${fx(x.dist_to_stop_pct, 1)}%</small>` : "—"}</td>
          <td class="num mono">${num(x.target_1) ? `${fx(x.target_1, d2)}<small>+${fx(x.dist_to_target_pct, 1)}%</small>` : '<span class="muted" title="上方没有可用的筹码阻力位">—</span>'}</td>
          <td class="num mono ${rrBad ? "bad" : ""}">${fx(x.risk_reward_ratio)}</td>
          <td class="num mono" title="${num(x.effective_risk_dist_pct) ? `有效止损距离 ${fx(x.effective_risk_dist_pct, 2)}%（含滑点）` : ""}">${num(x.max_position_pct) ? `${fx(x.max_position_pct, 1)}%` : "—"}<small>${esc(BIND_LABEL[x.binding_constraint] || "")}</small></td>
          <td class="num mono">${lot}</td>
          <td><div class="tags">${warns}</div></td>
          <td>${pat}</td>
          <td class="num mono">${fin}</td>
          ${del}
        </tr>`;
      })
      .join("");
  }

  const banner = $("wl-banner");
  const bn = [];
  if (d && d.market_weather_label && d.market_weather_regime !== "bull") bn.push(`大盘：${esc(clean(d.market_weather_label))}，所有标的的仓位上限都不超过这一档。`);
  banner.innerHTML = bn.join("");
  banner.classList.toggle("hidden", !bn.length);

  const sum = $("wl-summary");
  const lines = wl.diff ? wl.summary || [] : [];
  sum.innerHTML = lines.length
    ? `<div class="wl-sum-h">较上一交易日 ${esc(wl.diff.prev_as_of_date)}</div><ul>${lines.map((l) => `<li>${esc(clean(l))}</li>`).join("")}</ul>`
    : "";
  sum.classList.toggle("hidden", !lines.length);

  const notes = [];
  if (wl.error) notes.push(`<span class="warn">${esc(wl.error)}</span>`);
  if (d) {
    if (d.upstream_failed) notes.push(`<span class="warn">行情源暂不可用：${esc(clean(d.upstream_error || ""))}</span>`);
    (d.warnings || []).filter((w) => !/extras_partial/.test(w)).forEach((w) => notes.push(`<span class="warn">${esc(clean(w))}</span>`));
    const partial = d.items.filter((x) => x.data_ok && x.extras_partial).length;
    if (partial && !(d.warnings || []).some((w) => /资金流|附加数据/.test(w))) notes.push(`<span class="warn">${partial} 只的附加数据不全（多为主力资金流接口断连），资金流相关警报本次未参与判定。</span>`);
    if (wl.list.some((w) => !byCode[w.code])) notes.unshift('<span class="warn">有新加入的自选尚未扫描，点「扫描」更新。</span>');
    notes.push(
      wl.diff
        ? `“新”标记与信号灯变化对比的是上一交易日 ${esc(wl.diff.prev_as_of_date)} 的扫描。`
        : "保存过两个交易日的完整扫描后，新出现的警报和信号灯变化会被标出。"
    );
    notes.push("止损与目标按筹码结构计算；仓位上限 = min(大盘档位, 单笔止损亏损 ≤ 1% 总资金)。点击行打开个股详情。");
    notes.push(esc(clean(d.disclaimer)));
  }
  $("wl-note").innerHTML = notes.join("<br/>");
}

function addToWatchlist(code, name = "") {
  if (!wlCodeOk(code)) return false;
  if (wl.list.find((w) => w.code === code)) return true;
  if (wl.list.length >= WL_MAX) {
    showError(`自选最多 ${WL_MAX} 只`);
    return false;
  }
  wl.list.push({ code, name });
  saveWl();
  renderWatchlist();
  return true;
}

function setupWatchlistScan() {
  $("wl-add").addEventListener("submit", (e) => {
    e.preventDefault();
    const raw = $("wl-add-code").value.trim();
    const codes = raw.split(/[\s,，;；]+/).filter(Boolean);
    const bad = codes.filter((c) => !wlCodeOk(c));
    if (!codes.length || bad.length) return showError(`请输入沪深北 A 股或场内 ETF 代码${bad.length ? `（无效：${bad.slice(0, 3).join("、")}）` : ""}`);
    clearError();
    codes.forEach((c) => addToWatchlist(c));
    $("wl-add-code").value = "";
    renderWlScan();
  });
  $("wl-run").addEventListener("click", loadWatchlistScan);
  $("wl-sched-on").addEventListener("change", (e) => putWatchlist({ codes: wl.list.map((w) => w.code), schedule_enabled: e.target.checked }));
  $("wl-sched-time").addEventListener("change", async (e) => {
    const ok = await putWatchlist({ codes: wl.list.map((w) => w.code), schedule_time: e.target.value });
    if (!ok) renderWlSchedule();
  });
  syncWatchlist();
  $("wl-tbody").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-code]");
    if (!tr) return;
    if (e.target.closest(".wl-del")) {
      const i = wl.list.findIndex((w) => w.code === tr.dataset.code);
      if (i >= 0) wl.list.splice(i, 1);
      saveWl();
      renderWatchlist();
      renderWlScan();
    } else {
      selectTicker(tr.dataset.code);
    }
  });
  document.querySelector("#wl-view thead").addEventListener("click", (e) => {
    const th = e.target.closest("th[data-wsort]");
    if (!th) return;
    const k = th.dataset.wsort;
    if (wl.sort.key !== k) wl.sort = { key: k, dir: 1 };
    else if (wl.sort.dir === 1) wl.sort.dir = -1;
    else wl.sort = { key: null, dir: 1 };
    renderWlScan();
  });
  $("wl-star").addEventListener("click", () => {
    const a = state.analysis;
    if (a && addToWatchlist(a.code, a.name)) renderWlScan();
  });
}

/* ---------------- Portfolio risk (holdings stay in the browser) ---------------- */

const PF_KEY = "cyq_portfolio";
const pf = {
  holdings: (() => {
    try {
      const v = JSON.parse(localStorage.getItem(PF_KEY) || "[]");
      return Array.isArray(v) ? v.filter((h) => /^\d{6}$/.test(h.code)) : [];
    } catch (_) {
      return [];
    }
  })(),
  data: null,
  loading: false,
  error: null,
  ctrl: null,
};
const savePf = () => localStorage.setItem(PF_KEY, JSON.stringify(pf.holdings));
const PF_BUDGET = 1; // % of account per independent bet, same as the per-trade risk budget

async function loadPortfolio() {
  const codes = pf.holdings.map((h) => h.code);
  if (pf.ctrl) pf.ctrl.abort();
  if (!codes.length) {
    Object.assign(pf, { data: null, loading: false, error: null, ctrl: null });
    return renderPortfolio();
  }
  const ctrl = new AbortController();
  Object.assign(pf, { loading: true, error: null, ctrl });
  renderPortfolio();
  try {
    const resp = await fetch(`/api/portfolio-risk?codes=${codes.join(",")}`, { signal: ctrl.signal });
    const body = await resp.json();
    if (pf.ctrl !== ctrl) return;
    if (!resp.ok) throw new Error(typeof body.detail === "string" ? body.detail : "组合体检失败");
    pf.data = body;
  } catch (err) {
    if (err.name === "AbortError" || pf.ctrl !== ctrl) return;
    pf.error = err.message;
  } finally {
    if (pf.ctrl === ctrl) {
      pf.loading = false;
      pf.ctrl = null;
      renderPortfolio();
    }
  }
}

function pfCompute() {
  const d = pf.data;
  const byCode = {};
  (d ? d.items : []).forEach((x) => (byCode[x.code] = x));
  const clusterOf = {};
  (d ? d.clusters : []).forEach((c, i) => c.members.forEach((m) => (clusterOf[m] = i)));
  const rows = pf.holdings.map((h) => {
    const x = byCode[h.code];
    const ok = x && x.data_ok && x.price > 0;
    const mv = ok ? h.shares * x.price : null;
    return {
      h,
      x,
      ok,
      mv,
      stopLoss: ok && num(x.effective_risk_dist_pct) ? (mv * x.effective_risk_dist_pct) / 100 : null,
      gapLoss: ok && num(x.gap_limit_down_loss_pct) ? (mv * x.gap_limit_down_loss_pct) / 100 : null,
      cluster: clusterOf[h.code],
    };
  });
  const sum = (k) => rows.reduce((s, r) => s + (num(r[k]) ? r[k] : 0), 0);
  const totalMv = sum("mv");
  const equity = getEquity();
  const base = equity || totalMv; // percentages are of the account when known, else of holdings
  const pct = (v) => (num(v) && base > 0 ? (v / base) * 100 : null);
  const clusters = (d ? d.clusters : []).map((c, i) => {
    const rs = rows.filter((r) => r.cluster === i);
    const mv = rs.reduce((s, r) => s + (r.mv || 0), 0);
    const loss = rs.reduce((s, r) => s + (r.stopLoss || 0), 0);
    return { c, i, mv, loss, wPct: pct(mv), lossPct: pct(loss) };
  });
  const ind = {};
  rows.forEach((r) => {
    if (!r.ok) return;
    const k = clean(r.x.industry_name) || "未知";
    ind[k] = (ind[k] || 0) + r.mv;
  });
  const industries = Object.entries(ind)
    .map(([name, mv]) => ({ name, mv, wPct: pct(mv) }))
    .sort((a, b) => b.mv - a.mv);
  return { rows, totalMv, totalStop: sum("stopLoss"), totalGap: sum("gapLoss"), equity, base, pct, clusters, industries };
}

function renderPortfolio() {
  const tb = $("pf-tbody");
  const d = pf.data;
  const m = pfCompute();
  const eqLabel = m.equity ? "总资金" : "持仓市值";
  $("pf-time").textContent = pf.loading ? "测算中…" : d ? `截至 ${d.as_of_date}` : "";
  $("pf-run").disabled = pf.loading || !pf.holdings.length;

  if (!pf.holdings.length) {
    tb.innerHTML = '<tr class="r-empty"><td colspan="11">输入代码和股数添加持仓。持仓只保存在本浏览器。</td></tr>';
  } else {
    tb.innerHTML = m.rows
      .map((r, idx) => {
        const x = r.x;
        const name = x ? `<b>${esc(x.name)}</b><span>${esc(r.h.code)}</span>` : `<b>${esc(r.h.code)}</b>`;
        const lossPct = m.pct(r.stopLoss);
        const over = m.equity && num(lossPct) && lossPct > PF_BUDGET;
        const err = x && !x.data_ok ? `<span class="warn">${esc(clean(x.error_reason || "数据获取失败"))}</span>` : "";
        return `<tr data-idx="${idx}">
          <td class="stk">${name}${x && x.asset_type === "etf" ? ' <span class="tag">ETF</span>' : ""}</td>
          <td class="muted">${x ? esc(clean(x.industry_name)) : ""}</td>
          <td class="num"><input class="input input-num mono pf-shares" type="number" min="1" step="1" value="${r.h.shares}" /></td>
          <td class="num mono">${r.ok ? fmtYuan(r.mv) : "—"}</td>
          <td class="num mono">${r.ok ? `${fx(m.pct(r.mv), 1)}%` : "—"}</td>
          <td class="num mono">${r.ok ? `${fx(x.stop_price, x.asset_type === "etf" ? 3 : 2)}<small> −${fx(x.effective_risk_dist_pct, 1)}%</small>` : err || "—"}</td>
          <td class="num mono ${over ? "bad" : ""}">${num(r.stopLoss) ? `${fmtYuan(r.stopLoss)}<small>${fx(lossPct, 2)}%</small>` : "—"}</td>
          <td class="num mono">${num(r.gapLoss) ? `${fmtYuan(r.gapLoss)}<small>−${fx(x.gap_limit_down_loss_pct, 0)}%</small>` : "—"}</td>
          <td>${r.ok ? `<span class="sev sev-${esc(x.overall_light)}"></span>${esc(clean(x.structure_label))}` : ""}</td>
          <td>${r.cluster !== undefined ? `<span class="tag tag-warn">簇 ${r.cluster + 1}</span>` : ""}</td>
          <td class="num"><button class="btn btn-icon pf-del" title="移除">×</button></td>
        </tr>`;
      })
      .join("");
  }

  const kpis = $("pf-kpis");
  if (d && m.totalMv > 0) {
    const worstCluster = m.clusters.reduce((a, c) => (!a || c.loss > a.loss ? c : a), null);
    const kpi = (k, v, sub, bad) =>
      `<div class="r-kpi"><span class="r-kpi-k">${k}</span><span class="r-kpi-v ${bad ? "bad" : ""}">${v}</span><span class="r-kpi-s">${sub}</span></div>`;
    kpis.innerHTML = [
      kpi("持仓市值", fmtYuan(m.totalMv), m.equity ? `占总资金 ${fx((m.totalMv / m.equity) * 100, 1)}%` : "未填总资金，以下比例按持仓市值计"),
      kpi("全部止损同时触发", `${fx(m.pct(m.totalStop), 2)}%<small>${eqLabel}</small>`, `${fmtYuan(m.totalStop)} · 含板块 P95 止损滑点`),
      kpi("全部一字跌停一日", `${fx(m.pct(m.totalGap), 2)}%<small>${eqLabel}</small>`, `${fmtYuan(m.totalGap)} · 按各板块跌停幅度`),
      worstCluster
        ? kpi(
            "最大相关簇止损亏损",
            `${fx(worstCluster.lossPct, 2)}%<small>${eqLabel}</small>`,
            `簇 ${worstCluster.i + 1} · ${worstCluster.c.members.length} 只按一笔计，预算 ${PF_BUDGET}%`,
            m.equity && worstCluster.lossPct > PF_BUDGET
          )
        : kpi("相关簇", "无", "没有 120 日相关 ≥ 0.70 的持仓组合"),
    ].join("");
    kpis.classList.remove("hidden");
  } else {
    kpis.classList.add("hidden");
  }

  const notes = [];
  if (pf.error) notes.push(`<span class="warn">${esc(pf.error)}</span>`);
  if (d) {
    if (d.upstream_failed) notes.push(`<span class="warn">行情源暂不可用：${esc(clean(d.upstream_error || ""))}</span>`);
    (d.warnings || []).forEach((w) => notes.push(`<span class="warn">${esc(clean(w))}</span>`));
    notes.push("止损亏损 = 市值 × 止损距离（含板块 P95 止损滑点），按现价到止损价计，不含已有浮盈浮亏。一字跌停 = 单日按板块跌停幅度全部跌停的压力测算，连续跌停会更多。");
    notes.push(esc(clean(d.disclaimer)));
  }
  if (pf.data && pf.holdings.some((h) => !pf.data.items.find((x) => x.code === h.code))) notes.unshift('<span class="warn">有新加入的持仓尚未体检，点"体检"更新。</span>');
  $("pf-note").innerHTML = notes.join("<br/>");

  const lower = $("pf-lower");
  lower.classList.toggle("hidden", !d);
  if (!d) return;

  $("pf-clusters").innerHTML = m.clusters.length
    ? m.clusters
        .map((c) => {
          const bad = m.equity && num(c.lossPct) && c.lossPct > PF_BUDGET;
          return `<div class="pf-cluster">
            <div><span class="tag tag-warn">簇 ${c.i + 1}</span> ${c.c.member_names.map(esc).join(" · ")}</div>
            <div class="mono muted pf-cl-stats">相关 ${fx(c.c.min_corr, 2)}–${fx(c.c.max_corr, 2)}（均 ${fx(c.c.avg_corr, 2)}） · 合计权重 ${fx(c.wPct, 1)}% · 合计止损亏损 <span class="${bad ? "bad" : ""}">${fx(c.lossPct, 2)}%</span>${m.equity ? `（预算 ${PF_BUDGET}%）` : ""}</div>
          </div>`;
        })
        .join("")
    : '<div class="fineprint">没有 120 日相关 ≥ 0.70 的持仓组合。</div>';

  const maxW = Math.max(...m.industries.map((i) => i.wPct || 0), 1);
  $("pf-industry").innerHTML = m.industries
    .map(
      (i) => `<div class="pf-bar"><span class="pf-bar-k">${esc(i.name)}</span><span class="pf-bar-track"><i style="width:${((i.wPct || 0) / maxW) * 100}%"></i></span><span class="mono pf-bar-v">${fx(i.wPct, 1)}%</span></div>`
    )
    .join("");

  const cm = d.corr_matrix;
  const nameOf = (c) => {
    const x = d.items.find((i) => i.code === c);
    return x ? x.name : c;
  };
  const cell = (v, i, j) => {
    if (i === j) return '<td class="pf-diag">—</td>';
    if (!num(v)) return '<td class="muted" title="重叠交易日不足">n/a</td>';
    const a = Math.min(Math.abs(v), 1) * 0.75;
    const bg = v >= 0 ? `rgba(217,164,65,${a})` : `rgba(91,141,239,${a})`;
    return `<td class="mono" style="background:${bg}">${fx(v, 2)}</td>`;
  };
  $("pf-matrix").innerHTML = `<table class="pf-matrix"><thead><tr><th></th>${cm.codes.map((c) => `<th>${esc(nameOf(c))}</th>`).join("")}</tr></thead><tbody>${cm.codes
    .map((c, i) => `<tr><th>${esc(nameOf(c))}</th>${cm.corr120[i].map((v, j) => cell(v, i, j)).join("")}</tr>`)
    .join("")}</tbody></table><div class="fineprint">黄色为正相关（同涨同跌），蓝色为负相关，颜色越深越强。</div>`;
}

function setupPortfolio() {
  const eq = Number(localStorage.getItem(EQUITY_KEY));
  $("pf-equity").value = eq > 0 ? String(eq) : "";
  $("pf-equity").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    if (v > 0) localStorage.setItem(EQUITY_KEY, String(v));
    else localStorage.removeItem(EQUITY_KEY);
    $("equity-input").value = v > 0 ? String(v) : "";
    renderLotBox();
    renderSubs();
    renderPortfolio();
    renderWlScan();
  });
  $("pf-add").addEventListener("submit", (e) => {
    e.preventDefault();
    const code = $("pf-add-code").value.trim();
    const shares = Math.floor(Number($("pf-add-shares").value));
    if (!/^\d{6}$/.test(code) || !(shares > 0)) {
      showError("请输入 6 位代码和股数");
      return;
    }
    clearError();
    const ex = pf.holdings.find((h) => h.code === code);
    if (ex) ex.shares = shares;
    else if (pf.holdings.length >= 20) return showError("最多 20 只持仓");
    else pf.holdings.push({ code, shares });
    savePf();
    $("pf-add-code").value = "";
    $("pf-add-shares").value = "";
    $("pf-add-code").focus();
    renderPortfolio();
  });
  $("pf-run").addEventListener("click", loadPortfolio);
  $("pf-tbody").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-idx]");
    if (!tr) return;
    if (e.target.closest(".pf-del")) {
      pf.holdings.splice(Number(tr.dataset.idx), 1);
      savePf();
      if (pf.data) loadPortfolio();
      else renderPortfolio();
    } else if (e.target.closest(".stk")) {
      selectTicker(pf.holdings[Number(tr.dataset.idx)].code);
    }
  });
  $("pf-tbody").addEventListener("change", (e) => {
    if (!e.target.classList.contains("pf-shares")) return;
    const tr = e.target.closest("tr[data-idx]");
    const v = Math.floor(Number(e.target.value));
    if (v > 0) {
      pf.holdings[Number(tr.dataset.idx)].shares = v;
      savePf();
    }
    renderPortfolio();
  });
}

function radarLoading(tbodyId, cols, text) {
  $(tbodyId).innerHTML = `<tr class="r-empty"><td colspan="${cols}">${text}</td></tr>`;
}

async function radarFetch(url) {
  const seq = ++radar.seq;
  setProgress(true);
  try {
    const resp = await fetch(url);
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || "请求失败");
    return body;
  } finally {
    if (seq === radar.seq) setProgress(false);
  }
}

async function loadRadarCore() {
  const params = new URLSearchParams({ universe: radar.universe, sort_by: radar.sort, limit: "30" });
  radarLoading("hw-tbody", 10, "加载中，首次约 10 秒…");
  if (!radar.core) radarLoading("etf-tbody", 9, "加载中…");
  try {
    const body = await radarFetch(`/api/radar?${params}`);
    if (body.universe !== radar.universe || body.sort_by !== radar.sort) return; // superseded
    radar.core = body;
    renderRadarCore(body);
  } catch (err) {
    radarLoading("hw-tbody", 10, `加载失败：${esc(err.message)}`);
  }
}

async function loadRadarSpec() {
  radarLoading("spec-tbody", 8, "加载中…");
  try {
    radar.spec = await radarFetch("/api/radar/speculative?limit=30");
    renderRadarSpec(radar.spec);
  } catch (err) {
    radarLoading("spec-tbody", 8, `加载失败：${esc(err.message)}`);
  }
}

function spark(history) {
  const v = (history || []).map((h) => h.shares_yi).filter(num);
  if (v.length < 2) return '<span class="muted">—</span>';
  const w = 64, h = 18;
  const lo = Math.min(...v), hi = Math.max(...v);
  const span = hi - lo || 1;
  const pts = v.map((y, i) => `${((i / (v.length - 1)) * (w - 2) + 1).toFixed(1)},${(h - 2 - ((y - lo) / span) * (h - 4)).toFixed(1)}`).join(" ");
  const color = v[v.length - 1] >= v[0] ? C.up || "#f23645" : C.down || "#089981";
  return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><polyline points="${pts}" fill="none" stroke="${color}" stroke-width="1.2"/></svg>`;
}

function renderRadarCore(r) {
  $("radar-time").textContent = `更新 ${String(r.generated_at).slice(5, 16)}`;
  const e = r.etf_summary;
  $("etf-asof").textContent = e.as_of_date ? `份额日期 ${e.as_of_date}` : "";

  const n = e.etfs.length;
  const kpi = (k, v, unit, sub) =>
    `<div class="r-kpi"><span class="r-kpi-k">${k}</span><span class="r-kpi-v ${dirCls(v)}">${yi(v)}<small>${unit}</small></span><span class="r-kpi-s">${sub}</span></div>`;
  $("etf-kpis").innerHTML = [
    kpi("当日份额变化", e.total_share_change_1d_yi, "亿份", `覆盖 ${e.covered_1d_count}/${n} 只`),
    kpi("当日估算净申购", e.total_est_net_flow_1d_yi, "亿元", "份额变化 × 最新价"),
    kpi("5 日份额变化", e.total_share_change_5d_yi, "亿份", `覆盖 ${e.covered_5d_count}/${n} 只`),
    kpi("5 日估算净申购", e.total_est_net_flow_5d_yi, "亿元", "份额变化 × 最新价"),
  ].join("");

  $("etf-tbody").innerHTML = e.etfs
    .map(
      (x) => `<tr title="${esc(x.data_source)}">
      <td class="stk"><b>${esc(x.name)}</b><span>${x.code}</span></td>
      <td class="muted">${esc(x.index_tracked)}</td>
      <td class="num">${fx(x.shares_yi)}</td>
      <td class="num ${dirCls(x.share_change_1d_yi)}">${yi(x.share_change_1d_yi)}</td>
      <td class="num ${dirCls(x.share_change_5d_yi)}">${yi(x.share_change_5d_yi)}</td>
      <td class="num ${dirCls(x.est_net_flow_1d_yi)}">${yi(x.est_net_flow_1d_yi)}</td>
      <td class="num ${dirCls(x.est_net_flow_5d_yi)}">${yi(x.est_net_flow_5d_yi)}</td>
      <td class="num">${fx(x.aum_yi, 0)}</td>
      <td class="num">${x.data_note ? `<span class="muted" title="${esc(clean(x.data_note))}">累积中</span>` : spark(x.history)}</td>
    </tr>`
    )
    .join("");
  const szPending = e.etfs.some((x) => x.data_note);
  $("etf-note").textContent = [clean(e.proxy_note), szPending ? "深市 ETF 交易所只公布最新份额，日度变化需本地逐日积累后才显示。" : ""]
    .filter(Boolean)
    .join(" ");

  const rows = r.heavyweight_flows;
  // push2 down: rows come from a fallback feed without fund-flow or volume-ratio fields.
  const degraded = !!r.upstream_failed;
  const hwDeg = $("hw-degraded");
  hwDeg.textContent = degraded
    ? rows.length
      ? "东财行情源暂不可用，已改用备用行情：主力净流入、量比暂缺，当前按成交额排序。"
      : "东财行情源暂不可用，权重股列表暂时拉不到。"
    : "";
  hwDeg.classList.toggle("hidden", !degraded);
  $("hw-sort").classList.toggle("disabled", degraded);
  if (!rows.length) {
    radarLoading("hw-tbody", 10, radar.sort === "quiet_accumulation" ? "当前没有符合条件的股票。" : "暂无数据。");
  } else {
    $("hw-tbody").innerHTML = rows
      .map((x) => {
        const late = x.late_session;
        const lateTxt = late && num(late.late_30m_vol_ratio) ? `${fx(late.late_30m_vol_ratio)}×` : "—";
        const tags = [];
        if (x.is_quiet_consolidation) tags.push('<span class="tag">放量未大涨</span>');
        if (late && late.is_mild_expansion) tags.push('<span class="tag tag-warn">尾盘放量</span>');
        return `<tr data-code="${x.code}" title="点击查看个股">
        <td class="stk"><b>${esc(x.name)}</b><span>${x.code}</span></td>
        <td class="muted">${esc((x.universes || []).join(" / "))}</td>
        <td class="num ${dirCls(x.change_pct)}">${sgn(x.change_pct, 2)}</td>
        <td class="num">${fx(x.amount_yi, 1)}</td>
        <td class="num">${degraded ? "—" : fx(x.volume_ratio)}</td>
        <td class="num ${dirCls(x.main_net_inflow_1d_yi)}">${yi(x.main_net_inflow_1d_yi)}</td>
        <td class="num ${dirCls(x.main_net_inflow_5d_yi)}">${yi(x.main_net_inflow_5d_yi)}</td>
        <td class="num ${dirCls(x.main_inflow_ratio_5d_pct)}">${sgn(x.main_inflow_ratio_5d_pct, 1)}</td>
        <td class="num">${lateTxt}${late && num(late.late_30m_vol_share_pct) ? ` <span class="muted">${fx(late.late_30m_vol_share_pct, 1)}%</span>` : ""}</td>
        <td><div class="tags">${tags.join("")}</div></td>
      </tr>`;
      })
      .join("");
  }
  const notes = [
    `共扫描 ${r.heavyweight_total_scanned} 只，显示前 ${rows.length} 只。`,
    "主力资金为东财大单拆分估算，不是真实账户数据。",
    "“放量未大涨”：涨跌幅 −3.5% 到 +4.5%、量比 1.05–2.8、5 日主力净流入为正，只是筛选条件，没有回测证据。",
    `尾盘量比 = 最近一日 14:30 后成交量 / 前几日同时段均值，后面的百分比是尾盘占全天成交量的比例，只计算排名前 15 只；涨停封板时尾盘量会很低。${clean(r.late_volume_disclaimer)}`,
  ];
  if (r.data_warnings && r.data_warnings.length) notes.push(r.data_warnings.map(clean).join("；"));
  $("hw-note").textContent = notes.join(" ");
}

function renderRadarSpec(s) {
  $("radar-time").textContent = `更新 ${String(s.generated_at).slice(5, 16)}`;
  $("spec-warning").textContent = clean(s.risk_warning);
  const specFeed = (s.data_warnings || []).find((w) => w.includes("push2"));
  const specDeg = $("spec-degraded");
  specDeg.textContent = s.upstream_failed ? "东财行情源暂不可用，高换手列表暂时拉不到。" : specFeed ? "东财行情源暂不可用，高换手列表已改用备用行情。" : "";
  specDeg.classList.toggle("hidden", !(s.upstream_failed || specFeed));
  if (!s.items.length) {
    radarLoading("spec-tbody", 8, "暂无数据。");
  } else {
    $("spec-tbody").innerHTML = s.items
      .map(
        (x) => `<tr data-code="${x.code}" title="点击查看个股">
        <td class="stk"><b>${esc(x.name)}</b><span>${x.code}</span></td>
        <td class="muted">${esc(x.board_name)} ±${x.board_limit_pct}%</td>
        <td class="num ${dirCls(x.change_pct)}">${sgn(x.change_pct, 2)}</td>
        <td class="num">${fx(x.turnover_pct, 1)}%</td>
        <td class="num">${x.amount_yi > 0 ? fx(x.amount_yi, 1) : "—"}</td>
        <td class="num ${dirCls(x.lhb_net_buy_yi)}">${yi(x.lhb_net_buy_yi)}</td>
        <td class="reason">${esc(clean(x.lhb_reason || ""))}</td>
        <td><div class="tags">${(x.risk_tags || []).map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div></td>
      </tr>`
      )
      .join("");
  }
  const notes = [clean(s.source_note)];
  if (s.lhb_latest_date) notes.push(`龙虎榜日期 ${s.lhb_latest_date}。`);
  notes.push("已排除沪深300与上证50成分股。");
  if (s.data_warnings && s.data_warnings.length) notes.push(s.data_warnings.map(clean).join("；"));
  $("spec-note").textContent = notes.join(" ");
}

function setupRadar() {
  $("view-tabs").addEventListener("click", (e) => {
    const b = e.target.closest("[data-view]");
    if (b) setView(b.dataset.view);
  });
  $("radar-tabs").addEventListener("click", (e) => {
    const t = e.target.closest("[data-rpane]");
    if (!t) return;
    radar.pane = t.dataset.rpane;
    document.querySelectorAll("#radar-tabs .tab").forEach((x) => x.classList.toggle("active", x === t));
    document.querySelectorAll(".rpane").forEach((p) => p.classList.toggle("active", p.dataset.rpane === radar.pane));
    if (radar.pane === "spec" && !radar.spec) loadRadarSpec();
    if (radar.pane === "core" && !radar.core) loadRadarCore();
  });
  const segPick = (id, key) =>
    $(id).addEventListener("click", (e) => {
      const b = e.target.closest(".seg-btn");
      if (!b || radar[key] === b.dataset.v) return;
      radar[key] = b.dataset.v;
      document.querySelectorAll(`#${id} .seg-btn`).forEach((x) => x.classList.toggle("active", x === b));
      loadRadarCore();
    });
  segPick("hw-universe", "universe");
  segPick("hw-sort", "sort");
  $("radar-refresh").addEventListener("click", () => (radar.pane === "spec" ? loadRadarSpec() : loadRadarCore()));
  $("radar-view").addEventListener("click", (e) => {
    const row = e.target.closest("tr[data-code]");
    if (!row) return;
    selectTicker(row.dataset.code);
  });
}

/* ---------------- Bootstrap ---------------- */

document.addEventListener("DOMContentLoaded", () => {
  setupSearch();
  setupSettings();
  renderWatchlist();
  loadJournal();

  document.querySelectorAll("#tf-tabs .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.tf === state.activeTf));

  $("query-form").addEventListener("submit", (e) => {
    e.preventDefault();
    if (state.view !== "stock") setView("stock");
    loadAnalysis();
  });

  $("watchlist").addEventListener("click", (e) => {
    const b = e.target.closest("[data-ticker]");
    if (b) selectTicker(b.dataset.ticker);
  });

  $("cost-input").addEventListener("input", () => (costEdited = true));
  $("date-clear").addEventListener("click", () => {
    $("date-input").value = "";
    loadAnalysis();
  });

  $("tf-tabs").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    document.querySelectorAll("#tf-tabs .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
    state.activeTf = b.dataset.tf;
    localStorage.setItem("cyq_tf", state.activeTf);
    renderCharts();
  });

  $("detail-tabs").addEventListener("click", (e) => {
    const t = e.target.closest(".tab");
    if (t) switchTab(t.dataset.pane);
  });

  const eqWan = Number(localStorage.getItem(EQUITY_KEY));
  $("equity-input").value = eqWan > 0 ? String(eqWan) : "";
  $("equity-input").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    if (v > 0) localStorage.setItem(EQUITY_KEY, String(v));
    else localStorage.removeItem(EQUITY_KEY);
    renderLotBox();
    renderSubs();
    $("pf-equity").value = v > 0 ? String(v) : "";
    renderPortfolio();
    renderWlScan();
  });
  $("subs-sort").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    subs.sort = b.dataset.sort;
    $("subs-sort").querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
    renderSubs();
  });
  $("subs-cheaper").addEventListener("change", (e) => {
    subs.cheaper = e.target.checked;
    renderSubs();
  });
  $("subs-tbody").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-code]");
    if (tr) selectTicker(tr.dataset.code);
  });

  $("boll-btn").classList.toggle("active", state.boll);
  $("boll-btn").addEventListener("click", () => {
    state.boll = !state.boll;
    localStorage.setItem("cyq_boll", state.boll ? "1" : "");
    $("boll-btn").classList.toggle("active", state.boll);
    renderCharts();
  });
  $("paper-btn").addEventListener("click", logPaperTrade);
  $("ai-btn").addEventListener("click", runAiDiagnosis);
  $("ai-run-btn").addEventListener("click", runAiDiagnosis);

  $("journal-tbody").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-del-id]");
    if (!b) return;
    await fetch(`/api/journal/${b.dataset.delId}`, { method: "DELETE" });
    localStorage.removeItem(planKey(b.dataset.delId));
    loadJournal();
  });

  window.addEventListener("resize", () => {
    state.klineChart && state.klineChart.resize();
    state.cyqChart && state.cyqChart.resize();
  });

  // Deep link: ?t=301308&d=2026-11-25&c=180  (ticker / as-of date / holding cost)
  const qs = new URLSearchParams(location.search);
  $("ticker-input").value = qs.get("t") || localStorage.getItem("cyq_last_ticker") || "688981";
  if (qs.get("d")) $("date-input").value = qs.get("d");
  $("cost-input").value = qs.get("c") || localStorage.getItem(costKey($("ticker-input").value)) || "";
  loadAnalysis();
  setupRadar();
  setupPortfolio();
  setupWatchlistScan();
  if (qs.get("v") === "pf") setView("pf");
  if (qs.get("v") === "wl") setView("wl");
  if (qs.get("v") === "radar") {
    if (qs.get("rp") === "spec") document.querySelector('#radar-tabs [data-rpane="spec"]').click();
    setView("radar");
  }
});
