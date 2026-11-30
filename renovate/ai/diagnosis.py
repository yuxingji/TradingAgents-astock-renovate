"""Anti-sycophancy (反迎合) structured LLM diagnosis engine with deterministic numeric fact-checking.

Key safeguards against LLM flattery, confirmation bias & numeric hallucination:
1. Blind structured input only — zero free-form user opinions or emotional prompts.
2. Deterministic hard red lights are injected as immutable facts the LLM CANNOT override.
3. Red-Team-First JSON schema: the model MUST list 3 concrete failure risks and an
   explicit numerical invalidation price before giving any neutral/bullish context.
4. Low temperature (<= 0.25) and strict ban on vague clichés ("逢低关注", "中长期看好", "推荐").
5. Batch 6 Joint Technical + Fundamental/Valuation context: optionally injects PIT-aligned
   financials, PE/PB historical anchors (with applicability flags), and separate consensus EPS.
6. Deterministic backend numeric fact-checker (`verify_llm_numbers_against_payload`):
   validates EVERY numeric claim emitted by the LLM against the blind fact payload,
   flagging ungrounded numbers inline with `[未核验]` and reporting them in `unverified_numbers`.
"""

from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from renovate.config import AppConfig
from renovate.data.models import AnalysisResponse, DiagnoseResponse, ValuationAnalysisResponse

_SYSTEM_PROMPT = """你是一位极其冷静、铁面无私、以统计证据、盈亏比纪律和基本面事实为核心的【反迎合筹码与估值风控官】。

你必须遵守以下铁律：
1. **绝对禁止迎合或安慰**：严禁使用“推荐”、“中长期看好”、“逢低关注”、“主力偷偷吸筹实锤”、“黄金坑”等模棱两可或迎合性表述。
2. **仓位上限与急跌日纪律不可推翻**：
   - 当大盘处于弱势破位（`regime=bear_veto` 且 `is_acute_crash_day=false`）时，不做一刀切禁止，但必须明确要求单票仓位严格不超过给定 `position_sizing.max_position_pct`（≤10%），且必须基于给定盈亏比（`risk_reward`）与止损距离评估；不得宣称大盘均线破位已被统计证实能预测下跌。
   - 当触发急跌日风控（`is_acute_crash_day=true`）或 `max_position_pct=0` 时，当日仓位上限为 0%，严禁给出任何买入、抄底或补仓建议。
   - 当个股本身触发高危破位红灯（`overall_light=red`）时，严禁给出无止损抄底或亏损补仓建议。
3. **只引用给定数字，禁止编造任何数字或概率**：
   - 所有价格、盈亏比、ATR14、仓位上限、获利盘、集中度、财报营收/净利/毛利率/负债率、PE/PB 倍数、分位隐含价格、一致预期 EPS、历史回测统计必须严格来自输入 JSON；
   - 严禁自行心算或编造输入 JSON 中不存在的“目标价”、“合理估值”或“胜率”；缺失的数据直接写“数据缺失”。
   - 若 `historical_patterns` 为空或 `oos_confirmed=false`（“样本外未证实”），严禁包装成“高胜率机会”。
4. **估值锚适用性纪律（如输入包含 `fundamentals_and_valuation`）**：
   - 历史 PE/PB 分位与隐含价格区间仅是过去 3-5 年市场定价的参考锚点，**未经统计回测证实具有择时或预测收益能力**，严禁将其包装成必达目标价。
   - 必须严格遵守 `applicability` 适用性标记：遇到亏损（`not_applicable_loss`）或周期股（`distorted_cyclical`）不得以历史 PE 估值，应说明以 PB 为主锚；遇到高速成长（`distorted_high_growth`）必须提示历史 PE 形成于低利润基数阶段、易失真。
   - 卖方机构一致预期 EPS（`consensus`）必须与历史估值锚分开陈述，并提示卖方预测存在滞后与乐观偏差。
5. **先泼冷水、后讲条件**：永远把最致命的 3 个风险（结合技术破位与财报红旗）和跌破什么价位必须认错（证伪止损位）放在最前面。

请严格输出以下 JSON 结构（不要输出 JSON 以外的多余文字）：
{
  "red_team_risks": [
    "最危险的风险1（带输入JSON中的具体数字）",
    "最危险的风险2（带输入JSON中的具体数字）",
    "最危险的风险3（带输入JSON中的具体数字）"
  ],
  "chip_interpretation": "用2-3句直白中文综合解读长(3年)/中(1年)/短(90日)三周期筹码结构与上方套牢/下方支撑分布，不臆测所谓主力意图",
  "valuation_interpretation": "若输入包含财报与估值锚数据，用2-3句直白中文总结最新财报质量、估值锚适用性（如周期/亏损/高成长失真）及隐含参考区间，并单列说明一致预期EPS局限；若未提供则写“未提供财报与估值数据”",
  "invalidation_rule": "明确的证伪与止损纪律（含具体止损价、ATR 倍数与板块跳空滑点风险）",
  "action_plan": "针对当前空仓/持仓状态，结合盈亏比、仓位上限与基本面风险给出冷酷、清晰、可执行的下一步行动纪律（含严禁事项）"
}
"""


def _build_blind_payload(
    analysis: AnalysisResponse,
    valuation: ValuationAnalysisResponse | None = None,
) -> dict[str, Any]:
    """Extract strictly objective numerical facts (no user emotion/bias)."""
    payload: dict[str, Any] = {
        "stock": {"code": analysis.code, "name": analysis.name, "as_of_date": analysis.as_of_date},
        "market_weather": {
            "regime": analysis.market_weather.regime,
            "label": analysis.market_weather.regime_label,
            "veto_active": analysis.market_weather.veto_active,
            "is_acute_crash_day": analysis.market_weather.is_acute_crash_day,
            "acute_crash_reasons": analysis.market_weather.acute_crash_reasons,
            "regime_position_cap_pct": analysis.market_weather.regime_position_cap_pct,
            "advance_ratio_pct": analysis.market_weather.advance_ratio_pct,
            "signals": analysis.market_weather.signals,
        },
        "cyq_summary": {
            k: {
                "label": v.label,
                "close": v.latest.close,
                "profit_ratio_pct": v.latest.profit_ratio,
                "avg_cost": v.latest.avg_cost,
                "main_peak_price": v.latest.main_peak_price,
                "concentration_90_pct": v.latest.concentration_90,
                "upper_trap_15pct_ratio": v.latest.upper_trap_ratio,
                "lower_support_15pct_ratio": v.latest.lower_support_ratio,
                "migration_status": v.migration.status,
                "migration_summary": v.migration.summary,
            }
            for k, v in analysis.cyq.items()
        },
        "risk_dashboard": {
            "overall_light": analysis.risk.overall_light,
            "overall_label": analysis.risk.overall_label,
            "left_side_blocked": analysis.risk.left_side_blocked,
            "pullback_vs_breakdown": {
                "verdict": analysis.risk.pullback_vs_breakdown.verdict,
                "label": analysis.risk.pullback_vs_breakdown.verdict_label,
                "summary": analysis.risk.pullback_vs_breakdown.summary,
            },
            "hard_warnings": [
                {"severity": w.severity, "title": w.title, "metric": w.metric_value, "detail": w.detail}
                for w in analysis.risk.hard_warnings
            ],
            "invalidation_price": analysis.risk.invalidation_price,
            "support_zone": analysis.risk.support_zone,
            "resistance_zone": analysis.risk.resistance_zone,
            "risk_reward": analysis.risk.risk_reward.model_dump() if analysis.risk.risk_reward else None,
            "position_sizing": analysis.risk.position_sizing.model_dump() if analysis.risk.position_sizing else None,
            "historical_patterns_summary": analysis.risk.historical_patterns_summary,
            "historical_patterns": [p.model_dump() for p in analysis.risk.historical_patterns],
            "position": analysis.risk.position_assessment.model_dump(),
        },
        "extras": {
            "holders": [h.model_dump() for h in analysis.extras.holders[:3]],
            "upcoming_lockups": [l.model_dump() for l in analysis.extras.lockups[:3]],
            "fund_flow_5d_net_wan": analysis.extras.fund_flow_5d_net_wan,
            "dragon_tiger_count_45d": len(analysis.extras.dragon_tiger),
        },
    }
    if valuation is not None:
        payload["fundamentals_and_valuation"] = {
            "industry_name": valuation.industry_name,
            "is_cyclical_industry": valuation.is_cyclical_industry,
            "current_price": valuation.current_price,
            "total_market_cap_yi": valuation.total_market_cap_yi,
            "float_market_cap_a_yi": valuation.float_market_cap_a_yi,
            "latest_report_name": valuation.latest_report_name,
            "latest_notice_date": valuation.latest_notice_date,
            "primary_anchor_metric": valuation.primary_anchor_metric,
            "anchor_applicability_summary": valuation.anchor_applicability_summary,
            "pe_anchor": valuation.pe_anchor.model_dump(),
            "pb_anchor": valuation.pb_anchor.model_dump(),
            "ps_ttm": valuation.ps_ttm,
            "pcf_ocf_ttm": valuation.pcf_ocf_ttm,
            "financial_periods_recent": [p.model_dump() for p in valuation.financial_periods[:4]],
            "financial_red_flags": [f.model_dump() for f in valuation.financial_red_flags],
            "consensus_separate": valuation.consensus.model_dump(),
            "anchor_disclaimer": valuation.disclaimer,
        }
    return payload


# ---------------------------------------------------------------------------
# Deterministic Backend Numeric Fact-Checker (Typed Buckets + Exact Rounding)
# ---------------------------------------------------------------------------

# Patterns representing dates, technical indicator identifiers, structural windows, or list ordinals
# that are NOT factual price/financial/statistical claims.
_IGNORABLE_CONTEXT_SPAN_RE = re.compile(
    r"(?:"
    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"  # YYYY-MM-DD / YYYY/MM/DD
    r"|\b\d{1,2}[-/]\d{1,2}\b"  # MM-DD
    r"|\b(?:19|20)\d{2}\s*(?:年|一季报|中报|半年报|三季报|年报|[AE]\b)"  # Calendar year / report period
    r"|(?:MA|EMA|ATR|RSI|BOLL|KDJ|MACD|Q|T\+|P)\s*\d+(?:\.\d+)?"  # MA20, ATR14, Q3, T+1, P50
    r"|(?:第\s*\d+\s*(?:点|条|位|档|项|个|阻力|支撑)?)"  # 第1点, 第2阻力
    r"|(?:(?:^|[\n\r])\s*\d{1,2}[\.、\)])"  # List numbering: "1. ", "2、"
    r"|\b(?:10|20|30)\s*cm\b"  # Board price limit slang: 10cm / 20cm / 30cm
    r"|\b(?:100|200)\s*股"  # Official A-share min lot shares
    r"|\b(?:1|2|3|4|5|10|15|20|30|45|60|90|120|180|250)\s*(?:日|天|周|月|年|个交易日|分钟)"  # Standard windows
    r"|\b(?:3[-~至]5)\s*年"  # 3-5年
    r"|\b(?:25|50|75)\s*%\s*分位"  # Percentile bucket labels (25%/50%/75%分位)
    r"|\b90\s*%\s*(?:集中度|筹码)"  # 90%集中度 label
    r"|\b95\s*(?:分位|百分位)"  # P95 label
    r"|(?:上方|下方)\s*15\s*%"  # 上方15% / 下方15% CYQ zone label
    r"|\b(?:1|2|3|4|5)\s*(?:个|条|项|句|次|只|家)"  # Small structural counts (3个风险, 2-3句)
    r"|\b(?:1|1\.0)\s*(?:倍\s*ATR|×\s*ATR)"  # 1倍ATR floor rule
    r")",
    re.IGNORECASE,
)

# Standalone numeric token with optional trailing unit (allowing optional whitespace before Chinese units)
_CLAIM_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)(?:\s*(%|亿元|亿|万元|万|元|倍|x|X|pct|个百分点))?"
)

_PRICE_CONTEXT_RE = re.compile(r"(?:价|止损|阻力|支撑|目标|成本|收盘|均价|隐含|EPS|BPS)\s*[为是约达至到:：]?\s*$", re.IGNORECASE)
_MULTIPLE_CONTEXT_RE = re.compile(r"(?:PE|PB|PS|PCF|盈亏比|市盈率|市净率|倍数)\s*(?:[-–]?(?:TTM|MRQ))?\s*[为是约达至到:：]?\s*$", re.IGNORECASE)
_PCT_CONTEXT_RE = re.compile(r"(?:ROE|毛利率|净利率|负债率|同比|跌幅|涨幅|胜率|仓位|分位|获利盘|集中度|滑点)\s*[为是约达至到:：]?\s*$", re.IGNORECASE)

_PRICE_KEY_TOKENS: tuple[str, ...] = (
    "close", "price", "stop_price", "target_1", "target_2", "support_1",
    "invalidation_price", "avg_cost", "main_peak_price", "support_zone",
    "resistance_zone", "implied_price", "user_cost", "eps", "bps",
    "p5", "p15", "p50", "p85", "p95",
)
_MULTIPLE_KEY_TOKENS: tuple[str, ...] = (
    "multiple", "implied_pe", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ocf_ttm",
    "risk_reward_ratio", "ocf_to_net_profit", "current_ratio", "volume_ratio",
    "up_beta", "down_beta", "stop_in_atr_multiple",
)
_AMOUNT_YI_KEY_TOKENS: tuple[str, ...] = (
    "_yi", "revenue_yi", "net_profit_yi", "deduct_profit_yi", "ocf_yi",
    "market_cap_yi", "mcap_yi",
)
_AMOUNT_WAN_KEY_TOKENS: tuple[str, ...] = ("_wan",)
_PCT_KEY_TOKENS: tuple[str, ...] = (
    "pct", "profit_ratio", "concentration", "trap_ratio", "support_ratio",
    "margin", "roe", "yoy", "win_rate", "diff_pp", "share", "slippage",
    "cap", "percentile", "advance_ratio", "turnover", "change", "upside",
    "downside", "pnl", "recovery", "distance", "delta", "debt_ratio",
    "ci95_range",
)


def _classify_key(key: str) -> str:
    k = key.lower()
    if any(tok in k for tok in _AMOUNT_YI_KEY_TOKENS):
        return "amount_yi"
    if any(tok in k for tok in _AMOUNT_WAN_KEY_TOKENS):
        return "amount_wan"
    if any(tok in k for tok in _MULTIPLE_KEY_TOKENS):
        return "multiple"
    if any(tok in k for tok in _PRICE_KEY_TOKENS):
        return "price"
    if any(tok in k for tok in _PCT_KEY_TOKENS):
        return "pct"
    return "other"


def _collect_typed_payload_numbers(
    obj: Any,
    buckets: dict[str, set[float]],
    codes: set[str],
    key: str = "",
) -> None:
    """Recursively collect structured numeric leaves into semantic unit buckets.

    Intentionally ignores prose strings (`summary`, `detail`, `note`, `disclaimer`, `signals`)
    so verbose commentary never pollutes numeric verification buckets. Only `metric` /
    `metric_value` strings with explicit units are parsed into their matching unit bucket.
    """
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        b = _classify_key(key)
        buckets[b].add(val)
        if key.lower() == "current_multiple":
            buckets["current_multiple"].add(val)
        if b == "amount_yi":
            buckets["amount_wan"].add(val * 10000.0)
        elif b == "amount_wan":
            buckets["amount_yi"].add(val / 10000.0)
        return
    if isinstance(obj, str):
        if key.lower() in ("code", "ticker"):
            for m in re.finditer(r"\b\d{6}\b", obj):
                codes.add(m.group(0))
        elif key.lower() in ("metric", "metric_value"):
            for m in _CLAIM_NUM_RE.finditer(obj):
                raw_n = m.group(1).replace(",", "")
                unit = (m.group(2) or "").strip()
                try:
                    val = float(raw_n)
                except ValueError:
                    continue
                if unit in ("%", "pct", "个百分点"):
                    buckets["pct"].add(val)
                elif unit in ("倍", "x", "X"):
                    buckets["multiple"].add(val)
                elif unit in ("亿", "亿元"):
                    buckets["amount_yi"].add(val)
                    buckets["amount_wan"].add(val * 10000.0)
                elif unit in ("万", "万元"):
                    buckets["amount_wan"].add(val)
                    buckets["amount_yi"].add(val / 10000.0)
                elif unit == "元":
                    buckets["price"].add(val)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _collect_typed_payload_numbers(v, buckets, codes, key=str(k))
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_typed_payload_numbers(item, buckets, codes, key=key)


def _matches_exact_rounded(
    val: float,
    decimals: int,
    refs: set[float],
    allow_int_rounding: bool = False,
) -> bool:
    """Exact rounded equality against `refs` at the emitted token's precision.

    - When LLM writes decimals (`d >= 1`, e.g. `24.2`, `532.19`): `round(ref, d) == val`
      (or magnitude match for signed changes like `-163.05%` cited as `下跌 163.05%`).
    - When LLM writes an integer (`d == 0`):
      - For `price` / `multiple` / `amount` (`allow_int_rounding=True`), symmetric `round(ref, 0) == val`
        passes cleanly (e.g. `24.2` -> `24 倍`, `532.19` -> `532 元`, `6268.72` -> `6269 亿`).
      - For dense `pct` / `untyped` buckets (`allow_int_rounding=False`), requires `round(ref, 1) == val`
        (within ±0.05 of the integer, or `round(ref, 0) == val` when `abs(ref) >= 100`) to keep random
        integer false-pass rates well below 5%.
    """
    if not refs:
        return False
    av = abs(val)
    for ref in refs:
        ar = abs(ref)
        if decimals >= 1:
            if abs(round(ref, decimals) - val) < 1e-9 or abs(round(ar, decimals) - av) < 1e-9:
                return True
        else:
            if abs(round(ref, 1) - val) < 1e-9 or abs(round(ar, 1) - av) < 1e-9:
                return True
            if (allow_int_rounding or ar >= 100.0) and (
                abs(round(ref, 0) - val) < 1e-9 or abs(round(ar, 0) - av) < 1e-9
            ):
                return True
    return False


def verify_llm_numbers_against_payload(text: str, payload: dict[str, Any]) -> tuple[str, list[str]]:
    """Verify every factual numeric claim in `text` against typed buckets of `payload`.

    Matching rules by unit/context:
    - `元` or price context -> `price` bucket ONLY (prices, stops, targets, implied prices, EPS/BPS).
    - `%` / `pct` / `个百分点` or pct context -> `pct` bucket ONLY.
    - `倍` / `x` / `X` or multiple context -> `multiple` bucket ONLY.
    - `亿` / `亿元` -> `amount_yi` bucket ONLY; `万` / `万元` -> `amount_wan` bucket ONLY.
    - Untyped numbers: integers `< 10` and years (`1990..2035`) pass; remainder must match
      the union of structured buckets by exact rounded equality.

    Returns `(annotated_text, unverified_tokens)` with ungrounded numbers suffixed `[未核验]`.
    """
    if not text or not text.strip():
        return text, []

    buckets: dict[str, set[float]] = {
        "price": set(),
        "pct": set(),
        "multiple": set(),
        "current_multiple": set(),
        "amount_yi": set(),
        "amount_wan": set(),
        "other": set(),
    }
    allowed_codes: set[str] = set()
    _collect_typed_payload_numbers(payload, buckets, allowed_codes)
    all_structured: set[float] = set().union(*buckets.values())

    ignored_spans: list[tuple[int, int]] = [
        (m.start(), m.end()) for m in _IGNORABLE_CONTEXT_SPAN_RE.finditer(text)
    ]

    def _in_ignored(start: int, end: int) -> bool:
        return any(s <= start and end <= e for s, e in ignored_spans)

    unverified: list[str] = []
    pieces: list[str] = []
    last_idx = 0

    for m in _CLAIM_NUM_RE.finditer(text):
        num_str = m.group(1)
        unit_str = (m.group(2) or "").strip()
        full_tok = m.group(0)
        start, end = m.start(), m.end()

        if _in_ignored(start, end):
            continue

        clean_num = num_str.replace(",", "")
        if clean_num.isdigit() and len(clean_num) == 6 and clean_num in allowed_codes:
            continue

        try:
            val = float(clean_num)
        except ValueError:
            continue

        decimals = len(clean_num.split(".")[1]) if "." in clean_num else 0
        prefix = text[max(0, start - 16) : start]

        if unit_str in ("%", "pct", "个百分点"):
            grounded = _matches_exact_rounded(val, decimals, buckets["pct"], allow_int_rounding=False)
        elif unit_str in ("倍", "x", "X"):
            # Only current PE/PB multiples allow integer rounding (e.g. 24.2 -> "24 倍");
            # quantile multiples (P25/P50/P75) & consensus forward PEs require exact precision matching.
            grounded = _matches_exact_rounded(val, decimals, buckets["multiple"], allow_int_rounding=False) or (
                decimals == 0
                and _matches_exact_rounded(val, decimals, buckets["current_multiple"], allow_int_rounding=True)
            )
        elif unit_str in ("亿", "亿元"):
            grounded = _matches_exact_rounded(val, decimals, buckets["amount_yi"], allow_int_rounding=True)
        elif unit_str in ("万", "万元"):
            grounded = _matches_exact_rounded(val, decimals, buckets["amount_wan"], allow_int_rounding=True)
        elif unit_str == "元":
            grounded = _matches_exact_rounded(val, decimals, buckets["price"], allow_int_rounding=True)
        else:
            # Untyped number: check immediate semantic context first
            if _PRICE_CONTEXT_RE.search(prefix):
                grounded = _matches_exact_rounded(val, decimals, buckets["price"], allow_int_rounding=True)
            elif _MULTIPLE_CONTEXT_RE.search(prefix):
                grounded = _matches_exact_rounded(val, decimals, buckets["multiple"], allow_int_rounding=False) or (
                    decimals == 0
                    and _matches_exact_rounded(val, decimals, buckets["current_multiple"], allow_int_rounding=True)
                )
            elif _PCT_CONTEXT_RE.search(prefix):
                grounded = _matches_exact_rounded(val, decimals, buckets["pct"], allow_int_rounding=False)
            elif decimals == 0 and (0 <= val < 10 or 1990 <= val <= 2035):
                grounded = True
            else:
                grounded = _matches_exact_rounded(val, decimals, all_structured, allow_int_rounding=False)

        if not grounded:
            pieces.append(text[last_idx:end])
            if not text[end : end + 5].startswith("[未核验]"):
                pieces.append("[未核验]")
            last_idx = end
            if full_tok not in unverified:
                unverified.append(full_tok)

    pieces.append(text[last_idx:])
    return "".join(pieces), unverified


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def run_anti_sycophancy_diagnosis(
    analysis: AnalysisResponse,
    config: AppConfig,
    override_base_url: str | None = None,
    override_model: str | None = None,
    override_api_key: str | None = None,
    valuation: ValuationAnalysisResponse | None = None,
) -> DiagnoseResponse:
    """Call OpenAI-compatible domestic LLM API with blind fact payload + numeric fact-check.

    Security invariant: never send the server's `.env` API key to a caller-supplied
    `override_base_url`. Custom `base_url` is permitted ONLY when the caller also
    supplies its own `override_api_key`.
    """
    req_key = (override_api_key or "").strip()
    req_url = (override_base_url or "").strip()
    server_url = (config.llm_base_url or "https://api.deepseek.com/v1").strip()

    if req_url and not req_key and req_url.rstrip("/") != server_url.rstrip("/"):
        raise ValueError(
            "安全限制：自定义 llm_base_url 时必须同时提供对应的 llm_api_key，禁止将服务端默认密钥发送到第三方地址。"
        )

    api_key = req_key or (config.llm_api_key or "").strip()
    base_url = req_url if req_key else server_url
    model = (override_model or config.llm_model or "deepseek-chat").strip()

    if not api_key:
        raise ValueError(
            "尚未配置大模型 API Key。请在右上角「API 设置」或 .env 文件中填入 DeepSeek / 通义千问 / 智谱等国内直连 API Key。"
        )

    payload = _build_blind_payload(analysis, valuation=valuation)
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=config.llm_timeout)

    completion = client.chat.completions.create(
        model=model,
        temperature=min(max(config.llm_temperature, 0.0), 0.25),
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "以下是严格核验后的客观量化、筹码与财报估值事实包，请按铁律输出 JSON 诊断：\n"
                + json.dumps(payload, ensure_ascii=False, indent=2),
            },
        ],
    )

    raw_text = (completion.choices[0].message.content or "").strip()
    try:
        parsed = _extract_json_block(raw_text)
        risks = [str(r) for r in parsed.get("red_team_risks", []) if str(r).strip()][:5]
        chip_interp = str(parsed.get("chip_interpretation", "")).strip()
        val_interp = str(parsed.get("valuation_interpretation", "")).strip()
        invalidation = str(parsed.get("invalidation_rule", "")).strip()
        action = str(parsed.get("action_plan", "")).strip()
    except Exception:
        risks = ["模型未按 JSON 格式返回，已保留原始风险评估文本。"]
        chip_interp = raw_text
        val_interp = ""
        invalidation = f"硬止损/证伪参考价：{analysis.risk.invalidation_price} 元"
        action = analysis.risk.position_assessment.action_rule

    # Deterministic backend numeric fact-check on EVERY LLM output field
    all_unverified: list[str] = []

    def _check_field(txt: str) -> str:
        checked, bad = verify_llm_numbers_against_payload(txt, payload)
        for tok in bad:
            if tok not in all_unverified:
                all_unverified.append(tok)
        return checked

    risks = [_check_field(r) for r in risks]
    chip_interp = _check_field(chip_interp)
    val_interp = _check_field(val_interp)
    invalidation = _check_field(invalidation)
    action = _check_field(action)

    # Post-check safety guard aligned with v0.2/v0.3 rules:
    # - Acute crash day (cap == 0%): non-overridable hard lock.
    # - Slow bear (veto_active, not acute): position cap reminder (<= 10%), NOT a hard ban.
    # - Individual stock breakdown red light: stop-loss / no-averaging-down guard.
    cap_pct = (
        analysis.risk.position_sizing.max_position_pct
        if analysis.risk.position_sizing is not None
        else analysis.market_weather.regime_position_cap_pct
    )
    if analysis.market_weather.is_acute_crash_day or cap_pct <= 0:
        guard = "【系统硬锁】当日触发急跌日风控（仓位上限 0%），严禁任何买入、抄底或补仓行为。"
        if guard not in action:
            action = f"{guard}\n{action}"
    elif analysis.risk.overall_light == "red":
        guard = f"【高危风控】个股处于破位或多重硬警报区，严禁无止损抄底与亏损补仓（参考止损 {analysis.risk.invalidation_price} 元）。"
        if guard not in action:
            action = f"{guard}\n{action}"
    elif analysis.market_weather.veto_active:
        guard = f"【弱势控仓】大盘处于弱势破位区，单票仓位上限已压低至 {cap_pct:.1f}%，若试错须前置止损 {analysis.risk.invalidation_price} 元。"
        if guard not in action:
            action = f"{guard}\n{action}"

    if all_unverified:
        action = (
            f"【数字核验提示】大模型输出中包含 {len(all_unverified)} 处未在客观事实包中出现的数字"
            f"（{', '.join(all_unverified[:6])}），已在正文中标记为[未核验]，请以右侧量化与估值面板原值为准。\n{action}"
        )

    return DiagnoseResponse(
        code=analysis.code,
        name=analysis.name,
        as_of_date=analysis.as_of_date,
        model=model,
        red_team_risks=risks,
        chip_interpretation=chip_interp,
        valuation_interpretation=val_interp,
        invalidation_rule=invalidation,
        action_plan=action,
        unverified_numbers=all_unverified,
        raw_markdown=raw_text,
        disclaimer=(
            "本诊断仅基于公开历史数据、量化筹码与财报估值参考锚点生成，历史估值区间未经统计回测证实具有择时或预测收益能力，"
            "仅供投资纪律辅助与学习研究，不构成投资建议。"
        ),
    )
