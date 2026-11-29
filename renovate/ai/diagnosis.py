"""Anti-sycophancy (反迎合) structured LLM diagnosis engine.

Key safeguards against LLM flattery / confirmation bias:
1. Blind structured input only — zero free-form user opinions or emotional prompts.
2. Deterministic hard red lights are injected as immutable facts the LLM CANNOT override.
3. Red-Team-First JSON schema: the model MUST list 3 concrete failure risks and an
   explicit numerical invalidation price before giving any neutral/bullish context.
4. Low temperature (<= 0.2) and strict ban on vague clichés ("逢低关注", "中长期看好").
"""

from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from renovate.config import AppConfig
from renovate.data.models import AnalysisResponse, DiagnoseResponse

_SYSTEM_PROMPT = """你是一位极其冷静、铁面无私、以统计证据和盈亏比纪律为核心的【反迎合筹码风控官】。

你必须遵守以下铁律：
1. **绝对禁止迎合或安慰**：不要用“中长期看好”、“逢低关注”、“主力偷偷吸筹实锤”等模棱两可或事后诸葛亮的废话。
2. **仓位上限与急跌日纪律不可推翻**：
   - 当大盘处于弱势破位（`regime=bear_veto` 且 `is_acute_crash_day=false`）时，不做一刀切禁止，但必须明确要求单票仓位严格不超过给定 `position_sizing.max_position_pct`（≤10%），且必须基于给定盈亏比（`risk_reward`）与止损距离评估；不得宣称大盘均线破位已被统计证实能预测下跌。
   - 当触发急跌日风控（`is_acute_crash_day=true`）或 `max_position_pct=0` 时，当日仓位上限为 0%，严禁给出任何买入、抄底或补仓建议。
   - 当个股本身触发高危破位红灯（`overall_light=red`）时，严禁给出无止损抄底或亏损补仓建议。
3. **只引用给定数字，禁止编造概率**：所有价格、盈亏比、ATR14、仓位上限、获利盘、集中度、历史回测统计必须严格来自输入 JSON；若 `historical_patterns` 为空或 `oos_confirmed=false`（“样本外未证实”），严禁包装成“高胜率机会”；缺失的数据直接写“数据缺失”。
4. **简洁直白的专业中文**：不堆砌术语，直指止损位、阻力位、盈亏比、仓位上限与最危险的失败路径。
5. **先泼冷水、后讲条件**：永远把最致命的 3 个风险和跌破什么价位必须认错（证伪止损位）放在最前面。

请严格输出以下 JSON 结构（不要输出 JSON 以外的多余文字）：
{
  "red_team_risks": [
    "最危险的风险1（带具体数字）",
    "最危险的风险2（带具体数字）",
    "最危险的风险3（带具体数字）"
  ],
  "chip_interpretation": "用2-3句直白中文综合解读长(3年)/中(1年)/短(90日)三周期筹码结构与上方套牢/下方支撑分布，不臆测所谓主力意图",
  "invalidation_rule": "明确的证伪与止损纪律（含具体止损价、ATR 倍数与板块跳空滑点风险）",
  "action_plan": "针对当前空仓/持仓状态，结合盈亏比与仓位上限给出冷酷、清晰、可执行的下一步行动纪律（含严禁事项）"
}
"""


def _build_blind_payload(analysis: AnalysisResponse) -> dict[str, Any]:
    """Extract strictly objective numerical facts (no user emotion/bias)."""
    return {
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
) -> DiagnoseResponse:
    """Call OpenAI-compatible domestic LLM API with blind fact payload.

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

    payload = _build_blind_payload(analysis)
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=config.llm_timeout)

    completion = client.chat.completions.create(
        model=model,
        temperature=min(max(config.llm_temperature, 0.0), 0.25),
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "以下是严格核验后的客观量化与筹码事实包，请按铁律输出 JSON 诊断：\n"
                + json.dumps(payload, ensure_ascii=False, indent=2),
            },
        ],
    )

    raw_text = (completion.choices[0].message.content or "").strip()
    try:
        parsed = _extract_json_block(raw_text)
        risks = [str(r) for r in parsed.get("red_team_risks", []) if str(r).strip()][:5]
        chip_interp = str(parsed.get("chip_interpretation", "")).strip()
        invalidation = str(parsed.get("invalidation_rule", "")).strip()
        action = str(parsed.get("action_plan", "")).strip()
    except Exception:
        risks = ["模型未按 JSON 格式返回，已保留原始风险评估文本。"]
        chip_interp = raw_text
        invalidation = f"硬止损/证伪参考价：{analysis.risk.invalidation_price} 元"
        action = analysis.risk.position_assessment.action_rule

    # Post-check safety guard aligned with v0.2 rules:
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

    return DiagnoseResponse(
        code=analysis.code,
        name=analysis.name,
        as_of_date=analysis.as_of_date,
        model=model,
        red_team_risks=risks,
        chip_interpretation=chip_interp,
        invalidation_rule=invalidation,
        action_plan=action,
        raw_markdown=raw_text,
        disclaimer="本诊断仅基于公开历史数据与量化规则生成，仅供投资纪律辅助与学习研究，不构成投资建议。",
    )
