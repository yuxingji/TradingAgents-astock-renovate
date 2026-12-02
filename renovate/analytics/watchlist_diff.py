"""Cross-day Watchlist Snapshot Diff Engine (v0.3 Batch 9).

Compares two daily `WatchlistScanResponse` snapshots (typically the latest after-close
snapshot vs the previous trading day's snapshot) and produces structured per-code changes
and plain-Chinese factual summary lines.

Design invariants:
- Market-wide `MARKET_BEAR_VETO` changes are reported ONCE at the top level
  (`market_regime_changed`), never duplicated as per-stock noise across every holding.
- Zero emojis, zero `"推荐"` / `"建议减仓"` wording, zero internal field names in summary text.
"""

from __future__ import annotations

from typing import Literal

from renovate.data.models import (
    WatchlistDailyDiff,
    WatchlistDiffItem,
    WatchlistScanItem,
    WatchlistScanResponse,
    WatchlistWarningBrief,
)

_LIGHT_RANK: dict[str, int] = {"green": 0, "yellow": 1, "red": 2}
_LIGHT_ZH: dict[str, str] = {"green": "绿灯", "yellow": "黄灯", "red": "红灯"}
_MARKET_WIDE_WARNING_CODES: frozenset[str] = frozenset({"MARKET_BEAR_VETO"})


def _stock_warnings_map(item: WatchlistScanItem) -> dict[str, WatchlistWarningBrief]:
    """Extract stock-specific red/yellow warnings (excluding market-wide regime warnings)."""
    out: dict[str, WatchlistWarningBrief] = {}
    if item.hard_warnings:
        for w in item.hard_warnings:
            if w.code not in _MARKET_WIDE_WARNING_CODES:
                out[w.code] = w
        return out
    # Backward compatibility with pre-8.5 snapshots containing only `hard_warning_codes`
    for code in item.hard_warning_codes:
        if code not in _MARKET_WIDE_WARNING_CODES:
            out[code] = WatchlistWarningBrief(code=code, severity="yellow", title=code)
    return out


def compute_watchlist_diff(
    current: WatchlistScanResponse,
    previous: WatchlistScanResponse | None,
) -> WatchlistDailyDiff:
    """Compare `current` scan snapshot against `previous` trading day's snapshot."""
    curr_date = str(current.as_of_date)[:10]
    if previous is None:
        return WatchlistDailyDiff(
            has_previous=False,
            curr_as_of_date=curr_date,
            prev_as_of_date=None,
            compared_count=0,
            market_regime_changed=False,
            prev_market_regime_label="",
            curr_market_regime_label=current.market_weather_label,
            summary_lines=["暂无上一交易日扫描快照，待下一交易日盘后扫描后开始自动对比变化。"],
        )

    prev_date = str(previous.as_of_date)[:10]
    prev_by_code = {it.code: it for it in previous.items if it.data_ok}
    curr_by_code = {it.code: it for it in current.items if it.data_ok}

    market_regime_changed = (
        bool(previous.market_weather_regime)
        and bool(current.market_weather_regime)
        and previous.market_weather_regime != current.market_weather_regime
    )

    compared_count = 0
    worsened_count = 0
    improved_count = 0
    new_red_warning_count = 0
    new_yellow_warning_count = 0
    breached_prev_stop_count = 0
    changes: list[WatchlistDiffItem] = []

    for code in current.codes:
        curr_it = curr_by_code.get(code)
        prev_it = prev_by_code.get(code)
        if curr_it is None or prev_it is None:
            continue
        compared_count += 1

        prev_light = prev_it.overall_light
        curr_light = curr_it.overall_light
        light_change: Literal["worsened", "improved", "unchanged"] = "unchanged"
        if prev_light and curr_light and prev_light != curr_light:
            if _LIGHT_RANK.get(curr_light, 1) > _LIGHT_RANK.get(prev_light, 1):
                light_change = "worsened"
                worsened_count += 1
            else:
                light_change = "improved"
                improved_count += 1

        prev_w_map = _stock_warnings_map(prev_it)
        curr_w_map = _stock_warnings_map(curr_it)
        new_warnings = [curr_w_map[c] for c in curr_w_map if c not in prev_w_map]
        cleared_warnings = [prev_w_map[c] for c in prev_w_map if c not in curr_w_map]
        new_warnings.sort(key=lambda w: (0 if w.severity == "red" else 1, w.code))
        cleared_warnings.sort(key=lambda w: (0 if w.severity == "red" else 1, w.code))

        new_red_warning_count += sum(1 for w in new_warnings if w.severity == "red")
        new_yellow_warning_count += sum(1 for w in new_warnings if w.severity == "yellow")

        breached_prev_stop = (
            prev_it.stop_price is not None
            and prev_it.stop_price > 0
            and curr_it.price is not None
            and curr_it.price <= prev_it.stop_price
        )
        if breached_prev_stop:
            breached_prev_stop_count += 1

        fin_inc = (
            prev_it.fin_red_flag_count is not None
            and curr_it.fin_red_flag_count is not None
            and curr_it.fin_red_flag_count > prev_it.fin_red_flag_count
        )

        if (
            light_change != "unchanged"
            or new_warnings
            or cleared_warnings
            or breached_prev_stop
            or fin_inc
        ):
            changes.append(
                WatchlistDiffItem(
                    code=code,
                    name=curr_it.name or prev_it.name or code,
                    asset_type=curr_it.asset_type,
                    prev_light=prev_light,
                    curr_light=curr_light,
                    light_change=light_change,
                    new_warnings=new_warnings,
                    cleared_warnings=cleared_warnings,
                    prev_price=prev_it.price,
                    curr_price=curr_it.price,
                    prev_stop_price=prev_it.stop_price,
                    breached_prev_stop=breached_prev_stop,
                    prev_fin_red_flag_count=prev_it.fin_red_flag_count,
                    curr_fin_red_flag_count=curr_it.fin_red_flag_count,
                    fin_red_flag_increased=fin_inc,
                )
            )

    # Sort most risk-critical changes first
    def _sort_key(d: WatchlistDiffItem) -> tuple[int, int, int, int, int, str]:
        worsened_to_red = 0 if (d.light_change == "worsened" and d.curr_light == "red") else 1
        stop_breach = 0 if d.breached_prev_stop else 1
        red_warns = -sum(1 for w in d.new_warnings if w.severity == "red")
        worsened_any = 0 if d.light_change == "worsened" else 1
        yellow_warns = -sum(1 for w in d.new_warnings if w.severity == "yellow")
        return (worsened_to_red, stop_breach, red_warns, worsened_any, yellow_warns, d.code)

    changes.sort(key=_sort_key)

    summary_lines: list[str] = []
    if market_regime_changed:
        summary_lines.append(
            f"大盘环境变化：{previous.market_weather_label or previous.market_weather_regime} "
            f"-> {current.market_weather_label or current.market_weather_regime}。"
        )

    parts: list[str] = []
    if worsened_count:
        parts.append(f"{worsened_count} 只灯号转弱")
    if improved_count:
        parts.append(f"{improved_count} 只灯号好转")
    if breached_prev_stop_count:
        parts.append(f"{breached_prev_stop_count} 只收盘跌破前日止损位")
    if new_red_warning_count:
        parts.append(f"新增 {new_red_warning_count} 条红色个股警报")
    if new_yellow_warning_count:
        parts.append(f"新增 {new_yellow_warning_count} 条黄色个股警报")

    if parts:
        summary_lines.append(
            f"对比 {prev_date} 至 {curr_date}（共对比 {compared_count} 只）：{'，'.join(parts)}。"
        )
    else:
        summary_lines.append(
            f"对比 {prev_date} 至 {curr_date}（共对比 {compared_count} 只）：灯号与个股警报无明显变化。"
        )

    for ch in changes[:5]:
        notes: list[str] = []
        if ch.light_change != "unchanged" and ch.prev_light and ch.curr_light:
            notes.append(f"{_LIGHT_ZH[ch.prev_light]}->{_LIGHT_ZH[ch.curr_light]}")
        if ch.breached_prev_stop and ch.curr_price is not None and ch.prev_stop_price is not None:
            notes.append(f"现价 {ch.curr_price} 跌破前日止损 {ch.prev_stop_price}")
        if ch.new_warnings:
            w_txt = "、".join(w.title for w in ch.new_warnings[:2])
            notes.append(f"新增警报：{w_txt}")
        if ch.fin_red_flag_increased:
            notes.append(f"财报红旗 {ch.prev_fin_red_flag_count}->{ch.curr_fin_red_flag_count}")
        if notes:
            summary_lines.append(f"{ch.name}({ch.code})：{'；'.join(notes)}。")

    return WatchlistDailyDiff(
        has_previous=True,
        curr_as_of_date=curr_date,
        prev_as_of_date=prev_date,
        compared_count=compared_count,
        market_regime_changed=market_regime_changed,
        prev_market_regime_label=previous.market_weather_label,
        curr_market_regime_label=current.market_weather_label,
        worsened_count=worsened_count,
        improved_count=improved_count,
        new_red_warning_count=new_red_warning_count,
        new_yellow_warning_count=new_yellow_warning_count,
        breached_prev_stop_count=breached_prev_stop_count,
        changes=changes,
        summary_lines=summary_lines,
    )
