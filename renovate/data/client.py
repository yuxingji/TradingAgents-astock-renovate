"""Direct-HTTP A-share market data client with Eastmoney throttling & PIT safety.

Design principles inherited and refined from TradingAgents-astock:
1. Strict A-share code validation (6-digit SH/SZ/BJ incl. 920xxx; rejects HK/US).
2. Point-in-time (PIT) protection: historical `as_of_date` strictly truncates
   K-lines, dragon-tiger, holder records, and labels live-only quotes clearly.
3. Eastmoney anti-ban throttle (serialized minimum interval + jitter + Keep-Alive).
4. Multi-source resilience: Eastmoney push2his (with native turnover_rate) ->
   Tencent fqkline (with estimated turnover fallback) -> Sina K-line fallback.
"""

from __future__ import annotations

import json
import logging
import random
import re
import threading
import time
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
import requests

from renovate.config import MARKET_TZ, AppConfig, market_today
from renovate.data.cache import SqliteTTLCache
from renovate.data.models import (
    DragonTigerRecord,
    HolderRecord,
    LockupRecord,
    QuoteSnapshot,
    SearchResult,
    StockExtras,
)

logger = logging.getLogger(__name__)

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
_EM_DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
_EM_UT = "fa5fd1943c7b386f172d6893dbfba10b"

# Major A-share indices for Market Weather Station
MAJOR_INDICES: tuple[tuple[str, str, str, str], ...] = (
    # (code, name, tencent_symbol, em_secid)
    ("000001", "上证指数", "sh000001", "1.000001"),
    ("000300", "沪深300", "sh000300", "1.000300"),
    ("000852", "中证1000", "sh000852", "1.000852"),
    ("399006", "创业板指", "sz399006", "0.399006"),
)


def get_market_prefix(code: str) -> str:
    """Return 'sh' / 'sz' / 'bj' for a 6-digit A-share / ETF code (920xxx -> bj, 5xxxxx -> sh)."""
    if code.startswith(("92", "8", "4")):
        return "bj"
    if code.startswith(("5", "6", "9")):
        return "sh"
    return "sz"


def get_em_secid(code: str) -> str:
    """Return Eastmoney secid ('1.600519' for SH, '0.000001' for SZ/BJ)."""
    prefix = get_market_prefix(code)
    market_num = "1" if prefix == "sh" else "0"
    return f"{market_num}.{code}"


def normalize_a_share_code(raw: str) -> str:
    """Normalize and validate an A-share 6-digit code; reject HK/US tickers."""
    cleaned = raw.strip().upper()
    if not cleaned:
        raise ValueError("请输入 6 位 A 股代码或中文股票名称（如 600519 / 贵州茅台）。")

    if cleaned.endswith(".HK"):
        raise ValueError(f"'{raw}' 是港股代码，本助手专注 A 股（6 位数字代码，如 600519）。")

    for suffix in (".SH", ".SZ", ".BJ"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
            break
    for prefix in ("SH", "SZ", "BJ"):
        if cleaned.startswith(prefix) and cleaned[len(prefix) :].isdigit():
            cleaned = cleaned[len(prefix) :]
            break

    if cleaned.isdigit() and len(cleaned) == 6:
        return cleaned
    if cleaned.isdigit() and len(cleaned) in (4, 5):
        raise ValueError(f"'{raw}' 看起来是港股代码，本助手仅支持 A 股 6 位代码。")
    raise ValueError(f"'{raw}' 不是有效的 A 股 6 位代码。")


def is_historical_date(as_of_date: str | None) -> bool:
    """True when `as_of_date` is strictly before China A-share market today."""
    if not as_of_date:
        return False
    try:
        parsed = datetime.strptime(as_of_date[:10], "%Y-%m-%d").date()
        return parsed < market_today()
    except ValueError as exc:
        raise ValueError(f"日期格式错误: '{as_of_date}'，请使用 YYYY-MM-DD。") from exc


def parse_as_of_date(as_of_date: str | None) -> str:
    """Validate and normalize `as_of_date` to YYYY-MM-DD (defaults to market today)."""
    if not as_of_date:
        return market_today().strftime("%Y-%m-%d")
    parsed = datetime.strptime(as_of_date.strip()[:10], "%Y-%m-%d").date()
    today = market_today()
    if parsed > today:
        return today.strftime("%Y-%m-%d")
    return parsed.strftime("%Y-%m-%d")


class AShareDataClient:
    """Resilient direct-HTTP A-share data client with SQLite TTL caching."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig.from_env()
        self.cache = SqliteTTLCache(self.config.cache_db_path)
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": _UA})
        self._em_lock = threading.Lock()
        self._em_last_call = 0.0
        # 5-minute negative cooldown when Eastmoney push2his drops connections
        self._em_kline_cooldown_until = 0.0
        # 5-minute negative cooldown when Eastmoney push2his fund-flow drops connections
        self._em_fflow_cooldown_until = 0.0
        # 5-minute negative cooldown when Eastmoney push2 clist returns 5xx / drops connections
        self._push2_clist_cooldown_until = 0.0
        self.last_push2_clist_error: str | None = None

    def _push2_clist_get(self, params: dict[str, Any], timeout: float = 12.0) -> requests.Response:
        """Query Eastmoney push2 clist with multi-host failover & 5-minute negative cooldown on 5xx."""
        if time.time() < self._push2_clist_cooldown_until:
            raise RuntimeError(self.last_push2_clist_error or "push2 clist 冷却中（近期返回 502/故障）")
        hosts = ("push2.eastmoney.com", "push2delay.eastmoney.com")
        last_exc: Exception | None = None
        for host in hosts:
            try:
                resp = self._em_get(
                    f"https://{host}/api/qt/clist/get",
                    params=params,
                    timeout=timeout,
                )
                self.last_push2_clist_error = None
                return resp
            except Exception as exc:
                last_exc = exc
        self._push2_clist_cooldown_until = time.time() + 300.0
        self.last_push2_clist_error = f"push2 clist 不可用: {last_exc}"
        raise RuntimeError(self.last_push2_clist_error) from last_exc

    def _fetch_tencent_batch_quotes(self, codes: list[str]) -> dict[str, dict[str, Any]]:
        """Batch-fetch live quotes for up to N codes via Tencent qt.gtimg.cn (60 codes per request)."""
        out: dict[str, dict[str, Any]] = {}
        clean_codes = [c.strip() for c in codes if c and c.strip().isdigit() and len(c.strip()) == 6]
        for i in range(0, len(clean_codes), 60):
            chunk = clean_codes[i : i + 60]
            syms = ",".join(f"{get_market_prefix(c)}{c}" for c in chunk)
            try:
                resp = self._session.get(
                    f"https://qt.gtimg.cn/q={syms}",
                    headers={"Referer": "https://gu.qq.com/"},
                    timeout=10.0,
                )
                resp.encoding = "gbk"
                for line in resp.text.splitlines():
                    m = re.search(r'"([^"]+)"', line)
                    if not m:
                        continue
                    parts = m.group(1).split("~")
                    if len(parts) < 46:
                        continue
                    c = parts[2].strip()
                    px = self._safe_float(parts[3], default=0.0)
                    if not (c.isdigit() and len(c) == 6) or px <= 0:
                        continue
                    out[c] = {
                        "code": c,
                        "name": parts[1].strip() or c,
                        "price": round(px, 2),
                        "change_pct": round(self._safe_float(parts[32]), 2),
                        # Tencent field 37 is turnover amount in 万元 -> /1e4 = 亿元
                        "amount_yi": round(self._safe_float(parts[37]) / 10000.0, 2),
                        "turnover_pct": round(self._safe_float(parts[38]), 2),
                        "float_mcap_yi": round(self._safe_float(parts[44]), 1),
                    }
            except Exception as exc:
                logger.warning("Tencent batch quote failed for chunk %d: %s", i, exc)
        return out

    def _fetch_sina_hq_node(
        self,
        node: str,
        sort: str = "amount",
        max_pages: int = 3,
        page_size: int = 80,
    ) -> list[dict[str, Any]]:
        """Fetch live A-share / ETF list from Sina Market_Center.getHQNodeData (push2 fallback)."""
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for page in range(1, max_pages + 1):
            try:
                resp = self._session.get(
                    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeData",
                    params={
                        "page": str(page),
                        "num": str(page_size),
                        "sort": sort,
                        "asc": "0",
                        "node": node,
                    },
                    headers={"Referer": "https://finance.sina.com.cn/"},
                    timeout=10.0,
                )
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, list) or not data:
                    break
                for item in data:
                    c = str(item.get("code") or "").strip()
                    px = self._safe_float(item.get("trade"), default=0.0)
                    if not (c.isdigit() and len(c) == 6) or c in seen or px <= 0:
                        continue
                    seen.add(c)
                    rows.append(
                        {
                            "code": c,
                            "name": str(item.get("name") or c).strip(),
                            "price": round(px, 3 if node == "etf_hq_fund" else 2),
                            "change_pct": round(self._safe_float(item.get("changepercent")), 2),
                            # Sina amount is 元 -> /1e8 = 亿元; nmc is 万元 -> /1e4 = 亿元
                            "amount_yi": round(self._safe_float(item.get("amount")) / 1e8, 2),
                            "turnover_pct": round(self._safe_float(item.get("turnoverratio")), 2),
                            "volume_ratio": None,
                            "float_mcap_yi": round(self._safe_float(item.get("nmc")) / 10000.0, 1),
                            "main_net_inflow_1d_yi": None,
                            "main_inflow_ratio_1d_pct": None,
                            "main_net_inflow_5d_yi": None,
                            "main_inflow_ratio_5d_pct": None,
                            "source": "sina_fallback",
                        }
                    )
                if len(data) < page_size:
                    break
            except Exception as exc:
                logger.warning("Sina HQ node %s page %d failed: %s", node, page, exc)
                break
        return rows

    def _em_get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        timeout: float = 12.0,
    ) -> requests.Response:
        """Throttled Eastmoney GET with Referer & Keep-Alive to prevent IP bans."""
        with self._em_lock:
            elapsed = time.time() - self._em_last_call
            wait = self.config.em_min_interval - elapsed
            if wait > 0:
                time.sleep(wait + random.uniform(0.05, 0.2))
            try:
                resp = self._session.get(
                    url,
                    params=params,
                    headers={"User-Agent": _UA, "Referer": "https://quote.eastmoney.com/"},
                    timeout=timeout,
                )
                resp.raise_for_status()
                return resp
            finally:
                self._em_last_call = time.time()

    # ------------------------------------------------------------------
    # Stock name search & ticker resolution
    # ------------------------------------------------------------------

    def search_stocks(self, query: str, limit: int = 8) -> list[SearchResult]:
        """Search A-share stocks by Chinese name, pinyin, or code via Sina Suggest."""
        q = query.strip()
        if not q:
            return []
        cache_key = f"search:{q.lower()}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return [SearchResult(**item) for item in cached[:limit]]

        results: list[SearchResult] = []
        try:
            url = f"https://suggest3.sinajs.cn/suggest/type=11,12,13,14,15&key={requests.utils.quote(q)}"
            resp = self._session.get(url, headers={"Referer": "https://finance.sina.com.cn/"}, timeout=8)
            resp.encoding = "gbk"
            match = re.search(r'"([^"]*)"', resp.text)
            if match and match.group(1):
                for entry in match.group(1).split(";"):
                    parts = entry.split(",")
                    if len(parts) < 5:
                        continue
                    code = parts[2].strip()
                    name = parts[4].strip()
                    sym = parts[3].strip().lower()
                    if not (code.isdigit() and len(code) == 6):
                        continue
                    if not sym.startswith(("sh", "sz", "bj")):
                        continue
                    # Filter out funds/bonds on SH/SZ where code starts with 5/1/2
                    if code[0] not in ("0", "3", "6", "8", "4", "9"):
                        continue
                    if code.startswith(("900", "200")):
                        continue
                    market = sym[:2].upper()
                    results.append(SearchResult(code=code, name=name, market=market))
        except Exception as exc:
            logger.warning("Sina stock suggest failed for '%s': %s", q, exc)

        if results:
            self.cache.set(cache_key, [r.model_dump() for r in results], ttl_seconds=3600 * 12)
        return results[:limit]

    def resolve_ticker(self, user_input: str) -> tuple[str, str]:
        """Resolve 6-digit code or Chinese stock name -> (code, display_name)."""
        text = user_input.strip()
        if not text:
            raise ValueError("请输入 A 股代码或股票名称。")

        has_non_ascii = any(ord(ch) > 127 for ch in text)
        if not has_non_ascii:
            code = normalize_a_share_code(text)
            quote = self.fetch_quote(code)
            return code, quote.name if quote and quote.name else code

        matches = self.search_stocks(text, limit=10)
        if not matches:
            raise ValueError(f"找不到 A 股 '{text}'，请检查名称或直接输入 6 位股票代码。")

        exact = [m for m in matches if m.name.replace(" ", "") == text.replace(" ", "")]
        if exact:
            return exact[0].code, exact[0].name
        return matches[0].code, matches[0].name

    # ------------------------------------------------------------------
    # Real-time quote (Tencent Finance)
    # ------------------------------------------------------------------

    def fetch_quote(self, code: str, as_of_date: str | None = None) -> QuoteSnapshot:
        """Fetch quote snapshot from Tencent Finance (cached briefly)."""
        hist = is_historical_date(as_of_date)
        cache_key = f"quote:{code}"
        data = self.cache.get(cache_key)
        if data is None:
            prefixed = f"{get_market_prefix(code)}{code}"
            try:
                resp = self._session.get(f"https://qt.gtimg.cn/q={prefixed}", timeout=8)
                resp.encoding = "gbk"
                line = resp.text.strip()
                if '"' in line:
                    vals = line.split('"')[1].split("~")
                    if len(vals) >= 50:
                        data = {
                            "code": code,
                            "name": vals[1].strip() or code,
                            "price": self._safe_float(vals[3]),
                            "last_close": self._safe_float(vals[4]),
                            "open": self._safe_float(vals[5]),
                            "change_pct": self._safe_float(vals[32]),
                            "high": self._safe_float(vals[33]),
                            "low": self._safe_float(vals[34]),
                            "turnover_pct": self._safe_float(vals[38]),
                            "pe_ttm": self._safe_float(vals[39]),
                            "mcap_yi": self._safe_float(vals[44]),
                            "float_mcap_yi": self._safe_float(vals[45]),
                            "pb": self._safe_float(vals[46]),
                        }
                        self.cache.set(cache_key, data, ttl_seconds=60)
            except Exception as exc:
                logger.warning("Tencent quote failed for %s: %s", code, exc)

        if data is None:
            data = {"code": code, "name": code, "price": 0.0}

        warning = None
        if hist and as_of_date:
            warning = (
                f"历史复盘模式（截至 {as_of_date}）：PE/PB 与总市值仅作当前参考快照；"
                "K 线、筹码分布与所有红绿灯规则已严格按该日截断（无未来信号泄露），"
                "但前复权绝对价位含复盘日后的分红除权折算，百分比与筹码形态口径准确。"
            )
        return QuoteSnapshot(
            **data,
            is_historical_snapshot=hist,
            snapshot_warning=warning,
        )

    # ------------------------------------------------------------------
    # Historical OHLCV + Turnover Rate (3-5 years for Multi-Timeframe CYQ)
    # ------------------------------------------------------------------

    def fetch_daily_kline(
        self,
        code: str,
        as_of_date: str | None = None,
        years: int = 4,
        is_index: bool = False,
        tencent_symbol: str | None = None,
        em_secid: str | None = None,
        adjust: str = "qfq",
    ) -> tuple[pd.DataFrame, bool]:
        """Fetch adjusted daily OHLCV + turnover_pct up to `as_of_date`.

        Args:
            adjust: ``"qfq"`` (forward-adjusted, default for charting/CYQ) or
                ``"hfq"`` (back-adjusted, strictly positive, required for
                undistorted historical backtest percentage returns).

        Returns:
            (df, turnover_estimated)
            Columns: date, open, high, low, close, volume, amount, pct_chg, turnover_pct
        """
        if adjust not in ("qfq", "hfq"):
            raise ValueError(f"Unsupported adjust mode: {adjust!r} (expected 'qfq' or 'hfq')")
        cutoff = parse_as_of_date(as_of_date)
        hist = is_historical_date(cutoff)
        adj_suffix = "" if adjust == "qfq" else f":{adjust}"
        cache_key = f"kline:{'idx:' if is_index else ''}{code}{adj_suffix}:{cutoff if hist else 'latest'}:{years}y"
        cached = self.cache.get(cache_key)
        turnover_estimated = False

        if cached is not None:
            df = pd.DataFrame(cached["rows"])
            turnover_estimated = bool(cached.get("turnover_estimated", False))
        else:
            df = pd.DataFrame()
            end_str = cutoff.replace("-", "") if hist else "20500101"
            # Primary: Eastmoney push2his (gives exact adjusted OHLCV + real daily turnover_pct!)
            # Check cooldown under lock so concurrent worker threads don't stampede a dead endpoint.
            try_em = False
            with self._em_lock:
                if time.time() >= self._em_kline_cooldown_until:
                    try_em = True
            if try_em:
                try:
                    secid = em_secid or get_em_secid(code)
                    df = self._fetch_em_kline(secid=secid, limit=years * 260, end_date_yyyymmdd=end_str, adjust=adjust)
                except Exception as exc:
                    logger.warning("Eastmoney kline failed for %s (cooling down 5m): %s", code, exc)
                    with self._em_lock:
                        self._em_kline_cooldown_until = time.time() + 300.0

            # Fallback: Tencent fqkline (multi-host failover: proxy.finance.qq.com -> ifzq.gtimg.cn -> web.ifzq.gtimg.cn)
            if df.empty:
                try:
                    sym = tencent_symbol or f"{get_market_prefix(code)}{code}"
                    anchor_d = datetime.strptime(cutoff, "%Y-%m-%d").date() if hist else market_today()
                    df = self._fetch_tencent_kline(sym=sym, years=years, end_date=anchor_d, adjust=adjust)
                    if not df.empty and not is_index:
                        has_native_turnover = float((df["turnover_pct"] > 0).mean()) >= 0.5
                        if not has_native_turnover:
                            df, turnover_estimated = self._estimate_turnover_from_quote(code, df)
                except Exception as exc:
                    logger.warning("Tencent kline failed for %s: %s", code, exc)

            if not df.empty:
                self.cache.set(
                    cache_key,
                    {
                        "rows": df.to_dict(orient="records"),
                        "turnover_estimated": turnover_estimated,
                    },
                    ttl_seconds=self._market_day_ttl(hist),
                )

        if df.empty:
            return df, turnover_estimated

        # Strict point-in-time truncation (zero look-ahead!)
        df = df[df["date"] <= cutoff].copy()
        df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        return df, turnover_estimated

    def _fetch_em_kline(
        self,
        secid: str,
        limit: int = 1000,
        end_date_yyyymmdd: str = "20500101",
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        fqt = "2" if adjust == "hfq" else "1"
        resp = self._em_get(
            "https://push2his.eastmoney.com/api/qt/stock/kline/get",
            params={
                "secid": secid,
                "fields1": "f1,f2,f3,f4,f5,f6",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
                "klt": "101",  # daily
                "fqt": fqt,  # 1=forward adjusted (前复权), 2=back adjusted (后复权)
                "end": end_date_yyyymmdd,
                "lmt": str(limit),
                "ut": _EM_UT,
            },
            timeout=12.0,
        )
        payload = resp.json()
        klines = (payload.get("data") or {}).get("klines") or []
        if not klines:
            return pd.DataFrame()

        rows = []
        for row_str in klines:
            parts = row_str.split(",")
            if len(parts) < 11:
                continue
            rows.append(
                {
                    "date": parts[0],
                    "open": self._safe_float(parts[1]),
                    "close": self._safe_float(parts[2]),
                    "high": self._safe_float(parts[3]),
                    "low": self._safe_float(parts[4]),
                    "volume": self._safe_float(parts[5]),  # 手 (100 shares)
                    "amount": self._safe_float(parts[6]),  # 元
                    "pct_chg": self._safe_float(parts[8]),
                    "turnover_pct": self._safe_float(parts[10]),
                }
            )
        return pd.DataFrame(rows)

    def _fetch_tencent_kline(
        self,
        sym: str,
        years: int = 4,
        end_date: date | None = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """Fetch daily K-line from Tencent with multi-host failover.

        Primary host `proxy.finance.qq.com/.../newfqkline/get` also returns native
        daily `turnover_pct` (col 7, %) and `amount` (col 8, 万元 -> *1e4 = 元).
        Falls back to `ifzq.gtimg.cn` and `web.ifzq.gtimg.cn` if a host returns WAF 501/error.
        """
        end_d = end_date or market_today()
        start_d = end_d - timedelta(days=years * 366)
        day_field = "hfqday" if adjust == "hfq" else "qfqday"
        endpoints = (
            "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get",
            "https://ifzq.gtimg.cn/appstock/app/fqkline/get",
            "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
        )

        # Tencent returns up to ~640 bars per request; chunk by 2-year windows to get full history.
        # Invariant: NEVER skip a failed chunk silently (a mid-history gap corrupts ATR, CYQ & patterns).
        all_rows: list[dict[str, Any]] = []
        cursor = start_d
        while cursor < end_d:
            chunk_end = min(end_d, cursor + timedelta(days=730))
            param_val = f"{sym},day,{cursor.strftime('%Y-%m-%d')},{chunk_end.strftime('%Y-%m-%d')},640,{adjust}"
            payload = None
            used_ep = ""
            last_err: Exception | None = None
            for ep in endpoints:
                try:
                    resp = self._session.get(ep, params={"param": param_val}, timeout=12.0)
                    resp.raise_for_status()
                    parsed = resp.json()
                    if isinstance(parsed, dict) and parsed.get("data"):
                        payload = parsed
                        used_ep = ep
                        break
                except Exception as exc:
                    last_err = exc
                    continue
            if payload is None:
                raise RuntimeError(
                    f"Tencent kline chunk {cursor}..{chunk_end} failed across all hosts for {sym}: {last_err}"
                ) from last_err

            is_newfqkline = "newfqkline" in used_ep
            stock_node = (payload.get("data") or {}).get(sym) or {}
            bars = stock_node.get(day_field) or stock_node.get("day") or []
            for bar in bars:
                if len(bar) < 6:
                    continue
                # ONLY parse col 7 (turnover_pct) & col 8 (amount_wan) from newfqkline layout;
                # legacy fqkline/get does NOT provide those columns at indices 7/8.
                if is_newfqkline:
                    turnover_val = self._safe_float(bar[7], default=0.0) if len(bar) > 7 and not isinstance(bar[7], dict) else 0.0
                    amount_wan = self._safe_float(bar[8], default=0.0) if len(bar) > 8 and not isinstance(bar[8], dict) else 0.0
                else:
                    turnover_val = 0.0
                    amount_wan = 0.0
                all_rows.append(
                    {
                        "date": str(bar[0])[:10],
                        "open": self._safe_float(bar[1]),
                        "close": self._safe_float(bar[2]),
                        "high": self._safe_float(bar[3]),
                        "low": self._safe_float(bar[4]),
                        "volume": self._safe_float(bar[5]),
                        "amount": round(amount_wan * 1e4, 2) if amount_wan > 0 else 0.0,
                        "pct_chg": 0.0,
                        "turnover_pct": round(turnover_val, 4) if turnover_val > 0 else 0.0,
                    }
                )
            cursor = chunk_end + timedelta(days=1)

        if not all_rows:
            return pd.DataFrame()
        df = pd.DataFrame(all_rows).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        df["pct_chg"] = df["close"].pct_change().fillna(0.0) * 100.0
        return df

    def _estimate_turnover_from_quote(self, code: str, df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
        """Fallback daily turnover estimation when primary source is unavailable."""
        quote = self.fetch_quote(code)
        df = df.copy()
        if quote.float_mcap_yi > 0 and quote.price > 0:
            float_shares = (quote.float_mcap_yi * 1e8) / quote.price
            # Tencent volume is in 手 (100 shares)
            est = (df["volume"] * 100.0 / max(float_shares, 1.0)) * 100.0
            df["turnover_pct"] = est.clip(lower=0.05, upper=80.0)
        else:
            df["turnover_pct"] = 2.0
        return df, True

    # ------------------------------------------------------------------
    # Market Breadth & Live Indices Snapshot
    # ------------------------------------------------------------------

    def fetch_market_breadth_snapshot(self) -> dict[str, Any]:
        """Fetch live advancing/declining counts and turnover from Eastmoney indices."""
        cache_key = "market:breadth_snapshot"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        result = {
            "advancing": 0,
            "declining": 0,
            "flat": 0,
            "total_amount_yi": 0.0,
            "index_amounts_yi": {},
        }
        try:
            secids = "1.000001,0.399001,1.000300,0.399006,1.000852"
            resp = self._em_get(
                "https://push2.eastmoney.com/api/qt/ulist.np/get",
                params={
                    "fltt": "2",
                    "secids": secids,
                    "fields": "f12,f14,f2,f3,f4,f6,f104,f105,f106",
                    "ut": _EM_UT,
                },
                timeout=10.0,
            )
            diff = (resp.json().get("data") or {}).get("diff") or []
            sh_sz_adv = 0
            sh_sz_dec = 0
            sh_sz_flat = 0
            sh_sz_amt = 0.0
            for item in diff:
                code = str(item.get("f12", ""))
                amt_yi = self._safe_float(item.get("f6")) / 1e8
                result["index_amounts_yi"][code] = round(amt_yi, 2)
                if code in ("000001", "399001"):
                    sh_sz_adv += int(self._safe_float(item.get("f104")))
                    sh_sz_dec += int(self._safe_float(item.get("f105")))
                    sh_sz_flat += int(self._safe_float(item.get("f106")))
                    sh_sz_amt += amt_yi
            result["advancing"] = sh_sz_adv
            result["declining"] = sh_sz_dec
            result["flat"] = sh_sz_flat
            result["total_amount_yi"] = round(sh_sz_amt, 1)
            self.cache.set(cache_key, result, ttl_seconds=120)
        except Exception as exc:
            logger.warning("Eastmoney market breadth failed: %s", exc)
        return result

    def fetch_csi300_constituents(self) -> list[tuple[str, str]]:
        """Fetch current CSI 300 constituents (code, name) via Eastmoney push2 clist.

        Note: returns the CURRENT constituent list; historical backtests using this
        universe carry survivorship bias (formerly removed/delisted members excluded).
        """
        cache_key = "universe:csi300"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return [(str(c), str(n)) for c, n in cached]

        members: list[tuple[str, str]] = []
        seen: set[str] = set()
        for page in range(1, 5):
            try:
                resp = self._em_get(
                    "https://push2.eastmoney.com/api/qt/clist/get",
                    params={
                        "pn": str(page),
                        "pz": "100",
                        "po": "1",
                        "np": "1",
                        "fltt": "2",
                        "invt": "2",
                        "fid": "f12",
                        "fs": "b:BK0500",
                        "fields": "f12,f14",
                        "ut": _EM_UT,
                    },
                    timeout=12.0,
                )
                diff = (resp.json().get("data") or {}).get("diff") or []
                if not diff:
                    break
                for item in diff:
                    code = str(item.get("f12") or "").strip()
                    name = str(item.get("f14") or code).strip()
                    if code.isdigit() and len(code) == 6 and code not in seen:
                        seen.add(code)
                        members.append((code, name))
                if len(diff) < 100:
                    break
            except Exception as exc:
                logger.warning("CSI300 constituents page %d failed: %s", page, exc)
                break

        if members:
            self.cache.set(cache_key, members, ttl_seconds=3600 * 24)
        return members

    # ------------------------------------------------------------------
    # Extras: Holder Count, Lockup Expiry, Dragon-Tiger Board, Fund Flow
    # ------------------------------------------------------------------

    @staticmethod
    def _is_etf_code(code: str) -> bool:
        c = str(code or "").strip()
        return c.isdigit() and len(c) == 6 and c.startswith(("51", "56", "58", "15", "16"))

    @staticmethod
    def _market_day_ttl(is_hist: bool, now: datetime | None = None) -> int:
        """Market-aware cache TTL: 10m during trading & close-settlement (09:15–15:30), overnight after 15:30."""
        if is_hist:
            return 3600 * 24
        cur = now or datetime.now(MARKET_TZ)
        wd = cur.weekday()
        hhmm = cur.hour * 100 + cur.minute
        if wd < 5 and 915 <= hhmm < 1530:
            return 600
        target = cur.replace(hour=9, minute=15, second=0, microsecond=0)
        if not (wd < 5 and hhmm < 915):
            target = target + timedelta(days=1)
            while target.weekday() >= 5:
                target = target + timedelta(days=1)
        return max(600, min(int((target - cur).total_seconds()), 3600 * 72))

    def fetch_stock_extras(
        self,
        code: str,
        as_of_date: str | None = None,
        include_dragon_tiger: bool = True,
    ) -> StockExtras:
        """Fetch A-share chip-adjacent risk data (holders, lockups, dragon-tiger, fund flow).

        Each sub-source is cached with market-aware TTL ONLY on successful retrieval so
        after-close pre-warm stays hot through next trading day 09:15, while transient
        upstream failures never poison cache and always surface in `data_warnings`.
        ETFs skip stock-only corporate disclosures (holders/lockups/LHB).
        """
        cutoff = parse_as_of_date(as_of_date)
        hist = is_historical_date(cutoff)
        warnings: list[str] = []

        if self._is_etf_code(code):
            holders: list[HolderRecord] = []
            lockups: list[LockupRecord] = []
            dragon_tiger: list[DragonTigerRecord] = []
        else:
            holders = self._fetch_holder_count(code, cutoff, hist, warnings)
            lockups = self._fetch_lockups(code, cutoff, hist, warnings)
            dragon_tiger = self._fetch_dragon_tiger(code, cutoff, hist, warnings) if include_dragon_tiger else []

        ff_5d, ff_today = self._fetch_fund_flow(code, cutoff, hist, warnings)

        return StockExtras(
            holders=holders,
            lockups=lockups,
            dragon_tiger=dragon_tiger,
            fund_flow_5d_net_wan=ff_5d,
            fund_flow_today_net_wan=ff_today,
            data_warnings=warnings,
        )

    def _fetch_holder_count(
        self,
        code: str,
        cutoff: str,
        is_hist: bool,
        warnings: list[str],
    ) -> list[HolderRecord]:
        cache_key = f"extras_holders_v1:{code}:{cutoff if is_hist else 'latest'}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return [HolderRecord(**item) for item in cached]
        try:
            resp = self._em_get(
                _EM_DATACENTER_URL,
                params={
                    "reportName": "RPT_HOLDERNUM_DET",
                    "columns": "SECURITY_CODE,END_DATE,HOLD_NOTICE_DATE,HOLDER_NUM,HOLDER_NUM_RATIO",
                    "filter": f'(SECURITY_CODE="{code}")',
                    "pageNumber": "1",
                    "pageSize": "12",
                    "sortColumns": "END_DATE",
                    "sortTypes": "-1",
                    "source": "WEB",
                    "client": "WEB",
                },
            )
            rows = (resp.json().get("result") or {}).get("data") or []
            records: list[HolderRecord] = []
            for r in rows:
                notice_date = str(r.get("HOLD_NOTICE_DATE") or r.get("END_DATE") or "")[:10]
                end_date = str(r.get("END_DATE") or "")[:10]
                # PIT filter: only include holder counts already disclosed by `cutoff`
                if notice_date and notice_date > cutoff:
                    continue
                holder_num = int(self._safe_float(r.get("HOLDER_NUM")))
                if holder_num <= 0:
                    continue
                ratio = r.get("HOLDER_NUM_RATIO")
                records.append(
                    HolderRecord(
                        end_date=end_date,
                        holder_num=holder_num,
                        change_pct=round(float(ratio), 2) if ratio is not None else None,
                    )
                )
            out = records[:6]
            self.cache.set(cache_key, [rec.model_dump() for rec in out], ttl_seconds=self._market_day_ttl(is_hist))
            return out
        except Exception as exc:
            logger.warning("Holder count fetch failed for %s: %s", code, exc)
            warnings.append("股东户数数据暂时不可用")
            return []

    def _fetch_lockups(
        self,
        code: str,
        cutoff: str,
        is_hist: bool,
        warnings: list[str],
    ) -> list[LockupRecord]:
        cache_key = f"extras_lockups_v1:{code}:{cutoff if is_hist else 'latest'}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return [LockupRecord(**item) for item in cached]
        try:
            resp = self._em_get(
                _EM_DATACENTER_URL,
                params={
                    "reportName": "RPT_LIFT_STAGE",
                    "columns": "SECURITY_CODE,FREE_DATE,CURRENT_FREE_SHARES,FREE_RATIO,TOTAL_RATIO,FREE_SHARES_TYPE",
                    "filter": f'(SECURITY_CODE="{code}")',
                    "pageNumber": "1",
                    "pageSize": "15",
                    "sortColumns": "FREE_DATE",
                    "sortTypes": "-1",
                    "source": "WEB",
                    "client": "WEB",
                },
            )
            rows = (resp.json().get("result") or {}).get("data") or []
            cutoff_dt = datetime.strptime(cutoff, "%Y-%m-%d").date()
            window_start = (cutoff_dt - timedelta(days=30)).strftime("%Y-%m-%d")
            window_end = (cutoff_dt + timedelta(days=90)).strftime("%Y-%m-%d")
            records: list[LockupRecord] = []
            for r in rows:
                fdate = str(r.get("FREE_DATE") or "")[:10]
                if not fdate or not (window_start <= fdate <= window_end):
                    continue
                # Eastmoney RPT_LIFT_STAGE schema:
                # - CURRENT_FREE_SHARES: unlocked shares in 万股
                # - FREE_RATIO: decimal ratio (unlocked / float shares, e.g. 0.05 == 5.0%)
                shares_wan = round(self._safe_float(r.get("CURRENT_FREE_SHARES")), 2)
                ratio = r.get("FREE_RATIO")
                records.append(
                    LockupRecord(
                        free_date=fdate,
                        free_shares_wan=shares_wan,
                        free_ratio_pct=round(float(ratio) * 100.0, 2) if ratio is not None else None,
                        share_type=str(r.get("FREE_SHARES_TYPE") or ""),
                    )
                )
            out = sorted(records, key=lambda x: x.free_date)
            self.cache.set(cache_key, [rec.model_dump() for rec in out], ttl_seconds=self._market_day_ttl(is_hist))
            return out
        except Exception as exc:
            logger.warning("Lockup fetch failed for %s: %s", code, exc)
            warnings.append("限售解禁数据暂时不可用")
            return []

    def _fetch_dragon_tiger(
        self,
        code: str,
        cutoff: str,
        is_hist: bool,
        warnings: list[str],
    ) -> list[DragonTigerRecord]:
        cache_key = f"extras_lhb_v1:{code}:{cutoff if is_hist else 'latest'}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return [DragonTigerRecord(**item) for item in cached]
        try:
            resp = self._em_get(
                _EM_DATACENTER_URL,
                params={
                    "reportName": "RPT_DAILYBILLBOARD_DETAILSNEW",
                    "columns": "SECURITY_CODE,TRADE_DATE,EXPLANATION,BILLBOARD_NET_AMT,BILLBOARD_BUY_AMT,BILLBOARD_SELL_AMT",
                    "filter": f'(SECURITY_CODE="{code}")',
                    "pageNumber": "1",
                    "pageSize": "10",
                    "sortColumns": "TRADE_DATE",
                    "sortTypes": "-1",
                    "source": "WEB",
                    "client": "WEB",
                },
            )
            rows = (resp.json().get("result") or {}).get("data") or []
            cutoff_dt = datetime.strptime(cutoff, "%Y-%m-%d").date()
            since = (cutoff_dt - timedelta(days=45)).strftime("%Y-%m-%d")
            records: list[DragonTigerRecord] = []
            for r in rows:
                tdate = str(r.get("TRADE_DATE") or "")[:10]
                if not tdate or tdate > cutoff or tdate < since:
                    continue
                records.append(
                    DragonTigerRecord(
                        trade_date=tdate,
                        reason=str(r.get("EXPLANATION") or ""),
                        net_buy_wan=round(self._safe_float(r.get("BILLBOARD_NET_AMT")) / 1e4, 1),
                        buy_wan=round(self._safe_float(r.get("BILLBOARD_BUY_AMT")) / 1e4, 1),
                        sell_wan=round(self._safe_float(r.get("BILLBOARD_SELL_AMT")) / 1e4, 1),
                    )
                )
            out = records[:5]
            self.cache.set(cache_key, [rec.model_dump() for rec in out], ttl_seconds=self._market_day_ttl(is_hist))
            return out
        except Exception as exc:
            logger.warning("Dragon-tiger fetch failed for %s: %s", code, exc)
            warnings.append("龙虎榜数据暂时不可用")
            return []

    def _fetch_fund_flow(
        self,
        code: str,
        cutoff: str,
        is_hist: bool,
        warnings: list[str],
    ) -> tuple[float | None, float | None]:
        cache_key = f"extras_fflow_v1:{code}:{cutoff if is_hist else 'latest'}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached.get("ff_5d"), cached.get("ff_today")
        if time.time() < self._em_fflow_cooldown_until:
            warnings.append("主力资金流数据暂时不可用")
            return None, None
        try:
            resp = self._em_get(
                "https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get",
                params={
                    "lmt": "60",
                    "klt": "101",
                    "secid": get_em_secid(code),
                    "fields1": "f1,f2,f3,f7",
                    "fields2": "f51,f52,f53,f54,f55,f56",
                    "ut": _EM_UT,
                },
                timeout=10.0,
            )
            klines = (resp.json().get("data") or {}).get("klines") or []
            filtered = []
            for line in klines:
                parts = line.split(",")
                if len(parts) < 2:
                    continue
                d = parts[0][:10]
                if d <= cutoff:
                    filtered.append((d, self._safe_float(parts[1]) / 1e4))  # 万元
            if not filtered:
                self.cache.set(cache_key, {"ff_5d": None, "ff_today": None}, ttl_seconds=self._market_day_ttl(is_hist))
                return None, None
            last_5 = filtered[-5:]
            net_5d = round(sum(v for _, v in last_5), 1)
            today_val = round(filtered[-1][1], 1) if (not is_hist or filtered[-1][0] == cutoff) else None
            self.cache.set(cache_key, {"ff_5d": net_5d, "ff_today": today_val}, ttl_seconds=self._market_day_ttl(is_hist))
            return net_5d, today_val
        except Exception as exc:
            self._em_fflow_cooldown_until = time.time() + 300.0
            logger.warning("Fund flow fetch failed for %s (cooling down 5m): %s", code, exc)
            warnings.append("主力资金流数据暂时不可用")
            return None, None

    def fetch_daily_fund_flow_history(self, code: str) -> list[tuple[str, float]]:
        """Fetch maximum available daily main-force net inflow history from Eastmoney `fflow/daykline/get`.

        Live verification note: Eastmoney's public endpoint returns at most ~120 recent trading
        days (~6 months). Values are returned as `(YYYY-MM-DD, main_net_inflow_yuan)`.
        """
        cache_key = f"fflow_daily:{code}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return [(str(d), float(v)) for d, v in cached]

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                if attempt > 0:
                    time.sleep(1.0 * attempt + random.uniform(0.2, 0.6))
                with self._em_lock:
                    elapsed = time.time() - self._em_last_call
                    wait = max(self.config.em_min_interval, 0.6) - elapsed
                    if wait > 0:
                        time.sleep(wait + random.uniform(0.05, 0.2))
                    try:
                        resp = self._session.get(
                            "https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get",
                            params={
                                "lmt": "0",
                                "klt": "101",
                                "secid": get_em_secid(code),
                                "fields1": "f1,f2,f3,f7",
                                "fields2": "f51,f52,f53,f54,f55,f56",
                                "ut": _EM_UT,
                            },
                            headers={
                                "User-Agent": _UA,
                                "Referer": "https://data.eastmoney.com/",
                                "Connection": "close",
                            },
                            timeout=12.0,
                        )
                        resp.raise_for_status()
                    finally:
                        self._em_last_call = time.time()
                klines = (resp.json().get("data") or {}).get("klines") or []
                rows: list[tuple[str, float]] = []
                for line in klines:
                    parts = line.split(",")
                    if len(parts) < 2:
                        continue
                    d = parts[0][:10]
                    net_yuan = self._safe_float(parts[1], default=0.0)
                    if len(d) == 10:
                        rows.append((d, net_yuan))
                if rows:
                    self.cache.set(cache_key, [[d, v] for d, v in rows], ttl_seconds=3600 * 12)
                return rows
            except Exception as exc:
                last_exc = exc
        logger.warning("Daily fund flow history fetch failed for %s after 3 attempts: %s", code, last_exc)
        return []

    # ------------------------------------------------------------------
    # Batch 3: Capital Flow Radar (ETF Shares, CSI300/SSE50, Intraday 5m, LHB)
    # ------------------------------------------------------------------

    def fetch_sse_etf_shares_by_date(self, stat_date: str) -> dict[str, tuple[str, float]]:
        """Fetch official SSE daily ETF share counts for a specific YYYY-MM-DD date.

        Verified unit on SSE `COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L`:
        `TOT_VOL` is in 万份 (10,000 shares) -> divide by 10,000.0 for 亿份.
        Returns `{code: (stat_date, shares_yi)}`. Empty dict on non-trading days.
        """
        cache_key = f"sse_etf_shares:{stat_date}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return {str(k): (str(v[0]), float(v[1])) for k, v in cached.items()}

        try:
            resp = self._session.get(
                "https://query.sse.com.cn/commonQuery.do",
                params={
                    "sqlId": "COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L",
                    "STAT_DATE": stat_date,
                    "isPagination": "false",
                },
                headers={"Referer": "https://www.sse.com.cn/"},
                timeout=12.0,
            )
            resp.raise_for_status()
            rows = resp.json().get("result") or []
            out: dict[str, tuple[str, float]] = {}
            for row in rows:
                code = str(row.get("SEC_CODE") or "").strip()
                vol_wan = self._safe_float(row.get("TOT_VOL"), default=-1.0)
                dt = str(row.get("STAT_DATE") or stat_date)[:10]
                if code and vol_wan > 0:
                    out[code] = (dt, round(vol_wan / 10000.0, 4))
            today_dt = market_today()
            today_str = today_dt.strftime("%Y-%m-%d")
            if out:
                ttl = 3600 * 24 * 7 if stat_date < today_str else 1800
                self.cache.set(cache_key, {k: [v[0], v[1]] for k, v in out.items()}, ttl_seconds=ttl)
            else:
                # Only treat weekends or dates >= 3 calendar days old as confirmed non-trading days (24h).
                # Recent weekdays (today / yesterday / 2 days ago) may simply not be published yet -> 30m TTL.
                try:
                    req_dt = datetime.strptime(stat_date[:10], "%Y-%m-%d").date()
                except ValueError:
                    req_dt = today_dt
                days_ago = (today_dt - req_dt).days
                empty_ttl = 3600 * 24 if (req_dt.weekday() >= 5 or days_ago >= 3) else 1800
                self.cache.set(cache_key, {}, ttl_seconds=empty_ttl)
            return out
        except Exception as exc:
            logger.warning("SSE ETF shares fetch failed for %s: %s", stat_date, exc)
            return {}

    def fetch_szse_etf_share_latest(self, code: str) -> tuple[str | None, float | None, list[tuple[str, float]]]:
        """Fetch latest official SZSE ETF share count via CATALOGID=1945 & persist daily snapshot.

        Verified unit on SZSE CATALOGID=1945:
        `dqgm` is comma-formatted string in 万份 (10,000 shares) -> divide by 10,000.0 for 亿份.
        Because SZSE CATALOGID=1945 only serves the latest trading day, each fetched `(date, shares_yi)`
        is appended to a long-lived SQLite history map so 1d/5d deltas accumulate cleanly across days.
        """
        hist_key = f"szse_etf_share_hist:{code}"
        hist_map: dict[str, float] = dict(self.cache.get(hist_key) or {})

        snap_key = f"szse_etf_share_latest:{code}"
        cached_latest = self.cache.get(snap_key)
        stat_date: str | None = None
        shares_yi: float | None = None
        if cached_latest is not None:
            stat_date = cached_latest.get("date")
            shares_yi = cached_latest.get("shares_yi")
        else:
            try:
                resp = self._session.get(
                    "https://www.szse.cn/api/report/ShowReport/data",
                    params={
                        "SHOWTYPE": "JSON",
                        "CATALOGID": "1945",
                        "TABKEY": "tab1",
                        "txtQueryKeyAndJC": code,
                    },
                    headers={
                        "Referer": "https://www.szse.cn/market/product/list/etfList/index.html",
                        "X-Requested-With": "XMLHttpRequest",
                    },
                    timeout=12.0,
                )
                resp.raise_for_status()
                payload = resp.json()
                block = payload[0] if isinstance(payload, list) and payload else {}
                meta = block.get("metadata") or {}
                sub_date = str(meta.get("subname") or "").strip()[:10]
                for row in block.get("data") or []:
                    sys_key = str(row.get("sys_key") or "")
                    if code not in sys_key:
                        continue
                    dqgm_raw = str(row.get("dqgm") or "").replace(",", "").strip()
                    vol_wan = self._safe_float(dqgm_raw, default=-1.0)
                    if vol_wan > 0:
                        stat_date = sub_date or market_today().strftime("%Y-%m-%d")
                        shares_yi = round(vol_wan / 10000.0, 4)
                        break
                if stat_date and shares_yi is not None:
                    self.cache.set(snap_key, {"date": stat_date, "shares_yi": shares_yi}, ttl_seconds=1800)
                    hist_map[stat_date] = shares_yi
                    # Keep latest 30 distinct trading days
                    trimmed = dict(sorted(hist_map.items())[-30:])
                    hist_map = trimmed
                    self.cache.set(hist_key, hist_map, ttl_seconds=3600 * 24 * 365)
            except Exception as exc:
                logger.warning("SZSE ETF share fetch failed for %s: %s", code, exc)

        sorted_hist = [(d, float(v)) for d, v in sorted(hist_map.items())]
        if stat_date is None and sorted_hist:
            stat_date, shares_yi = sorted_hist[-1]
        return stat_date, shares_yi, sorted_hist

    def fetch_etf_quotes_and_flows(self, codes: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch latest price, change_pct, amount_yi, and secondary-market main net inflow for ETFs."""
        if not codes:
            return {}
        norm_codes = [c.strip() for c in codes if c.strip()]
        cache_key = "etf_quotes:" + ",".join(sorted(norm_codes))
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        secids = ",".join(get_em_secid(c) for c in norm_codes)
        out: dict[str, dict[str, Any]] = {}
        try:
            resp = self._em_get(
                "https://push2.eastmoney.com/api/qt/ulist.np/get",
                params={
                    "fltt": "2",
                    "secids": secids,
                    "fields": "f2,f3,f5,f6,f8,f10,f12,f14,f20,f21,f38,f39,f62,f164,f184",
                    "ut": _EM_UT,
                },
                timeout=10.0,
            )
            diff = (resp.json().get("data") or {}).get("diff") or []
            for item in diff:
                code = str(item.get("f12") or "").strip()
                if not code:
                    continue
                price = self._safe_float(item.get("f2"), default=0.0)
                out[code] = {
                    "code": code,
                    "name": str(item.get("f14") or code).strip(),
                    "price": round(price, 3) if price > 0 else None,
                    "change_pct": round(self._safe_float(item.get("f3")), 2),
                    "amount_yi": round(self._safe_float(item.get("f6")) / 1e8, 2),
                    "main_net_inflow_1d_yi": round(self._safe_float(item.get("f62")) / 1e8, 2),
                    "main_net_inflow_5d_yi": round(self._safe_float(item.get("f164")) / 1e8, 2),
                }
            if out:
                self.cache.set(cache_key, out, ttl_seconds=180)
        except Exception as exc:
            logger.warning("Eastmoney ETF quote fetch failed: %s", exc)
        return out

    def fetch_board_fund_flows(self, board_fs: str, max_pages: int = 4) -> list[dict[str, Any]]:
        """Fetch live/latest quote + 1d & 5d main-force fund flow for an Eastmoney index board.

        Verified boards: `b:BK0500` (沪深300, 300 stocks), `b:BK0611` (上证50, 50 stocks).
        Verified units on push2 clist:
        - f6 (amount), f20 (mcap), f21 (float mcap), f62 (1d net inflow), f164 (5d net inflow): 元 -> /1e8 = 亿元
        - f3 (change_pct), f8 (turnover_pct), f184 (1d inflow ratio), f165 (5d inflow ratio): %
        - f10 (volume_ratio): ratio (e.g. 1.44 = 1.44x)
        """
        cache_key = f"board_flow:{board_fs}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for page in range(1, max_pages + 1):
            try:
                resp = self._push2_clist_get(
                    params={
                        "pn": str(page),
                        "pz": "100",
                        "po": "1",
                        "np": "1",
                        "fltt": "2",
                        "invt": "2",
                        "fid": "f164",
                        "fs": board_fs,
                        "fields": "f12,f14,f2,f3,f6,f8,f10,f20,f21,f62,f184,f164,f165",
                        "ut": _EM_UT,
                    },
                    timeout=12.0,
                )
                diff = (resp.json().get("data") or {}).get("diff") or []
                if not diff:
                    break
                for item in diff:
                    code = str(item.get("f12") or "").strip()
                    price = self._safe_float(item.get("f2"), default=0.0)
                    if not (code.isdigit() and len(code) == 6) or code in seen or price <= 0:
                        continue
                    seen.add(code)
                    rows.append(
                        {
                            "code": code,
                            "name": str(item.get("f14") or code).strip(),
                            "price": round(price, 2),
                            "change_pct": round(self._safe_float(item.get("f3")), 2),
                            "amount_yi": round(self._safe_float(item.get("f6")) / 1e8, 2),
                            "turnover_pct": round(self._safe_float(item.get("f8")), 2),
                            "volume_ratio": round(self._safe_float(item.get("f10")), 2)
                            if item.get("f10") not in (None, "-", "")
                            else None,
                            "float_mcap_yi": round(self._safe_float(item.get("f21")) / 1e8, 1),
                            "main_net_inflow_1d_yi": round(self._safe_float(item.get("f62")) / 1e8, 2)
                            if item.get("f62") not in (None, "-")
                            else None,
                            "main_inflow_ratio_1d_pct": round(self._safe_float(item.get("f184")), 2)
                            if item.get("f184") not in (None, "-")
                            else None,
                            "main_net_inflow_5d_yi": round(self._safe_float(item.get("f164")) / 1e8, 2)
                            if item.get("f164") not in (None, "-")
                            else None,
                            "main_inflow_ratio_5d_pct": round(self._safe_float(item.get("f165")), 2)
                            if item.get("f165") not in (None, "-")
                            else None,
                            "source": "push2",
                        }
                    )
                if len(diff) < 100:
                    break
            except Exception as exc:
                logger.warning("Board fund flow fetch failed for %s page %d: %s", board_fs, page, exc)
                break

        # Tier-2 failover: Sina Market_Center (`hs300` / `zhishu_000016`) when Eastmoney push2 is down (502)
        if not rows:
            sina_node = {"b:BK0500": "hs300", "b:BK0611": "zhishu_000016"}.get(board_fs)
            if sina_node:
                rows = self._fetch_sina_hq_node(
                    node=sina_node,
                    sort="amount",
                    max_pages=max_pages if sina_node == "hs300" else 1,
                    page_size=80,
                )

        if rows:
            ttl = 180 if rows[0].get("source") == "push2" else 120
            self.cache.set(cache_key, rows, ttl_seconds=ttl)
        return rows

    def fetch_intraday_m5_bars(self, code: str, count: int = 240) -> list[dict[str, Any]]:
        """Fetch recent 5-minute intraday bars via Tencent `mkline` (cached 10m).

        Each full A-share session has 48 five-minute bars (`09:35..15:00`), so
        `count=240` covers ~5 recent trading days for late-30m volume comparison.
        """
        cache_key = f"m5:{code}:{count}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        t_sym = f"{get_market_prefix(code)}{code}"
        try:
            resp = self._session.get(
                "https://ifzq.gtimg.cn/appstock/app/kline/mkline",
                params={"param": f"{t_sym},m5,,{count}"},
                timeout=10.0,
            )
            resp.raise_for_status()
            raw_bars = ((resp.json().get("data") or {}).get(t_sym) or {}).get("m5") or []
            bars: list[dict[str, Any]] = []
            for row in raw_bars:
                if not isinstance(row, list) or len(row) < 6:
                    continue
                ts = str(row[0]).strip()
                if len(ts) < 12:
                    continue
                bars.append(
                    {
                        "ts": ts,
                        "date": f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}",
                        "hhmm": ts[8:12],
                        "open": self._safe_float(row[1]),
                        "close": self._safe_float(row[2]),
                        "high": self._safe_float(row[3]),
                        "low": self._safe_float(row[4]),
                        "volume": self._safe_float(row[5]),
                    }
                )
            if bars:
                self.cache.set(cache_key, bars, ttl_seconds=600)
            return bars
        except Exception as exc:
            logger.warning("Tencent m5 kline fetch failed for %s: %s", code, exc)
            return []

    def fetch_latest_dragon_tiger(self, limit: int = 80) -> tuple[str | None, list[dict[str, Any]]]:
        """Fetch latest-trading-day Dragon-Tiger Board rows from Eastmoney datacenter."""
        cache_key = f"lhb_latest:{limit}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached.get("trade_date"), cached.get("rows", [])

        try:
            resp = self._em_get(
                _EM_DATACENTER_URL,
                params={
                    "reportName": "RPT_DAILYBILLBOARD_DETAILSNEW",
                    "columns": "SECURITY_CODE,SECURITY_NAME_ABBR,TRADE_DATE,CLOSE_PRICE,CHANGE_RATE,TURNOVERRATE,BILLBOARD_NET_AMT,EXPLANATION",
                    "pageNumber": "1",
                    "pageSize": str(limit),
                    "sortColumns": "TRADE_DATE,BILLBOARD_NET_AMT",
                    "sortTypes": "-1,-1",
                    "source": "WEB",
                    "client": "WEB",
                },
                timeout=12.0,
            )
            raw = (resp.json().get("result") or {}).get("data") or []
            if not raw:
                return None, []
            latest_date = str(raw[0].get("TRADE_DATE") or "")[:10]
            by_code: dict[str, dict[str, Any]] = {}
            for r in raw:
                tdate = str(r.get("TRADE_DATE") or "")[:10]
                if tdate != latest_date:
                    continue
                code = str(r.get("SECURITY_CODE") or "").strip()
                if not (code.isdigit() and len(code) == 6):
                    continue
                net_yi = round(self._safe_float(r.get("BILLBOARD_NET_AMT")) / 1e8, 2)
                reason = str(r.get("EXPLANATION") or "").strip()
                if code not in by_code:
                    by_code[code] = {
                        "code": code,
                        "name": str(r.get("SECURITY_NAME_ABBR") or code).strip(),
                        "trade_date": latest_date,
                        "close": round(self._safe_float(r.get("CLOSE_PRICE")), 2),
                        "change_pct": round(self._safe_float(r.get("CHANGE_RATE")), 2),
                        "turnover_pct": round(self._safe_float(r.get("TURNOVERRATE")), 2),
                        "lhb_net_buy_yi": net_yi,
                        "reasons": [reason] if reason else [],
                    }
                else:
                    if reason and reason not in by_code[code]["reasons"]:
                        by_code[code]["reasons"].append(reason)
                    if abs(net_yi) > abs(by_code[code]["lhb_net_buy_yi"]):
                        by_code[code]["lhb_net_buy_yi"] = net_yi
            rows = [
                {
                    **v,
                    "reason": "；".join(v["reasons"][:2]),
                }
                for v in by_code.values()
            ]
            self.cache.set(cache_key, {"trade_date": latest_date, "rows": rows}, ttl_seconds=600)
            return latest_date, rows
        except Exception as exc:
            logger.warning("Latest dragon-tiger fetch failed: %s", exc)
            return None, []

    def fetch_high_turnover_movers(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch top A-share active high-turnover movers via Eastmoney push2 clist."""
        cache_key = f"high_turnover_movers:{limit}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            resp = self._push2_clist_get(
                params={
                    "pn": "1",
                    "pz": str(limit),
                    "po": "1",
                    "np": "1",
                    "fltt": "2",
                    "invt": "2",
                    "fid": "f8",
                    "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",
                    "fields": "f12,f14,f2,f3,f6,f8,f10,f20,f21,f62,f184,f164,f165",
                    "ut": _EM_UT,
                },
                timeout=12.0,
            )
            diff = (resp.json().get("data") or {}).get("diff") or []
            rows: list[dict[str, Any]] = []
            for item in diff:
                code = str(item.get("f12") or "").strip()
                price = self._safe_float(item.get("f2"), default=0.0)
                if not (code.isdigit() and len(code) == 6) or price <= 0:
                    continue
                rows.append(
                    {
                        "code": code,
                        "name": str(item.get("f14") or code).strip(),
                        "price": round(price, 2),
                        "change_pct": round(self._safe_float(item.get("f3")), 2),
                        "amount_yi": round(self._safe_float(item.get("f6")) / 1e8, 2),
                        "turnover_pct": round(self._safe_float(item.get("f8")), 2),
                        "volume_ratio": round(self._safe_float(item.get("f10")), 2)
                        if item.get("f10") not in (None, "-", "")
                        else None,
                        "float_mcap_yi": round(self._safe_float(item.get("f21")) / 1e8, 1),
                        "main_net_inflow_1d_yi": round(self._safe_float(item.get("f62")) / 1e8, 2)
                        if item.get("f62") not in (None, "-")
                        else None,
                        "main_net_inflow_5d_yi": round(self._safe_float(item.get("f164")) / 1e8, 2)
                        if item.get("f164") not in (None, "-")
                        else None,
                        "source": "push2",
                    }
                )
            if rows:
                self.cache.set(cache_key, rows, ttl_seconds=180)
                return rows
        except Exception as exc:
            logger.warning("High-turnover movers push2 fetch failed: %s", exc)

        # Tier-2 failover: Sina Market_Center sorted by turnoverratio
        fallback = self._fetch_sina_hq_node("hs_a", sort="turnoverratio", max_pages=1, page_size=min(limit, 80))
        if fallback:
            self.cache.set(cache_key, fallback, ttl_seconds=120)
        return fallback

    # ------------------------------------------------------------------
    # Batch 5: Industry / Concept Boards & Sector ETF Pool (Substitutes)
    # ------------------------------------------------------------------

    def fetch_stock_boards(self, code: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """Fetch Eastmoney F10 industry boards (rank 1..3) and precise concept boards (IS_PRECISE=='1').

        Returns `(industry_boards, concept_boards)` where each item is `{"code": "BKxxxx", "name": "..."}`.
        """
        cache_key = f"stock_boards:{code}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached.get("industry", []), cached.get("concept", [])

        industry: list[dict[str, str]] = []
        concept: list[dict[str, str]] = []
        try:
            resp = self._em_get(
                _EM_DATACENTER_URL,
                params={
                    "reportName": "RPT_F10_CORETHEME_BOARDTYPE",
                    "columns": "BOARD_CODE,BOARD_NAME,IS_PRECISE,BOARD_RANK,NEW_BOARD_CODE",
                    "filter": f'(SECURITY_CODE="{code}")',
                    "pageSize": "60",
                    "sortColumns": "BOARD_RANK",
                    "sortTypes": "1",
                    "source": "WEB",
                    "client": "WEB",
                },
                timeout=12.0,
            )
            rows = (resp.json().get("result") or {}).get("data") or []
            seen_ind: set[str] = set()
            seen_con: set[str] = set()
            for r in rows:
                bk = str(r.get("NEW_BOARD_CODE") or "").strip()
                name = str(r.get("BOARD_NAME") or "").strip()
                rank = int(self._safe_float(r.get("BOARD_RANK"), default=999))
                is_precise = str(r.get("IS_PRECISE") or "").strip()
                if not bk or not name:
                    continue
                if rank <= 3 and bk not in seen_ind:
                    seen_ind.add(bk)
                    industry.append({"code": bk, "name": name})
                elif is_precise == "1" and bk not in seen_con:
                    seen_con.add(bk)
                    concept.append({"code": bk, "name": name})
            if industry or concept:
                self.cache.set(cache_key, {"industry": industry, "concept": concept}, ttl_seconds=3600 * 24)
        except Exception as exc:
            logger.warning("F10 board membership fetch failed for %s: %s", code, exc)
        return industry, concept

    def fetch_board_members_lite(self, board_code: str, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch top liquid constituents of an Eastmoney board (`BKxxxx`) sorted by turnover.

        Failover chain:
        1. Eastmoney push2 clist (`push2.eastmoney.com` / `push2delay.eastmoney.com` with 5m cooldown on 5xx).
        2. Eastmoney Datacenter `RPT_F10_CORETHEME_BOARDTYPE` (`NEW_BOARD_CODE="BKxxxx"`)
           enriched & turnover-sorted via Tencent batch quote (`qt.gtimg.cn`).
        """
        cache_key = f"board_members_lite:{board_code}:{limit}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        rows: list[dict[str, Any]] = []
        try:
            resp = self._push2_clist_get(
                params={
                    "pn": "1",
                    "pz": str(min(limit, 100)),
                    "po": "1",
                    "np": "1",
                    "fltt": "2",
                    "invt": "2",
                    "fid": "f6",
                    "fs": f"b:{board_code}",
                    "fields": "f12,f14,f2,f3,f6,f8",
                    "ut": _EM_UT,
                },
                timeout=12.0,
            )
            diff = (resp.json().get("data") or {}).get("diff") or []
            for item in diff:
                c = str(item.get("f12") or "").strip()
                px = self._safe_float(item.get("f2"), default=0.0)
                if not (c.isdigit() and len(c) == 6) or px <= 0:
                    continue
                rows.append(
                    {
                        "code": c,
                        "name": str(item.get("f14") or c).strip(),
                        "price": round(px, 2),
                        "change_pct": round(self._safe_float(item.get("f3")), 2),
                        "amount_yi": round(self._safe_float(item.get("f6")) / 1e8, 2),
                        "turnover_pct": round(self._safe_float(item.get("f8")), 2),
                        "source": "push2",
                    }
                )
            if rows:
                self.cache.set(cache_key, rows, ttl_seconds=3600 * 6)
                return rows
        except Exception as exc:
            logger.warning("Board members push2 fetch failed for %s: %s", board_code, exc)

        # Tier-2 failover: Datacenter RPT_F10_CORETHEME_BOARDTYPE + Tencent batch quote
        try:
            resp_dc = self._em_get(
                _EM_DATACENTER_URL,
                params={
                    "reportName": "RPT_F10_CORETHEME_BOARDTYPE",
                    "columns": "SECURITY_CODE,SECURITY_NAME_ABBR",
                    "filter": f'(NEW_BOARD_CODE="{board_code}")',
                    "pageNumber": "1",
                    "pageSize": "180",
                    "source": "WEB",
                    "client": "WEB",
                },
                timeout=12.0,
            )
            dc_data = (resp_dc.json().get("result") or {}).get("data") or []
            dc_members: dict[str, str] = {}
            for item in dc_data:
                c = str(item.get("SECURITY_CODE") or "").strip()
                nm = str(item.get("SECURITY_NAME_ABBR") or c).strip()
                if c.isdigit() and len(c) == 6 and c not in dc_members:
                    dc_members[c] = nm
            if dc_members:
                quotes = self._fetch_tencent_batch_quotes(list(dc_members.keys()))
                for c, nm in dc_members.items():
                    q = quotes.get(c)
                    if q is not None:
                        rows.append({**q, "name": q.get("name") or nm, "source": "datacenter_tencent"})
                    else:
                        rows.append(
                            {
                                "code": c,
                                "name": nm,
                                "price": 0.0,
                                "change_pct": 0.0,
                                "amount_yi": 0.0,
                                "turnover_pct": 0.0,
                                "source": "datacenter_tencent",
                            }
                        )
                rows.sort(key=lambda x: float(x.get("amount_yi") or 0.0), reverse=True)
                rows = rows[:limit]
                if rows:
                    self.cache.set(cache_key, rows, ttl_seconds=3600 * 2)
        except Exception as exc:
            logger.warning("Board members datacenter fallback failed for %s: %s", board_code, exc)
        return rows

    def fetch_liquid_sector_etfs(self, max_pages: int = 3) -> list[dict[str, Any]]:
        """Fetch liquid A-share ETFs sorted by turnover (push2 -> Sina etf_hq_fund failover)."""
        cache_key = f"liquid_sector_etfs:{max_pages}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for page in range(1, max_pages + 1):
            try:
                resp = self._push2_clist_get(
                    params={
                        "pn": str(page),
                        "pz": "100",
                        "po": "1",
                        "np": "1",
                        "fltt": "2",
                        "invt": "2",
                        "fid": "f6",
                        "fs": "b:MK0021,b:MK0022,b:MK0023,b:MK0024",
                        "fields": "f12,f14,f2,f3,f6,f8",
                        "ut": _EM_UT,
                    },
                    timeout=12.0,
                )
                diff = (resp.json().get("data") or {}).get("diff") or []
                if not diff:
                    break
                for item in diff:
                    c = str(item.get("f12") or "").strip()
                    px = self._safe_float(item.get("f2"), default=0.0)
                    amt_yi = round(self._safe_float(item.get("f6")) / 1e8, 2)
                    if not (c.isdigit() and len(c) == 6) or c in seen or px <= 0:
                        continue
                    seen.add(c)
                    rows.append(
                        {
                            "code": c,
                            "name": str(item.get("f14") or c).strip(),
                            "price": round(px, 3),
                            "change_pct": round(self._safe_float(item.get("f3")), 2),
                            "amount_yi": amt_yi,
                            "turnover_pct": round(self._safe_float(item.get("f8")), 2),
                            "source": "push2",
                        }
                    )
                if len(diff) < 100:
                    break
            except Exception as exc:
                logger.warning("Liquid ETF list push2 page %d failed: %s", page, exc)
                break

        # Tier-2 failover: Sina Market_Center `etf_hq_fund` sorted by amount desc
        if not rows:
            rows = self._fetch_sina_hq_node("etf_hq_fund", sort="amount", max_pages=max_pages, page_size=80)

        if rows:
            ttl = 3600 * 6 if rows[0].get("source") == "push2" else 3600 * 2
            self.cache.set(cache_key, rows, ttl_seconds=ttl)
        return rows

    # ------------------------------------------------------------------
    # Batch 6: PIT Financial Statements, Historical Valuation & Consensus EPS
    # ------------------------------------------------------------------

    def _query_datacenter(
        self,
        report_name: str,
        code: str,
        columns: str = "ALL",
        sort_columns: str | None = None,
        sort_types: str = "-1",
        page_number: int = 1,
        page_size: int = 20,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        params: dict[str, str] = {
            "reportName": report_name,
            "columns": columns,
            "filter": f'(SECURITY_CODE="{code}")',
            "pageNumber": str(page_number),
            "pageSize": str(page_size),
            "source": "WEB",
            "client": "WEB",
        }
        if sort_columns:
            params["sortColumns"] = sort_columns
            params["sortTypes"] = sort_types
        resp = self._em_get(_EM_DATACENTER_URL, params=params, timeout=timeout)
        return resp.json()

    def fetch_financial_statements(
        self,
        code: str,
        as_of_date: str | None = None,
        max_periods: int = 8,
    ) -> list[dict[str, Any]]:
        """Fetch PIT-aligned financial periods strictly filtered by NOTICE_DATE <= as_of_date.

        Joins Eastmoney `RPT_F10_FINANCE_MAINFINADATA` (income/margins/ROE/EPS/BPS),
        `RPT_DMSK_FN_BALANCE` (debt ratio, current ratio), and `RPT_DMSK_FN_CASHFLOW`
        (operating cashflow). Never aligns by REPORT_DATE; rows without NOTICE_DATE are skipped.
        """
        cutoff = parse_as_of_date(as_of_date)
        cache_key = f"fin_raw_v1:{code}"
        raw_bundle = self.cache.get(cache_key)
        if raw_bundle is None:
            main_rows: list[dict[str, Any]] = []
            bal_rows: list[dict[str, Any]] = []
            cf_rows: list[dict[str, Any]] = []
            try:
                j1 = self._query_datacenter(
                    "RPT_F10_FINANCE_MAINFINADATA",
                    code,
                    columns=(
                        "REPORT_DATE,NOTICE_DATE,REPORT_DATE_NAME,TOTALOPERATEREVE,TOTALOPERATEREVETZ,"
                        "PARENTNETPROFIT,PARENTNETPROFITTZ,KCFJCXSYJLR,KCFJCXSYJLRTZ,"
                        "XSMLL,XSJLL,ROEJQ,EPSJB,BPS"
                    ),
                    sort_columns="REPORT_DATE",
                    page_size=24,
                )
                main_rows = (j1.get("result") or {}).get("data") or []
            except Exception as exc:
                logger.warning("Main financial fetch failed for %s: %s", code, exc)

            try:
                j2 = self._query_datacenter(
                    "RPT_DMSK_FN_BALANCE",
                    code,
                    columns="REPORT_DATE,NOTICE_DATE,DEBT_ASSET_RATIO,CURRENT_RATIO,TOTAL_ASSETS,TOTAL_EQUITY",
                    sort_columns="REPORT_DATE",
                    page_size=24,
                )
                bal_rows = (j2.get("result") or {}).get("data") or []
            except Exception as exc:
                logger.warning("Balance sheet fetch failed for %s: %s", code, exc)

            try:
                j3 = self._query_datacenter(
                    "RPT_DMSK_FN_CASHFLOW",
                    code,
                    columns="REPORT_DATE,NOTICE_DATE,NETCASH_OPERATE",
                    sort_columns="REPORT_DATE",
                    page_size=24,
                )
                cf_rows = (j3.get("result") or {}).get("data") or []
            except Exception as exc:
                logger.warning("Cashflow fetch failed for %s: %s", code, exc)

            raw_bundle = {"main": main_rows, "balance": bal_rows, "cashflow": cf_rows}
            if main_rows:
                self.cache.set(cache_key, raw_bundle, ttl_seconds=3600 * 12)

        def _norm_date(val: Any) -> str:
            s = str(val or "").strip()
            return s[:10] if len(s) >= 10 else ""

        bal_map: dict[str, dict[str, Any]] = {}
        for row in raw_bundle.get("balance") or []:
            nd = _norm_date(row.get("NOTICE_DATE"))
            rd = _norm_date(row.get("REPORT_DATE"))
            if not nd or not rd or nd > cutoff:
                continue
            if rd not in bal_map:
                bal_map[rd] = row

        cf_map: dict[str, dict[str, Any]] = {}
        for row in raw_bundle.get("cashflow") or []:
            nd = _norm_date(row.get("NOTICE_DATE"))
            rd = _norm_date(row.get("REPORT_DATE"))
            if not nd or not rd or nd > cutoff:
                continue
            if rd not in cf_map:
                cf_map[rd] = row

        all_periods: list[dict[str, Any]] = []
        raw_np_by_rd: dict[str, float] = {}
        raw_eq_by_rd: dict[str, float] = {}
        seen_rd: set[str] = set()
        for row in raw_bundle.get("main") or []:
            nd = _norm_date(row.get("NOTICE_DATE"))
            rd = _norm_date(row.get("REPORT_DATE"))
            if not nd or not rd or nd > cutoff or rd in seen_rd:
                continue
            seen_rd.add(rd)
            bal = bal_map.get(rd) or {}
            cf = cf_map.get(rd) or {}

            rev = self._safe_opt_float(row.get("TOTALOPERATEREVE"))
            np_val = self._safe_opt_float(row.get("PARENTNETPROFIT"))
            ded_val = self._safe_opt_float(row.get("KCFJCXSYJLR"))
            ocf_val = self._safe_opt_float(cf.get("NETCASH_OPERATE"))
            eq_val = self._safe_opt_float(bal.get("TOTAL_EQUITY"))

            if np_val is not None:
                raw_np_by_rd[rd] = np_val
            if eq_val is not None and eq_val > 0:
                raw_eq_by_rd[rd] = eq_val

            rev_yi = round(rev / 1e8, 2) if rev is not None else None
            np_yi = round(np_val / 1e8, 2) if np_val is not None else None
            ded_yi = round(ded_val / 1e8, 2) if ded_val is not None else None
            ocf_yi = round(ocf_val / 1e8, 2) if ocf_val is not None else None
            ocf_ratio: float | None = None
            if ocf_val is not None and np_val is not None and np_val > 0:
                ocf_ratio = round(ocf_val / np_val, 2)

            all_periods.append(
                {
                    "report_date": rd,
                    "notice_date": nd,
                    "report_name": str(row.get("REPORT_DATE_NAME") or rd).strip(),
                    "revenue_yi": rev_yi,
                    "revenue_yoy_pct": self._round_opt(row.get("TOTALOPERATEREVETZ"), 2),
                    "net_profit_yi": np_yi,
                    "net_profit_yoy_pct": self._round_opt(row.get("PARENTNETPROFITTZ"), 2),
                    "deduct_profit_yi": ded_yi,
                    "deduct_profit_yoy_pct": self._round_opt(row.get("KCFJCXSYJLRTZ"), 2),
                    "gross_margin_pct": self._round_opt(row.get("XSMLL"), 2),
                    "net_margin_pct": self._round_opt(row.get("XSJLL"), 2),
                    "roe_pct": self._round_opt(row.get("ROEJQ"), 2),
                    "roe_ttm_pct": None,
                    "roe_single_q_pct": None,
                    "ocf_yi": ocf_yi,
                    "ocf_to_net_profit": ocf_ratio,
                    "debt_ratio_pct": self._round_opt(bal.get("DEBT_ASSET_RATIO"), 2),
                    "current_ratio": self._round_opt(bal.get("CURRENT_RATIO"), 2),
                    "eps": self._round_opt(row.get("EPSJB"), 3),
                    "bps": self._round_opt(row.get("BPS"), 3),
                }
            )

        # Compute comparable ROE_TTM (trailing 12 months) and single-quarter ROE strictly from PIT-visible periods
        _prev_q_mmdd = {"06-30": "03-31", "09-30": "06-30", "12-31": "09-30"}
        for item in all_periods:
            rd = item["report_date"]
            if len(rd) != 10:
                continue
            yr = int(rd[:4])
            mmdd = rd[5:]
            cur_np = raw_np_by_rd.get(rd)
            cur_eq = raw_eq_by_rd.get(rd)

            # 1. ROE_TTM
            if mmdd == "12-31":
                if item["roe_pct"] is not None:
                    item["roe_ttm_pct"] = item["roe_pct"]
                elif cur_np is not None and cur_eq is not None:
                    prev_eq = raw_eq_by_rd.get(f"{yr - 1}-12-31")
                    avg_eq = (cur_eq + prev_eq) / 2.0 if prev_eq else cur_eq
                    if avg_eq > 0:
                        item["roe_ttm_pct"] = round(cur_np / avg_eq * 100.0, 2)
            else:
                prev_ann_rd = f"{yr - 1}-12-31"
                prev_same_rd = f"{yr - 1}-{mmdd}"
                if (
                    cur_np is not None
                    and prev_ann_rd in raw_np_by_rd
                    and prev_same_rd in raw_np_by_rd
                    and cur_eq is not None
                ):
                    np_ttm = cur_np + raw_np_by_rd[prev_ann_rd] - raw_np_by_rd[prev_same_rd]
                    prev_eq = raw_eq_by_rd.get(prev_same_rd)
                    avg_eq = (cur_eq + prev_eq) / 2.0 if prev_eq else cur_eq
                    if avg_eq > 0:
                        item["roe_ttm_pct"] = round(np_ttm / avg_eq * 100.0, 2)

            # 2. Single-quarter ROE
            if mmdd == "03-31":
                if item["roe_pct"] is not None:
                    item["roe_single_q_pct"] = item["roe_pct"]
                elif cur_np is not None and cur_eq is not None:
                    prev_eq = raw_eq_by_rd.get(f"{yr - 1}-12-31")
                    avg_eq = (cur_eq + prev_eq) / 2.0 if prev_eq else cur_eq
                    if avg_eq > 0:
                        item["roe_single_q_pct"] = round(cur_np / avg_eq * 100.0, 2)
            elif mmdd in _prev_q_mmdd and cur_np is not None and cur_eq is not None:
                prev_q_rd = f"{yr}-{_prev_q_mmdd[mmdd]}"
                if prev_q_rd in raw_np_by_rd:
                    np_q = cur_np - raw_np_by_rd[prev_q_rd]
                    prev_q_eq = raw_eq_by_rd.get(prev_q_rd)
                    avg_q_eq = (cur_eq + prev_q_eq) / 2.0 if prev_q_eq else cur_eq
                    if avg_q_eq > 0:
                        item["roe_single_q_pct"] = round(np_q / avg_q_eq * 100.0, 2)

        all_periods.sort(key=lambda x: x["report_date"], reverse=True)
        return all_periods[:max_periods]

    def fetch_financial_summary_lite(
        self,
        code: str,
        as_of_date: str | None = None,
        max_periods: int = 8,
    ) -> list[dict[str, Any]]:
        """Lightweight 1-call PIT financial summary for watchlist red-flag checks (cached 12h).

        If full `fin_raw_v1:{code}` is already cached, delegates to `fetch_financial_statements`
        for zero extra network calls. Otherwise fetches ONLY `RPT_F10_FINANCE_MAINFINADATA`
        (1 HTTP call instead of 3), using `ZCFZL` for debt ratio and `MGJYXJJE / EPSJB` for
        operating-cashflow-to-profit ratio, strictly filtered by `NOTICE_DATE <= as_of_date`.
        """
        cutoff = parse_as_of_date(as_of_date)
        if self.cache.get(f"fin_raw_v1:{code}") is not None:
            return self.fetch_financial_statements(code=code, as_of_date=cutoff, max_periods=max_periods)

        cache_key = f"fin_lite_v1:{code}"
        raw_rows = self.cache.get(cache_key)
        if raw_rows is None:
            try:
                j = self._query_datacenter(
                    "RPT_F10_FINANCE_MAINFINADATA",
                    code,
                    columns=(
                        "REPORT_DATE,NOTICE_DATE,REPORT_DATE_NAME,TOTALOPERATEREVE,TOTALOPERATEREVETZ,"
                        "PARENTNETPROFIT,PARENTNETPROFITTZ,KCFJCXSYJLR,KCFJCXSYJLRTZ,"
                        "XSMLL,XSJLL,ROEJQ,EPSJB,BPS,ZCFZL,MGJYXJJE"
                    ),
                    sort_columns="REPORT_DATE",
                    page_size=12,
                )
                raw_rows = (j.get("result") or {}).get("data") or []
                if raw_rows:
                    self.cache.set(cache_key, raw_rows, ttl_seconds=3600 * 24)
            except Exception as exc:
                logger.warning("Lite financial fetch failed for %s: %s", code, exc)
                raw_rows = []

        def _norm_d(val: Any) -> str:
            s = str(val or "").strip()
            return s[:10] if len(s) >= 10 else ""

        out: list[dict[str, Any]] = []
        seen_rd: set[str] = set()
        for r in raw_rows:
            nd, rd = _norm_d(r.get("NOTICE_DATE")), _norm_d(r.get("REPORT_DATE"))
            if not nd or not rd or nd > cutoff or rd in seen_rd:
                continue
            seen_rd.add(rd)
            rev = self._safe_opt_float(r.get("TOTALOPERATEREVE"))
            np_val = self._safe_opt_float(r.get("PARENTNETPROFIT"))
            ded_val = self._safe_opt_float(r.get("KCFJCXSYJLR"))
            eps_val = self._safe_opt_float(r.get("EPSJB"))
            ocf_ps = self._safe_opt_float(r.get("MGJYXJJE"))
            ocf_ratio: float | None = None
            ocf_yi: float | None = None
            if ocf_ps is not None and eps_val is not None and eps_val > 0 and np_val is not None and np_val > 0:
                ocf_ratio = round(ocf_ps / eps_val, 2)
                ocf_yi = round((np_val * (ocf_ps / eps_val)) / 1e8, 2)

            out.append(
                {
                    "report_date": rd,
                    "notice_date": nd,
                    "report_name": str(r.get("REPORT_DATE_NAME") or rd).strip(),
                    "revenue_yi": round(rev / 1e8, 2) if rev is not None else None,
                    "revenue_yoy_pct": self._round_opt(r.get("TOTALOPERATEREVETZ"), 2),
                    "net_profit_yi": round(np_val / 1e8, 2) if np_val is not None else None,
                    "net_profit_yoy_pct": self._round_opt(r.get("PARENTNETPROFITTZ"), 2),
                    "deduct_profit_yi": round(ded_val / 1e8, 2) if ded_val is not None else None,
                    "deduct_profit_yoy_pct": self._round_opt(r.get("KCFJCXSYJLRTZ"), 2),
                    "gross_margin_pct": self._round_opt(r.get("XSMLL"), 2),
                    "net_margin_pct": self._round_opt(r.get("XSJLL"), 2),
                    "roe_pct": self._round_opt(r.get("ROEJQ"), 2),
                    "ocf_yi": ocf_yi,
                    "ocf_to_net_profit": ocf_ratio,
                    "debt_ratio_pct": self._round_opt(r.get("ZCFZL"), 2),
                    "current_ratio": None,
                    "eps": self._round_opt(r.get("EPSJB"), 3),
                    "bps": self._round_opt(r.get("BPS"), 3),
                }
            )
            if len(out) >= max_periods:
                break

        out.sort(key=lambda x: x["report_date"], reverse=True)
        return out

    def fetch_valuation_history(
        self,
        code: str,
        as_of_date: str | None = None,
        years: int = 5,
    ) -> list[dict[str, Any]]:
        """Fetch official daily historical PE_TTM / PB_MRQ / PS_TTM from Eastmoney RPT_VALUEANALYSIS_DET.

        Strictly PIT-filtered to `TRADE_DATE <= as_of_date` within the trailing `years` window.
        Returns rows sorted chronologically ascending (`date` asc).
        """
        cutoff = parse_as_of_date(as_of_date)
        cutoff_dt = datetime.strptime(cutoff, "%Y-%m-%d").date()
        start_str = (cutoff_dt - timedelta(days=int(years * 366))).strftime("%Y-%m-%d")

        cache_key = f"val_hist_v2:{code}"
        all_rows: list[dict[str, Any]] | None = self.cache.get(cache_key)
        if all_rows is None:
            all_rows = []
            seen_dates: set[str] = set()
            for page in range(1, 6):  # up to 2,500 trading days (~10 years)
                try:
                    j = self._query_datacenter(
                        "RPT_VALUEANALYSIS_DET",
                        code,
                        columns=(
                            "TRADE_DATE,CLOSE_PRICE,PE_TTM,PB_MRQ,PS_TTM,PCF_OCF_TTM,"
                            "TOTAL_MARKET_CAP,NOTLIMITED_MARKETCAP_A,BOARD_NAME"
                        ),
                        sort_columns="TRADE_DATE",
                        page_number=page,
                        page_size=500,
                    )
                    res = j.get("result") or {}
                    data = res.get("data") or []
                    if not data:
                        break
                    for item in data:
                        dt = str(item.get("TRADE_DATE") or "")[:10]
                        if len(dt) != 10 or dt in seen_dates:
                            continue
                        seen_dates.add(dt)
                        mcap = self._safe_opt_float(item.get("TOTAL_MARKET_CAP"))
                        float_mcap_a = self._safe_opt_float(item.get("NOTLIMITED_MARKETCAP_A"))
                        all_rows.append(
                            {
                                "date": dt,
                                "close": self._round_opt(item.get("CLOSE_PRICE"), 2),
                                "pe_ttm": self._round_opt(item.get("PE_TTM"), 3),
                                "pb_mrq": self._round_opt(item.get("PB_MRQ"), 3),
                                "ps_ttm": self._round_opt(item.get("PS_TTM"), 3),
                                "pcf_ocf_ttm": self._round_opt(item.get("PCF_OCF_TTM"), 3),
                                "total_mcap_yi": round(mcap / 1e8, 2) if mcap is not None else None,
                                "float_mcap_a_yi": round(float_mcap_a / 1e8, 2) if float_mcap_a is not None else None,
                                "board_name": str(item.get("BOARD_NAME") or "").strip(),
                            }
                        )
                    total_pages = int(res.get("pages") or 1)
                    if page >= total_pages or len(data) < 500:
                        break
                    # Stop once we have covered at least 6 years back from today (or earlier than start_str)
                    oldest_dt = all_rows[-1]["date"]
                    six_yr_ago = (market_today() - timedelta(days=366 * 6)).strftime("%Y-%m-%d")
                    if oldest_dt <= min(start_str, six_yr_ago):
                        break
                except Exception as exc:
                    logger.warning("Valuation history page %d failed for %s: %s", page, code, exc)
                    break
            if all_rows:
                all_rows.sort(key=lambda x: x["date"])
                self.cache.set(cache_key, all_rows, ttl_seconds=3600 * 12)

        filtered = [r for r in all_rows if start_str <= r["date"] <= cutoff]
        filtered.sort(key=lambda x: x["date"])
        return filtered

    def fetch_consensus_eps(
        self,
        code: str,
        as_of_date: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch current institutional consensus EPS snapshot from Eastmoney RPT_WEB_RESPREDICT.

        Strict PIT guard: returns None on historical dates because RPT_WEB_RESPREDICT has no
        historical snapshot timestamp and would otherwise leak future analyst estimates.
        """
        cutoff = parse_as_of_date(as_of_date)
        if is_historical_date(cutoff):
            return None

        cache_key = f"consensus_eps_v1:{code}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached if cached else None

        try:
            j = self._query_datacenter(
                "RPT_WEB_RESPREDICT",
                code,
                columns=(
                    "SECURITY_CODE,SECURITY_NAME_ABBR,RATING_ORG_NUM,RATING_BUY_NUM,RATING_ADD_NUM,"
                    "RATING_NEUTRAL_NUM,YEAR1,YEAR_MARK1,EPS1,YEAR2,YEAR_MARK2,EPS2,"
                    "YEAR3,YEAR_MARK3,EPS3,YEAR4,YEAR_MARK4,EPS4,INDUSTRY_BOARD"
                ),
                page_size=2,
            )
            data = (j.get("result") or {}).get("data") or []
            if not data:
                self.cache.set(cache_key, {}, ttl_seconds=3600 * 6)
                return None
            row = data[0]
            items: list[dict[str, Any]] = []
            for idx in (1, 2, 3, 4):
                yr = row.get(f"YEAR{idx}")
                mark = str(row.get(f"YEAR_MARK{idx}") or "").strip().upper()
                eps_val = self._safe_opt_float(row.get(f"EPS{idx}"))
                if yr is not None and mark in ("A", "E") and eps_val is not None:
                    items.append({"year": int(yr), "year_mark": mark, "eps": round(eps_val, 3)})
            out = {
                "org_count": int(self._safe_float(row.get("RATING_ORG_NUM"), 0.0)),
                "buy_count": int(self._safe_float(row.get("RATING_BUY_NUM"), 0.0)),
                "add_count": int(self._safe_float(row.get("RATING_ADD_NUM"), 0.0)),
                "neutral_count": int(self._safe_float(row.get("RATING_NEUTRAL_NUM"), 0.0)),
                "industry_board": str(row.get("INDUSTRY_BOARD") or "").strip(),
                "items": items,
            }
            self.cache.set(cache_key, out, ttl_seconds=3600 * 6)
            return out
        except Exception as exc:
            logger.warning("Consensus EPS fetch failed for %s: %s", code, exc)
            return None

    @staticmethod
    def _safe_opt_float(val: Any) -> float | None:
        if val is None or val == "" or val == "-":
            return None
        try:
            f = float(val)
            return None if (pd.isna(f) or not pd.notna(f)) else f
        except (TypeError, ValueError):
            return None

    @classmethod
    def _round_opt(cls, val: Any, ndigits: int = 2) -> float | None:
        f = cls._safe_opt_float(val)
        return round(f, ndigits) if f is not None else None

    @staticmethod
    def _safe_float(val: Any, default: float = 0.0) -> float:
        if val is None or val == "" or val == "-":
            return default
        try:
            f = float(val)
            return default if (pd.isna(f) or not pd.notna(f)) else f
        except (TypeError, ValueError):
            return default
