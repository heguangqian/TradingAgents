"""Point-in-time A-share data vendor for the TradingAgents overlay study.

Everything this vendor serves comes from two frozen sources decided by the
qtrader study (see ``dev-docs/handoff-20261119-tradingagents.md``):

* qlib daily OHLCV (``~/.qlib/qlib_data/cn_data_all_stock_daily``)
* ``persistence/research/trading_agents_overlay/pit/curated/*.parquet``

No network calls. Every dated lookup is filtered by ``known_at`` so a run on a
historical trade date can only see what was knowable at that date's close.
Registered under the vendor name ``qtrader_pit`` in ``dataflows/router.py``.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from tradingagents.dataflows.errors import NoMarketDataError

CURATED = Path(os.getenv(
    "QTRADER_PIT_DIR",
    "/home/hgq/qtrader/persistence/research/trading_agents_overlay/pit/curated",
))
DECISION_TOD = "15:00:00"

_FRAMES: dict[str, pd.DataFrame] = {}

INDICATORS = (
    "close_10_ema", "close_50_sma", "close_200_sma", "rsi", "boll",
    "boll_ub", "boll_lb", "macd", "macds", "macdh", "atr", "vwma", "mfi",
)


def _table(name: str) -> pd.DataFrame:
    if name not in _FRAMES:
        path = CURATED / f"{name}.parquet"
        if not path.exists():
            raise NoMarketDataError(name, name, f"missing curated table {path}")
        _FRAMES[name] = pd.read_parquet(path)
    return _FRAMES[name]


def to_qlib_symbol(ticker: str) -> str:
    """``600519.SS`` / ``600519.SH`` / ``SH600519`` -> ``SH600519``."""
    t = ticker.strip().upper()
    if t[:2] in ("SH", "SZ", "BJ") and t[2:].isdigit():
        return t
    if "." in t:
        code, suffix = t.split(".", 1)
        market = {"SS": "SH", "SH": "SH", "SZ": "SZ", "BJ": "BJ"}.get(suffix)
        if market is None:
            raise NoMarketDataError(ticker, ticker, f"unsupported exchange suffix {suffix}")
        return f"{market}{code.zfill(6)}"
    raise NoMarketDataError(ticker, ticker, "symbol must look like 600519.SS or SH600519")


def _cutoff(date: str) -> str:
    return f"{date} {DECISION_TOD}"


def _load_prices(symbol: str, start: str, end: str) -> pd.DataFrame:
    px = _table("prices")
    sub = px[(px["symbol"] == symbol) & (px["date"] >= start) & (px["date"] <= end)]
    if sub.empty:
        raise NoMarketDataError(symbol, symbol, f"no OHLCV {start}..{end}")
    out = sub.rename(columns={"date": "Date", "open": "Open", "high": "High",
                             "low": "Low", "close": "Close", "volume": "Volume"})
    out = out[["Date", "Open", "High", "Low", "Close", "Volume"]]
    return out.sort_values("Date").reset_index(drop=True)


def get_stock_data(symbol: str, start_date: str, end_date: str) -> str:
    qsymbol = to_qlib_symbol(symbol)
    df = _load_prices(qsymbol, start_date, end_date)
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    return df.to_csv(index=False)


def get_indicators(symbol: str, indicator: str, curr_date: str, look_back_days: int) -> str:
    from stockstats import wrap

    if indicator not in INDICATORS:
        raise ValueError(f"Indicator {indicator} is not supported. Please choose from: {list(INDICATORS)}")
    qsymbol = to_qlib_symbol(symbol)
    start = (datetime.strptime(curr_date, "%Y-%m-%d")
             - timedelta(days=max(look_back_days + 260, 320))).strftime("%Y-%m-%d")
    df = _load_prices(qsymbol, start, curr_date)
    stock = wrap(df.copy())
    stock[indicator]
    stock["Date"] = pd.to_datetime(stock["Date"]).dt.strftime("%Y-%m-%d")
    before = (datetime.strptime(curr_date, "%Y-%m-%d")
              - timedelta(days=look_back_days)).strftime("%Y-%m-%d")
    window = stock[stock["Date"] >= before]
    lines = [f"{r['Date']}: {'N/A' if pd.isna(r[indicator]) else r[indicator]}"
             for _, r in window.iterrows()]
    return (f"## {indicator} values from {before} to {curr_date}:\n\n"
            + "\n".join(lines))


def _latest_financials(symbol: str, curr_date: str) -> dict | None:
    fin = _table("financials")
    sub = fin[(fin["symbol"] == symbol) & (fin["known_at"] <= _cutoff(curr_date))]
    if sub.empty:
        return None
    row = sub.sort_values("known_at").iloc[-1]
    return {k: (None if pd.isna(v) else v) for k, v in row.items()}


def _status_row(symbol: str, curr_date: str) -> dict | None:
    status = _table("status")
    sub = status[(status["symbol"] == symbol) & (status["known_at"] <= _cutoff(curr_date))]
    if sub.empty:
        return None
    row = sub.sort_values("known_at").iloc[-1]
    return {k: (None if pd.isna(v) else v) for k, v in row.items()}


def _industry(symbol: str, curr_date: str) -> str:
    ind = _table("industry")
    sub = ind[(ind["symbol"] == symbol) & (ind["in_date"] <= curr_date)
              & (ind["out_date"].isna() | (ind["out_date"] >= curr_date))]
    if sub.empty:
        return ""
    row = sub.sort_values("in_date").iloc[-1]
    return f"{row['l1_name']} / {row['l2_name']}"


def get_fundamentals(ticker: str, curr_date: str) -> str:
    symbol = to_qlib_symbol(ticker)
    fin = _latest_financials(symbol, curr_date)
    status = _status_row(symbol, curr_date)
    if fin is None and status is None:
        raise NoMarketDataError(ticker, symbol, f"no fundamentals on or before {curr_date}")
    lines = [f"# PIT fundamentals for {ticker} as of {curr_date} close", ""]
    if status:
        lines += [f"- name: {status.get('name')}", f"- industry (daily): {status.get('industry')}",
                  f"- SW industry: {_industry(symbol, curr_date)}",
                  f"- ST flag: {status.get('is_st')}", f"- PE: {status.get('pe')}",
                  f"- PB: {status.get('pb')}", ""]
    if fin:
        lines += [f"Report period {fin.get('end_date')} announced {fin.get('ann_date')} "
                  f"(first usable {fin.get('known_at')})", ""]
        for key, label in (
            ("roe", "ROE (%)"), ("netprofit_yoy", "net profit YoY (%)"),
            ("debt_to_assets", "debt/assets (%)"), ("ocf_to_or", "OCF/revenue (%)"),
            ("grossprofit_margin", "gross margin (%)"), ("revenue", "revenue"),
            ("n_income_attr_p", "net income attributable"),
        ):
            lines.append(f"- {label}: {fin.get(key)}")
    return "\n".join(lines)


def get_income_statement(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    symbol = to_qlib_symbol(ticker)
    fin = _latest_financials(symbol, curr_date)
    if fin is None:
        raise NoMarketDataError(ticker, symbol, f"no income statement on or before {curr_date}")
    return (f"# PIT income snapshot for {ticker} ({freq}), announced {fin.get('ann_date')}\n"
            f"- revenue: {fin.get('revenue')}\n"
            f"- total_revenue: {fin.get('total_revenue')}\n"
            f"- operating profit: {fin.get('operate_profit')}\n"
            f"- net income attributable: {fin.get('n_income_attr_p')}\n")


def get_balance_sheet(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    return ("DATA_UNAVAILABLE: A-share balance-sheet lines are not materialised in "
            "the frozen PIT snapshot. Use the debt/assets ratio from get_fundamentals "
            "and do not fabricate line items.")


def get_cashflow(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    return ("DATA_UNAVAILABLE: A-share cash-flow lines are not materialised in the "
            "frozen PIT snapshot. Use OCF/revenue from get_fundamentals and do not "
            "fabricate line items.")


def _event_lines(symbol: str, start: str, end: str, limit: int) -> list[str]:
    events = _table("events")
    sub = events[(events["symbol"] == symbol)
                 & (events["ann_date"] >= start) & (events["ann_date"] <= end)
                 & (events["known_at"] <= _cutoff(end))]
    sub = sub.sort_values("ann_date").tail(limit)
    return [f"- {r['ann_date']} [{r['event']}] {r['title']}" for _, r in sub.iterrows()]


def _announcement_lines(symbol: str, start: str, end: str, limit: int) -> list[str]:
    ann = _table("announcements")
    sub = ann[(ann["symbol"] == symbol)
              & (ann["ann_date"] >= start) & (ann["ann_date"] <= end)
              & (ann["known_at"] <= _cutoff(end))]
    sub = sub.sort_values("ann_date").tail(limit)
    return [f"- {r['ann_date']} [{r['type']}] {r['title']}" for _, r in sub.iterrows()]


def get_news(ticker: str, start_date: str, end_date: str) -> str:
    symbol = to_qlib_symbol(ticker)
    start = (datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=30)).strftime("%Y-%m-%d")
    start = max(start, start_date)
    lines = _announcement_lines(symbol, start, end_date, 20)
    lines += _event_lines(symbol, start, end_date, 10)
    if not lines:
        return f"No company announcements or events for {ticker} between {start} and {end_date}."
    return "\n".join(lines)


def get_global_news(curr_date: str, look_back_days: int = 7, limit: int = 10) -> str:
    news = _table("news")
    start = (datetime.strptime(curr_date, "%Y-%m-%d")
             - timedelta(days=max(1, look_back_days))).strftime("%Y-%m-%d")
    sub = news[(news["known_at"] >= f"{start} 00:00:00")
               & (news["known_at"] <= _cutoff(curr_date))]
    sub = sub.sort_values("known_at").tail(limit)
    if sub.empty:
        return f"No market news in the frozen snapshot for {start}..{curr_date}."
    return "\n".join(f"- {r['pub_time']} [{r['src']}] {r['title']}" for _, r in sub.iterrows())


def get_insider_transactions(ticker: str, curr_date: str | None = None) -> str:
    symbol = to_qlib_symbol(ticker)
    events = _table("events")
    sub = events[(events["symbol"] == symbol) & (events["event"] == "holdertrade")]
    if curr_date:
        sub = sub[(sub["ann_date"] <= curr_date) & (sub["known_at"] <= _cutoff(curr_date))]
    if sub.empty:
        return f"No insider/holder transactions for {ticker} in the snapshot."
    sub = sub.sort_values("ann_date").tail(20)
    return "\n".join(f"- {r['ann_date']} {r['title']}" for _, r in sub.iterrows())


def get_macro_indicators(indicator: str, curr_date: str, look_back_days: int = 365) -> str:
    return ("DATA_UNAVAILABLE: macro indicators (FRED) are not part of the frozen "
            "A-share snapshot. Do not fabricate macro values; rely on the market "
            "news titles supplied by get_global_news.")


def get_prediction_markets(topic: str, limit: int = 10) -> str:
    return ("DATA_UNAVAILABLE: prediction markets (Polymarket) are not part of the "
            "frozen A-share snapshot. Do not fabricate implied probabilities.")


def build_verified_market_snapshot(symbol: str, as_of_date: str,
                                   look_back_days: int = 30,
                                   indicators=None) -> str:
    """Deterministic OHLCV + indicator snapshot, same shape as the Yahoo vendor."""
    from stockstats import wrap

    qsymbol = to_qlib_symbol(symbol)
    start = (datetime.strptime(as_of_date, "%Y-%m-%d") - timedelta(days=400)).strftime("%Y-%m-%d")
    df = _load_prices(qsymbol, start, as_of_date)
    latest = df.iloc[-1]
    stock = wrap(df.copy())
    selected = tuple(indicators or INDICATORS)
    latest["Date"] = pd.Timestamp(latest["Date"]).strftime("%Y-%m-%d")
    lines = [f"# Verified market snapshot: {symbol} as of {as_of_date}",
             "",
             "Latest OHLCV row on or before the trade date:",
             f"- Date: {latest['Date']}",
             f"- Open: {latest['Open']:.4f}",
             f"- High: {latest['High']:.4f}",
             f"- Low: {latest['Low']:.4f}",
             f"- Close: {latest['Close']:.4f}",
             f"- Volume: {latest['Volume']:.0f}",
             "",
             "Indicators on the latest row:"]
    for ind in selected:
        stock[ind]
        value = stock[ind].iloc[-1]
        lines.append(f"- {ind}: {'N/A' if pd.isna(value) else value}")
    closes = df.tail(look_back_days)[["Date", "Close"]].copy()
    closes["Date"] = pd.to_datetime(closes["Date"]).dt.strftime("%Y-%m-%d")
    lines += ["", f"Recent closes ({len(closes)} rows):"]
    lines += [f"- {r['Date']}: {r['Close']:.4f}" for _, r in closes.iterrows()]
    return "\n".join(lines)
