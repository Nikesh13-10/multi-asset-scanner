#!/usr/bin/env python3
"""
Multi-Asset Swing, Long-Term & Early BOSS Scanner + Telegram Alerts
Markets: ~194 Indian Stocks (Large/Mid/Liquid Small Cap NSE), 8 Commodities, 20 Crypto (Binance)
Timeframes: Swing (1d), Long-Term (1w, 1m), Early BOSS (D+W+M)
Signals: BUY + SELL + Trend Reversal / SL Hit alerts.
Features:
  - Auto-selects Today's Closed Candle (-1) for NSE after 15:35 IST / weekends, and -2 during live hours.
  - Lazy-loads NSE fundamentals ONLY for stocks passing 1W technicals (~25-35s full scan).
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

try:
    import yfinance as yf
except ImportError:
    yf = None

IST = timezone(timedelta(hours=5, minutes=30))
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "scanner_config.json"
STATE_FILE = BASE_DIR / "scanner_state.json"
FUNDAMENTALS_CACHE_FILE = BASE_DIR / "fundamentals_cache.json"

COMMODITY_LABELS = {
    "GC=F": "GOLD (COMEX)",
    "SI=F": "SILVER (COMEX)",
    "CL=F": "CRUDE OIL (WTI)",
    "BZ=F": "BRENT CRUDE",
    "NG=F": "NATURAL GAS",
    "HG=F": "COPPER",
    "PL=F": "PLATINUM",
    "PA=F": "PALLADIUM",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("multi_scanner")


# ---------------------------------------------------------------------------
# Pure Pandas / NumPy Technical Indicators
# ---------------------------------------------------------------------------

def calc_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def calc_bollinger_bands(
    close: pd.Series, period: int = 20, std_dev: float = 2.0
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std(ddof=0)
    return mid, mid + std_dev * std, mid - std_dev * std


def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, rsi)
    rsi = np.where((avg_gain == 0) & (avg_loss > 0), 0.0, rsi)
    return pd.Series(rsi, index=close.index).fillna(50.0)


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def get_daily_eval_offset(df_daily: Optional[pd.DataFrame], market: str, include_live: bool = False) -> int:
    """
    Returns -1 when the latest daily candle is already closed (or include_live=True),
    and -2 when the latest daily candle is still forming live.
    """
    if include_live:
        return -1
    if market == "NSE" and df_daily is not None and not df_daily.empty:
        now_ist = datetime.now(IST)
        last_date = df_daily.index[-1].date()
        is_weekend = now_ist.weekday() >= 5
        after_close = now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 35)
        if is_weekend or after_close or last_date < now_ist.date():
            return -1
    return -2


def passes_nse_liquidity(
    df_daily: pd.DataFrame, min_price: float, min_turnover_inr: float, eval_idx: int = -1
) -> bool:
    """Filters out illiquid micro-cap / circuit-locked traps."""
    if df_daily is None or len(df_daily) < 22:
        return False
    close = float(df_daily["Close"].iloc[eval_idx])
    if close < min_price:
        return False
    end_pos = len(df_daily) + eval_idx + 1 if eval_idx < 0 else eval_idx + 1
    start_pos = max(0, end_pos - 20)
    avg_turnover = float((df_daily["Close"] * df_daily["Volume"]).iloc[start_pos:end_pos].mean())
    return avg_turnover >= min_turnover_inr


# ---------------------------------------------------------------------------
# Signal Evaluation Engine
# ---------------------------------------------------------------------------

def evaluate_swing_daily(df: pd.DataFrame, eval_idx: int = -2) -> Optional[Dict]:
    """Swing (1D) BUY & SELL confirmation at eval_idx (-1 or -2)."""
    if df is None or len(df) < 210:
        return None

    data = df.copy()
    data["ema20"] = calc_ema(data["Close"], 20)
    data["ema50"] = calc_ema(data["Close"], 50)
    data["ema200"] = calc_ema(data["Close"], 200)
    data["rsi"] = calc_rsi(data["Close"], 14)
    data["atr"] = calc_atr(data, 14)
    data["vol_avg20"] = data["Volume"].rolling(20).mean()
    data["high20"] = data["High"].rolling(20).max().shift(1)
    data["low20"] = data["Low"].rolling(20).min().shift(1)

    row = data.iloc[eval_idx]
    ema20_prev = float(data["ema20"].iloc[eval_idx - 3])
    ts = str(data.index[eval_idx])[:10]

    if pd.isna(row["vol_avg20"]) or row["vol_avg20"] <= 0 or pd.isna(row["high20"]):
        return None

    close = float(row["Close"])
    ema20, ema50, ema200 = float(row["ema20"]), float(row["ema50"]), float(row["ema200"])
    rsi = float(row["rsi"])
    atr = float(row["atr"])
    vol_ratio = float(row["Volume"] / row["vol_avg20"])
    near_ema20 = abs(close - ema20) / ema20 <= 0.025

    buy_trigger = close >= float(row["high20"]) or (near_ema20 and close > float(row["Open"]))
    sell_trigger = close <= float(row["low20"]) or (near_ema20 and close < float(row["Open"]))

    buy_cond = (
        close > ema50 > ema200
        and ema20 > ema20_prev
        and 55.0 <= rsi <= 72.0
        and vol_ratio >= 1.5
        and buy_trigger
    )
    sell_cond = (
        close < ema50 < ema200
        and ema20 < ema20_prev
        and 28.0 <= rsi <= 45.0
        and vol_ratio >= 1.5
        and sell_trigger
    )

    if not buy_cond and not sell_cond:
        return None

    direction = "BUY" if buy_cond else "SELL"
    sl = round(close - 2.0 * atr, 4) if direction == "BUY" else round(close + 2.0 * atr, 4)
    risk = abs(close - sl)
    target = round(close + 2.5 * risk, 4) if direction == "BUY" else round(close - 2.5 * risk, 4)
    setup_tag = (
        "20D High Breakout" if (direction == "BUY" and close >= float(row["high20"]))
        else "20D Low Breakdown" if (direction == "SELL" and close <= float(row["low20"]))
        else "20 EMA Pullback/Rejection"
    )

    return {
        "mode": "SWING",
        "timeframe": "1d",
        "direction": direction,
        "candle_ts": ts,
        "price": round(close, 4),
        "sl": sl,
        "target": target,
        "rsi": round(rsi, 1),
        "vol_ratio": round(vol_ratio, 2),
        "reason": f"{setup_tag} + EMA 50/200 Aligned + RSI {rsi:.1f} + Vol {vol_ratio:.1f}x",
    }


def evaluate_long_term(
    df: pd.DataFrame, tf: str, fundamentals: Optional[Dict] = None, eval_idx: int = -2
) -> Optional[Dict]:
    """Long-Term (1w, 1m) Stage 2 BUY & Stage 4 SELL/Exit confirmation."""
    if df is None or len(df) < 55:
        return None

    data = df.copy()
    data["ema20"] = calc_ema(data["Close"], 20)
    data["ema50"] = calc_ema(data["Close"], 50)
    data["rsi"] = calc_rsi(data["Close"], 14)
    data["atr"] = calc_atr(data, 14)

    row = data.iloc[eval_idx]
    ema20_prev = float(data["ema20"].iloc[eval_idx - 2])
    ts = str(data.index[eval_idx])[:10]

    close = float(row["Close"])
    ema20, ema50 = float(row["ema20"]), float(row["ema50"])
    rsi = float(row["rsi"])
    atr = float(row["atr"])

    buy_cond = close > ema20 > ema50 and ema20 > ema20_prev and rsi > 55.0
    sell_cond = close < ema20 < ema50 and ema20 < ema20_prev and rsi < 45.0

    if not buy_cond and not sell_cond:
        return None

    direction = "BUY" if buy_cond else "SELL"
    fund_note = ""
    if direction == "BUY" and fundamentals:
        roe = fundamentals.get("roe")
        dte = fundamentals.get("debt_to_equity")
        rev_g = fundamentals.get("revenue_growth")
        if roe is not None and roe < 12.0:
            return None
        if dte is not None and dte > 1.0:
            return None
        parts = []
        if roe is not None:
            parts.append(f"ROE {roe:.1f}%")
        if dte is not None:
            parts.append(f"D/E {dte:.2f}")
        if rev_g is not None:
            parts.append(f"RevG {rev_g:.1f}%")
        if parts:
            fund_note = " | " + ", ".join(parts)

    sl = round(ema50, 4)
    risk = max(abs(close - sl), atr)
    target = round(close + 3.0 * risk, 4) if direction == "BUY" else round(close - 2.0 * risk, 4)

    return {
        "mode": "LONG-TERM",
        "timeframe": tf,
        "direction": direction,
        "candle_ts": ts,
        "price": round(close, 4),
        "sl": sl,
        "target": target,
        "rsi": round(rsi, 1),
        "vol_ratio": None,
        "reason": f"Stage {'2 Uptrend' if direction == 'BUY' else '4 Downtrend'} (EMA 20/50) + RSI {rsi:.1f}{fund_note}",
    }


def evaluate_early_boss(
    df_daily: pd.DataFrame,
    df_weekly: pd.DataFrame,
    df_monthly: pd.DataFrame,
    daily_idx: int = -2,
) -> Optional[Dict]:
    """Early BOSS (Day-1 Momentum Breakout / Breakdown) across Daily + Weekly + Monthly."""
    if df_daily is None or df_weekly is None or df_monthly is None:
        return None
    if len(df_daily) < 30 or len(df_weekly) < 25 or len(df_monthly) < 25:
        return None

    def _tf_bias(df_tf: pd.DataFrame) -> Tuple[bool, bool, float]:
        mid, _, _ = calc_bollinger_bands(df_tf["Close"], 20, 2.0)
        rsi = calc_rsi(df_tf["Close"], 14)
        c = float(df_tf["Close"].iloc[-2])
        m_now = float(mid.iloc[-2])
        m_prev = float(mid.iloc[-3])
        r_now = float(rsi.iloc[-2])
        if pd.isna(m_now) or pd.isna(m_prev):
            return False, False, 50.0
        bull = c > m_now and m_now >= m_prev and r_now > 55.0
        bear = c < m_now and m_now <= m_prev and r_now < 45.0
        return bull, bear, r_now

    w_bull, w_bear, w_rsi = _tf_bias(df_weekly)
    m_bull, m_bear, m_rsi = _tf_bias(df_monthly)
    if not ((w_bull and m_bull) or (w_bear and m_bear)):
        return None

    d = df_daily.copy()
    d["bb_mid"], d["bb_up"], d["bb_dn"] = calc_bollinger_bands(d["Close"], 20, 2.0)
    d["rsi"] = calc_rsi(d["Close"], 14)
    d["atr"] = calc_atr(d, 14)
    d["vol_avg20"] = d["Volume"].rolling(20).mean()

    row = d.iloc[daily_idx]
    prev = d.iloc[daily_idx - 1]
    ts = str(d.index[daily_idx])[:10]

    if pd.isna(row["bb_up"]) or pd.isna(prev["bb_up"]) or pd.isna(row["vol_avg20"]) or row["vol_avg20"] <= 0:
        return None

    close = float(row["Close"])
    high = float(row["High"])
    low = float(row["Low"])
    rng = max(high - low, 1e-9)
    rsi = float(row["rsi"])
    prev_rsi = float(prev["rsi"])
    atr = float(row["atr"])
    vol_ratio = float(row["Volume"] / row["vol_avg20"])

    fresh_up_break = float(prev["Close"]) <= float(prev["bb_up"]) and close > float(row["bb_up"])
    fresh_dn_break = float(prev["Close"]) >= float(prev["bb_dn"]) and close < float(row["bb_dn"])
    strong_bull_close = (close - low) / rng >= 0.70
    strong_bear_close = (high - close) / rng >= 0.70

    buy_cond = (
        w_bull and m_bull
        and fresh_up_break
        and 55.0 <= rsi <= 68.0
        and rsi > prev_rsi
        and vol_ratio >= 1.8
        and strong_bull_close
    )
    sell_cond = (
        w_bear and m_bear
        and fresh_dn_break
        and 32.0 <= rsi <= 45.0
        and rsi < prev_rsi
        and vol_ratio >= 1.8
        and strong_bear_close
    )

    if not buy_cond and not sell_cond:
        return None

    direction = "BUY" if buy_cond else "SELL"
    sl = round(min(low, close - 1.5 * atr), 4) if direction == "BUY" else round(max(high, close + 1.5 * atr), 4)
    risk = max(abs(close - sl), atr)
    target = round(close + 2.5 * risk, 4) if direction == "BUY" else round(close - 2.5 * risk, 4)

    return {
        "mode": "EARLY-BOSS",
        "timeframe": "D+W+M",
        "direction": direction,
        "candle_ts": ts,
        "price": round(close, 4),
        "sl": sl,
        "target": target,
        "rsi": round(rsi, 1),
        "vol_ratio": round(vol_ratio, 2),
        "reason": (
            f"Fresh Daily BB {'Breakout' if direction == 'BUY' else 'Breakdown'} + "
            f"W/M Mid-BB Aligned + RSI D:{rsi:.1f}/W:{w_rsi:.0f}/M:{m_rsi:.0f} + Vol {vol_ratio:.1f}x"
        ),
    }


def check_trend_reversal(df: pd.DataFrame, tf: str, active: Dict, eval_idx: int = -2) -> Optional[Dict]:
    """Checks if an active BUY or SELL signal has hit SL or confirmed a Trend Reversal (20 EMA cross)."""
    if df is None or len(df) < 25 or not active:
        return None

    mode = active.get("mode", "SWING")
    direction = active.get("direction")
    sl = float(active.get("sl", 0.0))
    entry_price = float(active.get("entry_price", 0.0))
    entry_ts = active.get("candle_ts", "")

    data = df.copy()
    row = data.iloc[eval_idx]
    ts = str(data.index[eval_idx])[:10]
    if ts == entry_ts:
        return None

    close = float(row["Close"])
    high = float(row["High"])
    low = float(row["Low"])
    data["ema20"] = calc_ema(data["Close"], 20)
    ema20 = float(data["ema20"].iloc[eval_idx])
    reason = None

    if direction == "BUY":
        if sl > 0 and low <= sl:
            reason = f"SL Hit ({sl})"
        elif close < ema20:
            reason = f"Trend Reversal (Close < 20 EMA {ema20:.2f})"
    elif direction == "SELL":
        if sl > 0 and high >= sl:
            reason = f"SL Hit ({sl})"
        elif close > ema20:
            reason = f"Trend Reversal (Close > 20 EMA {ema20:.2f})"

    if not reason:
        return None

    return {
        "mode": mode,
        "timeframe": tf,
        "direction": "REVERSAL",
        "exit_side": f"EXIT {direction}",
        "candle_ts": ts,
        "price": round(close, 4),
        "entry_price": round(entry_price, 4),
        "sl": round(sl, 4),
        "target": None,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Fast Batch Data Fetchers
# ---------------------------------------------------------------------------

def fetch_binance_klines(symbol: str, tf: str) -> Optional[pd.DataFrame]:
    tf_map = {"1d": ("1d", 260), "1w": ("1w", 120), "1m": ("1M", 80)}
    if tf not in tf_map:
        return None
    interval, limit = tf_map[tf]
    try:
        resp = requests.get(
            "https://api.binance.com/api/v3/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
            timeout=10,
        )
        resp.raise_for_status()
        raw = resp.json()
        if not raw:
            return None
        df = pd.DataFrame(
            raw,
            columns=[
                "open_time", "Open", "High", "Low", "Close", "Volume",
                "close_time", "qav", "trades", "tbbav", "tbqav", "ignore",
            ],
        )
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        return df.set_index("open_time")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    except Exception as exc:
        log.warning("Binance fetch failed for %s (%s): %s", symbol, tf, exc)
        return None


def fetch_yfinance_batch(symbols: List[str], tf: str, batch_size: int = 50) -> Dict[str, pd.DataFrame]:
    result: Dict[str, pd.DataFrame] = {}
    if yf is None or not symbols:
        return result

    tf_map = {"1d": ("2y", "1d"), "1w": ("5y", "1wk"), "1m": ("10y", "1mo")}
    if tf not in tf_map:
        return result
    period, interval = tf_map[tf]
    needed = ["Open", "High", "Low", "Close", "Volume"]

    for i in range(0, len(symbols), batch_size):
        chunk = symbols[i : i + batch_size]
        try:
            raw = yf.download(
                tickers=chunk,
                period=period,
                interval=interval,
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=False,
            )
            if raw is None or raw.empty:
                continue

            if len(chunk) == 1 and not isinstance(raw.columns, pd.MultiIndex):
                df = raw[needed].dropna()
                if not df.empty:
                    result[chunk[0]] = df
                continue

            level0 = set(raw.columns.get_level_values(0))
            for sym in chunk:
                if sym not in level0:
                    continue
                sub = raw[sym]
                if all(c in sub.columns for c in needed):
                    df = sub[needed].dropna()
                    if not df.empty:
                        result[sym] = df
        except Exception as exc:
            log.warning("Batch yfinance download failed (%s, chunk %d): %s", tf, i, exc)

    return result


def get_nse_fundamentals(symbol: str, cache: Dict) -> Optional[Dict]:
    today = datetime.now(IST).strftime("%Y-%m-%d")
    entry = cache.get(symbol)
    if entry and entry.get("date") == today:
        return entry.get("data")
    if yf is None:
        return None
    try:
        info = yf.Ticker(symbol).info or {}
        roe = info.get("returnOnEquity")
        dte = info.get("debtToEquity")
        rev_g = info.get("revenueGrowth")
        data = {
            "roe": round(roe * 100.0, 2) if isinstance(roe, (int, float)) else None,
            "debt_to_equity": round(dte / 100.0, 2) if isinstance(dte, (int, float)) else None,
            "revenue_growth": round(rev_g * 100.0, 2) if isinstance(rev_g, (int, float)) else None,
        }
        cache[symbol] = {"date": today, "data": data}
        return data
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Telegram Delivery & State Management
# ---------------------------------------------------------------------------

def load_json(path: Path) -> Dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_json(path: Path, payload: Dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def format_telegram_message(prefix: str, market: str, symbol: str, sig: Dict) -> str:
    display_sym = COMMODITY_LABELS.get(symbol, symbol.replace(".NS", ""))
    now_ist = datetime.now(IST).strftime("%d-%b %H:%M IST")

    if sig["direction"] == "REVERSAL":
        mode_tag = f"🔥 {sig['mode']}" if sig["mode"] == "EARLY-BOSS" else sig["mode"]
        return (
            f"🔄 {prefix} TREND REVERSAL ({sig.get('exit_side', 'EXIT')}) | {mode_tag} ({sig['timeframe'].upper()})\n"
            f"Asset: {display_sym} [{market}]\n"
            f"Current Price: {sig['price']}\n"
            f"Prev Entry: {sig.get('entry_price')} | Prev SL: {sig['sl']}\n"
            f"Trigger: {sig['reason']}\n"
            f"Candle: {sig['candle_ts']}\n"
            f"Time: {now_ist}"
        )

    arrow = "🟢 BUY" if sig["direction"] == "BUY" else "🔴 SELL"
    mode_tag = f"🔥 {sig['mode']}" if sig["mode"] == "EARLY-BOSS" else sig["mode"]
    return (
        f"{prefix} {arrow} | {mode_tag} ({sig['timeframe'].upper()})\n"
        f"Asset: {display_sym} [{market}]\n"
        f"Entry Price: {sig['price']}\n"
        f"Stop Loss (SL): {sig['sl']}\n"
        f"Target: {sig['target']}\n"
        f"Setup: {sig['reason']}\n"
        f"Candle: {sig['candle_ts']}\n"
        f"Time: {now_ist}"
    )


def send_telegram(cfg: Dict, text: str) -> bool:
    tg = cfg.get("telegram", {})
    if not tg.get("enabled", True):
        return True
    token = os.getenv("TELEGRAM_BOT_TOKEN") or tg.get("bot_token", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or tg.get("chat_id", "")
    if not token or "YOUR_TELEGRAM" in token or not chat_id or "YOUR_TELEGRAM" in chat_id:
        log.warning("Telegram token/chat_id not configured. Alert:\n%s", text)
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=10,
        )
        resp.raise_for_status()
        return True
    except Exception as exc:
        log.error("Telegram send failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Full Batch Scan Runner
# ---------------------------------------------------------------------------

def run_full_scan(cfg: Dict, state: Dict, fund_cache: Dict) -> int:
    settings = cfg["settings"]
    watch = cfg["watchlists"]
    batch_size = int(settings.get("batch_size", 50))
    min_price = float(settings.get("min_nse_price", 50.0))
    min_turnover = float(settings.get("min_nse_avg_turnover_inr", 50000000))
    prefix = cfg["telegram"].get("alert_prefix", "[MULTI-SCANNER]")
    active_map = state.setdefault("active_positions", {})
    alerts_sent = 0

    nse_syms = watch.get("stocks_nse", [])
    comm_syms = watch.get("commodities", [])
    crypto_syms = watch.get("crypto_binance", [])
    yf_all = nse_syms + comm_syms

    log.info("Batch downloading D/W/M for %d NSE + %d Commodities...", len(nse_syms), len(comm_syms))
    yf_data = {
        "1d": fetch_yfinance_batch(yf_all, "1d", batch_size=batch_size),
        "1w": fetch_yfinance_batch(yf_all, "1w", batch_size=batch_size),
        "1m": fetch_yfinance_batch(yf_all, "1m", batch_size=batch_size),
    }

    crypto_data: Dict[str, Dict[str, Optional[pd.DataFrame]]] = {"1d": {}, "1w": {}, "1m": {}}
    log.info("Fetching D/W/M for %d Crypto pairs...", len(crypto_syms))
    for sym in crypto_syms:
        for tf in ("1d", "1w", "1m"):
            crypto_data[tf][sym] = fetch_binance_klines(sym, tf)
            time.sleep(0.08)

    all_assets: List[Tuple[str, str]] = (
        [("NSE", s) for s in nse_syms]
        + [("COMMODITY", s) for s in comm_syms]
        + [("CRYPTO", s) for s in crypto_syms]
    )

    def _get_df(market: str, sym: str, tf: str) -> Optional[pd.DataFrame]:
        return crypto_data[tf].get(sym) if market == "CRYPTO" else yf_data[tf].get(sym)

    for market, symbol in all_assets:
        df_d = _get_df(market, symbol, "1d")
        df_w = _get_df(market, symbol, "1w")
        df_m = _get_df(market, symbol, "1m")
        d_idx = get_daily_eval_offset(df_d, market, include_live=False)

        is_liquid_nse = market != "NSE" or passes_nse_liquidity(df_d, min_price, min_turnover, eval_idx=d_idx)

        # 1. Check Trend Reversal / SL Hit on active signals
        for tf_key, df_ref, idx_ref in [
            ("1d", df_d, d_idx),
            ("1w", df_w, -2),
            ("1m", df_m, -2),
            ("EARLY-BOSS", df_d, d_idx),
        ]:
            pos_key = f"{symbol}|{tf_key}"
            if pos_key in active_map and df_ref is not None:
                label_tf = "D+W+M" if tf_key == "EARLY-BOSS" else tf_key
                rev_sig = check_trend_reversal(df_ref, label_tf, active_map[pos_key], eval_idx=idx_ref)
                if rev_sig:
                    send_telegram(cfg, format_telegram_message(prefix, market, symbol, rev_sig))
                    del active_map[pos_key]
                    alerts_sent += 1
                    log.info("REVERSAL SENT: %s %s (%s)", symbol, tf_key, rev_sig["reason"])

        if not is_liquid_nse:
            continue

        # 2. Evaluate technicals first; lazy-load fundamentals ONLY for 1W technical winners
        sig_1w = evaluate_long_term(df_w, "1w", None, eval_idx=-2)
        if sig_1w and sig_1w["direction"] == "BUY" and market == "NSE" and settings.get("enable_fundamentals_on_longterm", True):
            sig_1w = evaluate_long_term(df_w, "1w", get_nse_fundamentals(symbol, fund_cache), eval_idx=-2)

        candidates: List[Tuple[str, Optional[Dict]]] = [
            ("1d", evaluate_swing_daily(df_d, eval_idx=d_idx)),
            ("1w", sig_1w),
            ("1m", evaluate_long_term(df_m, "1m", None, eval_idx=-2)),
            ("EARLY-BOSS", evaluate_early_boss(df_d, df_w, df_m, daily_idx=d_idx)),
        ]

        for tf_key, sig in candidates:
            if not sig:
                continue
            if sig["direction"] == "BUY" and not settings.get("enable_buy_alerts", True):
                continue
            if sig["direction"] == "SELL" and not settings.get("enable_sell_alerts", True):
                continue

            dedup_key = f"{symbol}|{tf_key}|{sig['direction']}"
            if state.get(dedup_key) == sig["candle_ts"]:
                continue

            send_telegram(cfg, format_telegram_message(prefix, market, symbol, sig))
            state[dedup_key] = sig["candle_ts"]
            active_map[f"{symbol}|{tf_key}"] = {
                "mode": sig["mode"],
                "direction": sig["direction"],
                "entry_price": sig["price"],
                "sl": sig["sl"],
                "candle_ts": sig["candle_ts"],
            }
            alerts_sent += 1
            log.info("ALERT SENT: %s %s %s @ %s", symbol, tf_key, sig["direction"], sig["price"])

    save_json(STATE_FILE, state)
    save_json(FUNDAMENTALS_CACHE_FILE, fund_cache)
    return alerts_sent


def run_self_test(cfg: Dict) -> None:
    log.info("Running offline indicator & signal self-test...")

    idx_d = pd.date_range("2025-11-01", periods=220, freq="B", tz=IST)
    steps_d = np.where(np.arange(len(idx_d)) % 3 == 0, -0.60, 0.70)
    close_d = 100.0 + np.cumsum(steps_d)
    close_d[-6:-2] -= 1.5
    close_d[-2] = np.max(close_d[-22:-2]) + 1.2
    close_d[-1] = close_d[-2] + 0.5
    df_d = pd.DataFrame(
        {
            "Open": close_d - 0.5,
            "High": close_d + 1.0,
            "Low": close_d - 1.0,
            "Close": close_d,
            "Volume": np.full(len(idx_d), 500000.0),
        },
        index=idx_d,
    )
    df_d.iloc[-2, df_d.columns.get_loc("Volume")] = 1200000.0
    df_d.iloc[-1, df_d.columns.get_loc("Volume")] = 1300000.0
    assert passes_nse_liquidity(df_d, 50.0, 50000000.0, eval_idx=-1)
    assert get_daily_eval_offset(df_d, "NSE", include_live=True) == -1
    sig_swing = evaluate_swing_daily(df_d, eval_idx=-2)
    assert sig_swing is not None and sig_swing["direction"] == "BUY", f"Expected Swing BUY, got {sig_swing}"

    idx_w = pd.date_range("2024-01-05", periods=70, freq="W-FRI", tz=IST)
    close_w = np.linspace(100.0, 200.0, len(idx_w)) + np.sin(np.linspace(0, 10 * np.pi, len(idx_w))) * 2.0
    df_w = pd.DataFrame(
        {"Open": close_w - 1.0, "High": close_w + 2.0, "Low": close_w - 2.0, "Close": close_w, "Volume": np.full(len(idx_w), 200000.0)},
        index=idx_w,
    )
    sig_lt = evaluate_long_term(df_w, "1w", {"roe": 21.5, "debt_to_equity": 0.18, "revenue_growth": 18.2})
    assert sig_lt is not None and sig_lt["direction"] == "BUY", f"Expected LT BUY, got {sig_lt}"

    idx_eb_d = pd.date_range("2026-09-01", periods=50, freq="B", tz=IST)
    flat_d = np.full(len(idx_eb_d), 100.0) + np.sin(np.linspace(0, 12 * np.pi, len(idx_eb_d))) * 0.8
    flat_d[-3] = 100.2
    flat_d[-2] = 102.6
    df_eb_d = pd.DataFrame(
        {"Open": flat_d - 0.3, "High": flat_d + 0.15, "Low": flat_d - 0.9, "Close": flat_d, "Volume": np.full(len(idx_eb_d), 10000.0)},
        index=idx_eb_d,
    )
    df_eb_d.iloc[-2, df_eb_d.columns.get_loc("Volume")] = 25000.0

    idx_eb_w = pd.date_range("2025-06-01", periods=35, freq="W-FRI", tz=IST)
    w_up = np.linspace(80.0, 102.0, len(idx_eb_w))
    df_eb_w = pd.DataFrame({"Open": w_up - 0.5, "High": w_up + 1.0, "Low": w_up - 1.0, "Close": w_up, "Volume": np.full(len(idx_eb_w), 50000.0)}, index=idx_eb_w)

    idx_eb_m = pd.date_range("2023-01-31", periods=35, freq="ME", tz=IST)
    m_up = np.linspace(60.0, 102.0, len(idx_eb_m))
    df_eb_m = pd.DataFrame({"Open": m_up - 0.5, "High": m_up + 1.0, "Low": m_up - 1.0, "Close": m_up, "Volume": np.full(len(idx_eb_m), 200000.0)}, index=idx_eb_m)

    sig_eb = evaluate_early_boss(df_eb_d, df_eb_w, df_eb_m, daily_idx=-2)
    assert sig_eb is not None and sig_eb["direction"] == "BUY", f"Expected Early BOSS BUY, got {sig_eb}"

    df_rev = df_eb_d.copy()
    df_rev.iloc[-2, df_rev.columns.get_loc("Close")] = 98.0
    df_rev.iloc[-2, df_rev.columns.get_loc("Low")] = 97.5
    sig_rev = check_trend_reversal(
        df_rev, "D+W+M",
        {"mode": "EARLY-BOSS", "direction": "BUY", "entry_price": sig_eb["price"], "sl": sig_eb["sl"], "candle_ts": "2026-11-01"},
        eval_idx=-2,
    )
    assert sig_rev is not None and sig_rev["direction"] == "REVERSAL", f"Expected REVERSAL, got {sig_rev}"

    log.info(
        "ALL SELF-TESTS PASSED!\nSample Early-BOSS Alert:\n%s\n\nSample Reversal Alert:\n%s",
        format_telegram_message(cfg["telegram"]["alert_prefix"], "NSE", "CDSL.NS", sig_eb),
        format_telegram_message(cfg["telegram"]["alert_prefix"], "NSE", "CDSL.NS", sig_rev),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Asset Swing, Long-Term & Early BOSS Scanner")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to scanner_config.json")
    parser.add_argument("--test", action="store_true", help="Run offline self-test")
    parser.add_argument("--scan-now", action="store_true", help="Run one immediate full batch scan")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        log.error("Config file not found: %s", cfg_path)
        sys.exit(1)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if args.test:
        run_self_test(cfg)
        return

    state = load_json(STATE_FILE)
    fund_cache = load_json(FUNDAMENTALS_CACHE_FILE)

    if args.scan_now:
        total = run_full_scan(cfg, state, fund_cache)
        log.info("Batch scan complete. Total new alerts: %d", total)
        return

    log.info("Batch Scanner started (Swing 1D + Long-Term 1W/1M + Early BOSS D+W+M).")
    last_slot = None
    while True:
        try:
            now_ist = datetime.now(IST)
            if now_ist.hour in (9, 15, 21) and now_ist.minute == 40:
                slot = now_ist.strftime("%Y%m%d_%H")
                if slot != last_slot:
                    last_slot = slot
                    run_full_scan(cfg, state, fund_cache)
            time.sleep(int(cfg["settings"].get("poll_interval_seconds", 60)))
        except KeyboardInterrupt:
            log.info("Scanner stopped.")
            break
        except Exception as exc:
            log.exception("Loop error: %s", exc)
            time.sleep(15)


if __name__ == "__main__":
    main()
