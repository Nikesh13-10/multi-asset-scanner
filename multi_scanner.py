#!/usr/bin/env python3
"""
4-Engine Profit-Tested Multi-Asset Scanner + Telegram Alerts
Engines:
  1. 🏆 NR7-BREAKOUT (1D): Narrow Range 7 compression breakout in strong uptrend (50>200 EMA) + Vol
  2. 🎯 20EMA-PULLBACK (1D): Healthy pullback & bounce off 20 EMA in confirmed uptrend (50>200 EMA)
  3. ⚡ SUPERTREND-FLIP (1D): SuperTrend(10,3) bearish-to-bullish flip above 50 EMA + Vol surge
  4. 🔥 EARLY-BOSS (D+W+M): High-conviction Day-1 multi-timeframe Bollinger Breakout/Breakdown
  5. 🔄 TREND REVERSAL / SL HIT: Automatic exit & stop-loss tracking for active signals.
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
PAPER_FILE = BASE_DIR / "paper_trades.json"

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


def calc_supertrend(
    df: pd.DataFrame, period: int = 10, multiplier: float = 3.0
) -> Tuple[pd.Series, pd.Series]:
    """Computes SuperTrend(period, multiplier) line and direction (+1 bull, -1 bear)."""
    atr = calc_atr(df, period).bfill()
    hl2 = (df["High"] + df["Low"]) / 2.0
    basic_ub = (hl2 + multiplier * atr).to_numpy(dtype=float)
    basic_lb = (hl2 - multiplier * atr).to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)

    n = len(df)
    final_ub = np.zeros(n, dtype=float)
    final_lb = np.zeros(n, dtype=float)
    st = np.zeros(n, dtype=float)
    direction = np.ones(n, dtype=int)

    if n == 0:
        return pd.Series(dtype=float), pd.Series(dtype=int)

    final_ub[0] = basic_ub[0]
    final_lb[0] = basic_lb[0]
    st[0] = final_lb[0]

    for i in range(1, n):
        final_ub[i] = (
            basic_ub[i]
            if (basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1])
            else final_ub[i - 1]
        )
        final_lb[i] = (
            basic_lb[i]
            if (basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1])
            else final_lb[i - 1]
        )
        if direction[i - 1] == -1:
            if close[i] > final_ub[i]:
                direction[i] = 1
                st[i] = final_lb[i]
            else:
                direction[i] = -1
                st[i] = final_ub[i]
        else:
            if close[i] < final_lb[i]:
                direction[i] = -1
                st[i] = final_ub[i]
            else:
                direction[i] = 1
                st[i] = final_lb[i]

    return pd.Series(st, index=df.index), pd.Series(direction, index=df.index)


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
# 4 Profit-Tested Signal Evaluation Engines
# ---------------------------------------------------------------------------

def evaluate_nr7_breakout(
    df_daily: Optional[pd.DataFrame],
    eval_idx: int = -1,
) -> Optional[Dict]:
    """
    🏆 NR7-BREAKOUT (Top Ranked Public Strategy):
    Yesterday was the tightest 7-day range (NR7) inside a confirmed uptrend
    (Close > 50 EMA > 200 EMA), followed by today's high-volume breakout above prev High.
    """
    if df_daily is None or len(df_daily) < 210:
        return None
    pos = len(df_daily) + eval_idx if eval_idx < 0 else eval_idx
    if pos < 200 or pos >= len(df_daily):
        return None

    d = df_daily.copy()
    d["ema20"] = calc_ema(d["Close"], 20)
    d["ema50"] = calc_ema(d["Close"], 50)
    d["ema200"] = calc_ema(d["Close"], 200)
    d["rsi"] = calc_rsi(d["Close"], 14)
    d["atr"] = calc_atr(d, 14)
    d["vol_avg20"] = d["Volume"].rolling(20).mean()
    d["rng"] = d["High"] - d["Low"]
    d["nr7_min"] = d["rng"].rolling(7).min()

    row = d.iloc[pos]
    prev = d.iloc[pos - 1]
    if pd.isna(row["vol_avg20"]) or row["vol_avg20"] <= 0 or pd.isna(prev["nr7_min"]):
        return None

    close = float(row["Close"])
    open_p = float(row["Open"])
    high = float(row["High"])
    low = float(row["Low"])
    rng = max(high - low, 1e-9)
    ema20 = float(row["ema20"])
    ema50 = float(row["ema50"])
    ema200 = float(row["ema200"])
    rsi = float(row["rsi"])
    atr = float(row["atr"])
    vol_ratio = float(row["Volume"] / row["vol_avg20"])

    prev_is_nr7 = float(prev["rng"]) <= float(prev["nr7_min"]) + 1e-9
    strong_green = close > open_p and ((close - low) / rng >= 0.55)

    cond = (
        close > ema50 > ema200
        and prev_is_nr7
        and close > float(prev["High"])
        and strong_green
        and vol_ratio >= 1.3
        and 50.0 <= rsi <= 72.0
    )
    if not cond:
        return None

    raw_sl = min(ema20, close - 1.8 * atr)
    if raw_sl >= close:
        raw_sl = close - 1.8 * atr
    sl = round(raw_sl, 4)
    risk = max(close - sl, atr)
    target = round(close + 2.5 * risk, 4)

    return {
        "mode": "NR7-BREAKOUT",
        "timeframe": "1d",
        "direction": "BUY",
        "candle_ts": str(d.index[pos])[:10],
        "price": round(close, 4),
        "sl": sl,
        "target": target,
        "rsi": round(rsi, 1),
        "vol_ratio": round(vol_ratio, 2),
        "reason": (
            f"NR7 Compression Breakout above {float(prev['High']):.2f} | "
            f"Uptrend (50>200 EMA) | RSI {rsi:.1f} + Vol {vol_ratio:.1f}x"
        ),
    }


def evaluate_ema20_pullback(
    df_daily: Optional[pd.DataFrame],
    eval_idx: int = -1,
) -> Optional[Dict]:
    """
    🎯 20EMA-PULLBACK:
    Stock in confirmed uptrend (Close > 50 EMA > 200 EMA) dips near 20 EMA
    and bounces with a strong green candle + volume confirmation.
    """
    if df_daily is None or len(df_daily) < 210:
        return None
    pos = len(df_daily) + eval_idx if eval_idx < 0 else eval_idx
    if pos < 200 or pos >= len(df_daily):
        return None

    d = df_daily.copy()
    d["ema20"] = calc_ema(d["Close"], 20)
    d["ema50"] = calc_ema(d["Close"], 50)
    d["ema200"] = calc_ema(d["Close"], 200)
    d["rsi"] = calc_rsi(d["Close"], 14)
    d["atr"] = calc_atr(d, 14)
    d["vol_avg20"] = d["Volume"].rolling(20).mean()

    row = d.iloc[pos]
    if pd.isna(row["vol_avg20"]) or row["vol_avg20"] <= 0:
        return None

    close = float(row["Close"])
    open_p = float(row["Open"])
    high = float(row["High"])
    low = float(row["Low"])
    rng = max(high - low, 1e-9)
    ema20 = float(row["ema20"])
    ema50 = float(row["ema50"])
    ema200 = float(row["ema200"])
    rsi = float(row["rsi"])
    atr = float(row["atr"])
    vol_ratio = float(row["Volume"] / row["vol_avg20"])

    strong_green = close > open_p and ((close - low) / rng >= 0.55)

    cond = (
        close > ema50 > ema200
        and low <= ema20 * 1.01
        and close > ema20
        and strong_green
        and 45.0 <= rsi <= 65.0
        and vol_ratio >= 1.2
    )
    if not cond:
        return None

    sl = round(close - 2.0 * atr, 4)
    risk = max(close - sl, atr)
    target = round(close + 2.5 * risk, 4)

    return {
        "mode": "20EMA-PULLBACK",
        "timeframe": "1d",
        "direction": "BUY",
        "candle_ts": str(d.index[pos])[:10],
        "price": round(close, 4),
        "sl": sl,
        "target": target,
        "rsi": round(rsi, 1),
        "vol_ratio": round(vol_ratio, 2),
        "reason": (
            f"20 EMA ({ema20:.2f}) Pullback Bounce | "
            f"Uptrend (50>200 EMA) | RSI {rsi:.1f} + Vol {vol_ratio:.1f}x"
        ),
    }


def evaluate_supertrend_flip(
    df_daily: Optional[pd.DataFrame],
    eval_idx: int = -1,
) -> Optional[Dict]:
    """
    ⚡ SUPERTREND-FLIP:
    SuperTrend(10, 3) flips from Bearish (-1) to Bullish (+1) above 50 EMA
    with strong green candle and volume surge (>= 1.3x).
    """
    if df_daily is None or len(df_daily) < 210:
        return None
    pos = len(df_daily) + eval_idx if eval_idx < 0 else eval_idx
    if pos < 200 or pos >= len(df_daily):
        return None

    d = df_daily.copy()
    d["ema50"] = calc_ema(d["Close"], 50)
    d["rsi"] = calc_rsi(d["Close"], 14)
    d["atr"] = calc_atr(d, 14)
    d["vol_avg20"] = d["Volume"].rolling(20).mean()
    d["st_line"], d["st_dir"] = calc_supertrend(d, 10, 3.0)

    row = d.iloc[pos]
    prev = d.iloc[pos - 1]
    if pd.isna(row["vol_avg20"]) or row["vol_avg20"] <= 0:
        return None

    close = float(row["Close"])
    open_p = float(row["Open"])
    high = float(row["High"])
    low = float(row["Low"])
    rng = max(high - low, 1e-9)
    ema50 = float(row["ema50"])
    rsi = float(row["rsi"])
    atr = float(row["atr"])
    vol_ratio = float(row["Volume"] / row["vol_avg20"])
    st_line = float(row["st_line"])

    flipped_bull = int(prev["st_dir"]) == -1 and int(row["st_dir"]) == 1
    strong_green = close > open_p and ((close - low) / rng >= 0.55)

    cond = (
        flipped_bull
        and close > ema50
        and strong_green
        and vol_ratio >= 1.3
        and 50.0 <= rsi <= 75.0
    )
    if not cond:
        return None

    raw_sl = min(st_line, close - 1.8 * atr)
    if raw_sl >= close:
        raw_sl = close - 1.8 * atr
    sl = round(raw_sl, 4)
    risk = max(close - sl, atr)
    target = round(close + 2.5 * risk, 4)

    return {
        "mode": "SUPERTREND-FLIP",
        "timeframe": "1d",
        "direction": "BUY",
        "candle_ts": str(d.index[pos])[:10],
        "price": round(close, 4),
        "sl": sl,
        "target": target,
        "rsi": round(rsi, 1),
        "vol_ratio": round(vol_ratio, 2),
        "reason": (
            f"SuperTrend(10,3) Bullish Flip above 50 EMA ({ema50:.2f}) | "
            f"RSI {rsi:.1f} + Vol {vol_ratio:.1f}x"
        ),
    }


def evaluate_early_boss(
    df_daily: pd.DataFrame,
    df_weekly: pd.DataFrame,
    df_monthly: pd.DataFrame,
    daily_idx: int = -2,
) -> Optional[Dict]:
    """🔥 Early BOSS (Day-1 Momentum Breakout / Breakdown) across Daily + Weekly + Monthly."""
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

    mode = active.get("mode", "EARLY-BOSS")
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


def fetch_yfinance_batch(
    symbols: List[str], tf: str, batch_size: int = 50, delay: float = 0.25
) -> Dict[str, pd.DataFrame]:
    result: Dict[str, pd.DataFrame] = {}
    if yf is None or not symbols:
        return result

    tf_map = {"1d": ("1y", "1d"), "1w": ("3y", "1wk"), "1m": ("5y", "1mo")}
    if tf not in tf_map:
        return result
    period, interval = tf_map[tf]
    needed = ["Open", "High", "Low", "Close", "Volume"]

    unique_symbols = list(dict.fromkeys(symbols))
    for i in range(0, len(unique_symbols), batch_size):
        chunk = unique_symbols[i : i + batch_size]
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

        if delay > 0 and (i + batch_size) < len(unique_symbols):
            time.sleep(delay)

    return result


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


def _format_mode_tag(mode: str) -> str:
    return {
        "NR7-BREAKOUT": "🏆 NR7-BREAKOUT",
        "20EMA-PULLBACK": "🎯 20EMA-PULLBACK",
        "SUPERTREND-FLIP": "⚡ SUPERTREND-FLIP",
        "EARLY-BOSS": "🔥 EARLY-BOSS",
    }.get(mode, mode)


def format_telegram_message(prefix: str, market: str, symbol: str, sig: Dict) -> str:
    display_sym = COMMODITY_LABELS.get(symbol, symbol.replace(".NS", ""))
    now_ist = datetime.now(IST).strftime("%d-%b %H:%M IST")
    mode_tag = _format_mode_tag(sig["mode"])

    if sig["direction"] == "REVERSAL":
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
    ext_line = f"⚠️ {sig['extended_note']}\n" if sig.get("extended") else ""
    return (
        f"{prefix} {arrow} | {mode_tag} ({sig['timeframe'].upper()})\n"
        f"Asset: {display_sym} [{market}]\n"
        f"Entry Price: {sig['price']}\n"
        f"Stop Loss (SL): {sig['sl']}\n"
        f"Ref Target (2.5R): {sig['target']} (Paper: 50% @ 1.5R + ♾️ 20EMA Trail)\n"
        f"{ext_line}"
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
# Auto Paper Trading Engine (Playbook v2: ₹3L Cap | ₹50k/Trade | 5/Day | Nifty Tide | No-Chase | ♾️ 20EMA Trail)
# ---------------------------------------------------------------------------

def get_nifty_market_tide(df_nifty: Optional[pd.DataFrame], cfg: Dict, eval_idx: int = -1) -> Dict:
    """Computes Nifty 50 Market Tide (BULL vs WEAK) vs 20 EMA for automatic defensive sizing."""
    pt = cfg.get("paper_trading", {})
    weak_mult = float(pt.get("nifty_weak_size_multiplier", 0.5))
    if df_nifty is None or len(df_nifty) < 25:
        return {"regime": "BULL", "close": 0.0, "ema20": 0.0, "size_mult": 1.0}
    pos = len(df_nifty) + eval_idx if eval_idx < 0 else eval_idx
    if pos < 20 or pos >= len(df_nifty):
        return {"regime": "BULL", "close": 0.0, "ema20": 0.0, "size_mult": 1.0}
    c = float(df_nifty["Close"].iloc[pos])
    ema20 = float(calc_ema(df_nifty["Close"], 20).iloc[pos])
    is_bull = c >= ema20
    return {
        "regime": "BULL" if is_bull else "WEAK",
        "close": round(c, 2),
        "ema20": round(ema20, 2),
        "size_mult": 1.0 if is_bull else weak_mult,
    }


def check_extension_guard(df_daily: Optional[pd.DataFrame], eval_idx: int, cfg: Dict) -> Tuple[bool, str]:
    """Minervini/Livermore No-Chase Guard: flags candles with >7% 1D jump or >8% above 20 EMA."""
    if df_daily is None or len(df_daily) < 25:
        return False, ""
    pt = cfg.get("paper_trading", {})
    max_1d = float(pt.get("max_1d_gain_pct", 7.0))
    max_dist = float(pt.get("max_ema20_dist_pct", 8.0))
    pos = len(df_daily) + eval_idx if eval_idx < 0 else eval_idx
    if pos < 20 or pos >= len(df_daily):
        return False, ""
    c = float(df_daily["Close"].iloc[pos])
    prev_c = float(df_daily["Close"].iloc[pos - 1])
    ema20 = float(calc_ema(df_daily["Close"], 20).iloc[pos])
    if prev_c <= 0 or ema20 <= 0:
        return False, ""
    gain_1d = ((c / prev_c) - 1.0) * 100.0
    dist_ema20 = ((c / ema20) - 1.0) * 100.0
    if gain_1d > max_1d or dist_ema20 > max_dist:
        return True, f"EXTENDED — WAIT FOR RETEST (1D {gain_1d:+.1f}% | {dist_ema20:+.1f}% above 20 EMA)"
    return False, ""


def load_paper_ledger(cfg: Dict, path: Path = PAPER_FILE) -> Dict:
    pt = cfg.get("paper_trading", {})
    default_cap = float(pt.get("virtual_capital_inr", 300000))
    default_basket = float(pt.get("max_deployed_basket_inr", 250000))
    ledger = load_json(path)
    if not ledger or "open_positions" not in ledger:
        ledger = {
            "virtual_capital_inr": default_cap,
            "max_deployed_basket_inr": default_basket,
            "market_regime": "BULL",
            "realized_pnl": 0.0,
            "open_positions": [],
            "closed_trades": [],
            "last_updated": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
        }
    else:
        # Always sync updated capital / basket limits from config
        ledger["virtual_capital_inr"] = default_cap
        ledger["max_deployed_basket_inr"] = default_basket
        ledger.setdefault("market_regime", "BULL")
        ledger.setdefault("realized_pnl", 0.0)
        ledger.setdefault("open_positions", [])
        ledger.setdefault("closed_trades", [])
    return ledger


def _paper_deployed_inr(ledger: Dict) -> float:
    return round(
        sum(float(pos["entry_price"]) * int(pos["rem_qty"]) for pos in ledger.get("open_positions", [])),
        2,
    )


def _count_trades_opened_on_date(ledger: Dict, candle_ts: str) -> int:
    c_open = sum(1 for p in ledger.get("open_positions", []) if p.get("entry_date") == candle_ts)
    c_closed = sum(1 for t in ledger.get("closed_trades", []) if t.get("entry_date") == candle_ts)
    return c_open + c_closed


def open_paper_trade(
    ledger: Dict,
    market: str,
    symbol: str,
    sig: Dict,
    cfg: Dict,
    prefix: str,
    nifty_tide: Optional[Dict] = None,
    notify: bool = True,
) -> Optional[Dict]:
    """Automatically opens a virtual NSE BUY paper trade with Nifty Tide sizing, 5/day cap & No-Chase guard."""
    pt = cfg.get("paper_trading", {})
    if not pt.get("enabled", True):
        return None
    if market not in pt.get("markets", ["NSE"]):
        return None
    if sig.get("direction") not in pt.get("directions", ["BUY"]):
        return None

    # Playbook No-Chase Guard
    if sig.get("extended"):
        log.info("PAPER SKIP (Extended / No-Chase): %s — %s", symbol, sig.get("extended_note", ""))
        return None

    # Daily New Trade Limit (default 5 trades/day)
    max_per_day = int(pt.get("max_new_trades_per_day", 5))
    opened_today = _count_trades_opened_on_date(ledger, sig["candle_ts"])
    if opened_today >= max_per_day:
        log.info("PAPER SKIP (Daily Limit %d/%d reached for %s): %s", opened_today, max_per_day, sig["candle_ts"], symbol)
        return None

    # One open paper position per stock symbol
    if any(p["symbol"] == symbol for p in ledger["open_positions"]):
        return None

    entry = float(sig["price"])
    sl = float(sig["sl"])
    target = float(sig["target"])
    if entry <= 0 or sl >= entry:
        return None

    tide = nifty_tide or {"regime": "BULL", "size_mult": 1.0}
    mult = float(tide.get("size_mult", 1.0))
    regime = tide.get("regime", "BULL")

    max_basket = float(pt.get("max_deployed_basket_inr", 250000)) * mult
    risk_budget = float(pt.get("risk_per_trade_inr", 4000)) * mult
    max_per_stock = float(pt.get("max_per_stock_inr", 50000)) * mult
    partial_r = float(pt.get("partial_book_r", 1.5))

    deployed = _paper_deployed_inr(ledger)
    avail_basket = max_basket - deployed
    if avail_basket < max(entry, 5000.0):
        log.info("PAPER SKIP (Basket Full %.0f/%.0f [%s]): %s", deployed, max_basket, regime, symbol)
        return None

    risk_per_share = max(entry - sl, entry * 0.015)
    qty_by_risk = int(risk_budget / risk_per_share)
    qty_by_cap = int(min(max_per_stock, avail_basket) / entry)
    qty = min(qty_by_risk, qty_by_cap)
    if qty < 1:
        return None

    invested = round(qty * entry, 2)
    partial_target = round(entry + partial_r * risk_per_share, 4)
    display_sym = symbol.replace(".NS", "")

    pos = {
        "id": f"{display_sym}_{sig['candle_ts']}_{sig['mode']}",
        "symbol": symbol,
        "display_sym": display_sym,
        "market": market,
        "mode": sig["mode"],
        "direction": "BUY",
        "market_regime": regime,
        "entry_date": sig["candle_ts"],
        "entry_price": round(entry, 4),
        "init_qty": qty,
        "rem_qty": qty,
        "invested_inr": invested,
        "init_sl": round(sl, 4),
        "sl": round(sl, 4),
        "partial_target": partial_target,
        "target": round(target, 4),
        "partial_booked": False,
        "partial_qty": 0,
        "partial_exit_price": None,
        "partial_exit_date": None,
        "partial_pnl": 0.0,
        "last_price": round(entry, 4),
        "last_date": sig["candle_ts"],
        "unrealized_pnl": 0.0,
    }
    ledger["open_positions"].append(pos)

    if notify:
        size_tag = "Full Size (Nifty BULL)" if regime == "BULL" else "⚠️ 50% Defensive Size (Nifty WEAK)"
        msg = (
            f"📝 {prefix} AUTO PAPER ENTRY | {_format_mode_tag(sig['mode'])}\n"
            f"Stock: {display_sym} [NSE] | {size_tag}\n"
            f"Qty: {qty} @ ₹{entry:.2f} (Invested: ₹{invested:,.0f})\n"
            f"SL: ₹{sl:.2f} | 50% Book (1.5R): ₹{partial_target:.2f} | Rest: ♾️ 20 EMA Trail\n"
            f"Today: {opened_today + 1}/{max_per_day} Trades | Basket: ₹{_paper_deployed_inr(ledger):,.0f} / ₹{max_basket:,.0f}"
        )
        send_telegram(cfg, msg)
    log.info("PAPER OPENED [%s]: %s Qty %d @ %.2f (Invested %.0f)", regime, display_sym, qty, entry, invested)
    return pos


def process_paper_exits(
    ledger: Dict,
    symbol: str,
    df_d: Optional[pd.DataFrame],
    eval_idx: int,
    cfg: Dict,
    prefix: str,
    notify: bool = True,
) -> List[str]:
    """Updates live MTM, books 50% @ 1.5R (SL->Cost), and trails remaining 50% unlimited on 20 EMA."""
    events: List[str] = []
    if df_d is None or len(df_d) < 25:
        return events

    pt = cfg.get("paper_trading", {})
    partial_pct = float(pt.get("partial_book_pct", 0.5))
    move_sl_cost = bool(pt.get("move_sl_to_cost_after_partial", True))
    unlimited_trail = bool(pt.get("unlimited_ema20_trail", True))

    pos_idx = len(df_d) + eval_idx if eval_idx < 0 else eval_idx
    if pos_idx < 20 or pos_idx >= len(df_d):
        return events

    o = float(df_d["Open"].iloc[pos_idx])
    h = float(df_d["High"].iloc[pos_idx])
    l = float(df_d["Low"].iloc[pos_idx])
    c = float(df_d["Close"].iloc[pos_idx])
    ema20 = float(calc_ema(df_d["Close"], 20).iloc[pos_idx])
    candle_ts = str(df_d.index[pos_idx])[:10]

    still_open: List[Dict] = []
    for pos in ledger["open_positions"]:
        if pos["symbol"] != symbol:
            still_open.append(pos)
            continue

        if candle_ts <= pos["entry_date"]:
            still_open.append(pos)
            continue

        entry = float(pos["entry_price"])
        sl = float(pos["sl"])
        target = float(pos["target"])
        partial_t = float(pos["partial_target"])
        rem_qty = int(pos["rem_qty"])
        display_sym = pos["display_sym"]

        # 1. Check SL Hit first (conservative)
        if l <= sl:
            exit_p = min(o, sl) if o < sl else sl
            rem_pnl = round((exit_p - entry) * rem_qty, 2)
            total_pnl = round(float(pos.get("partial_pnl", 0.0)) + rem_pnl, 2)
            status = "🛡️ BREAKEVEN EXIT" if (pos.get("partial_booked") and sl >= entry) else "❌ SL HIT"
            ledger["realized_pnl"] = round(float(ledger["realized_pnl"]) + rem_pnl, 2)
            closed = dict(pos)
            closed.update({
                "exit_date": candle_ts,
                "exit_price": round(exit_p, 4),
                "total_pnl": total_pnl,
                "return_pct": round((total_pnl / float(pos["invested_inr"])) * 100.0, 2),
                "status": status,
                "rem_qty": 0,
            })
            ledger["closed_trades"].append(closed)
            events.append(f"{display_sym}: {status} ({total_pnl:+.0f})")
            if notify:
                send_telegram(
                    cfg,
                    f"{status} | 📝 PAPER CLOSED ({_format_mode_tag(pos['mode'])})\n"
                    f"Stock: {display_sym} | Exit: ₹{exit_p:.2f} (Entry: ₹{entry:.2f})\n"
                    f"Trade Net P&L: ₹{total_pnl:+,.0f} ({closed['return_pct']:+.2f}%)\n"
                    f"Total Realized P&L: ₹{ledger['realized_pnl']:+,.0f}",
                )
            continue

        # 2. Check 50% Partial Profit Booking at 1.5R + Move SL to Cost
        if not pos.get("partial_booked") and h >= partial_t and rem_qty >= 2:
            book_qty = max(1, int(rem_qty * partial_pct))
            book_price = max(o, partial_t) if o > partial_t else partial_t
            p_pnl = round((book_price - entry) * book_qty, 2)
            pos["partial_booked"] = True
            pos["partial_qty"] = book_qty
            pos["partial_exit_price"] = round(book_price, 4)
            pos["partial_exit_date"] = candle_ts
            pos["partial_pnl"] = p_pnl
            pos["rem_qty"] = rem_qty - book_qty
            rem_qty = pos["rem_qty"]
            if move_sl_cost:
                pos["sl"] = round(entry, 4)
                sl = pos["sl"]
            ledger["realized_pnl"] = round(float(ledger["realized_pnl"]) + p_pnl, 2)
            events.append(f"{display_sym}: 50% BOOKED @ {book_price:.2f} ({p_pnl:+.0f})")
            if notify:
                send_telegram(
                    cfg,
                    f"💰 {prefix} PAPER 50% PROFIT BOOKED (1.5R) | {_format_mode_tag(pos['mode'])}\n"
                    f"Stock: {display_sym} | Booked {book_qty} qty @ ₹{book_price:.2f} (Profit: ₹{p_pnl:+,.0f})\n"
                    f"Remaining {rem_qty} qty SL moved to COST (₹{sl:.2f}) — ♾️ Unlimited 20 EMA Trail Active!",
                )

        # 3. Fixed Target Exit ONLY if unlimited_ema20_trail is disabled
        if (not unlimited_trail) and h >= target:
            exit_p = max(o, target) if o > target else target
            rem_pnl = round((exit_p - entry) * rem_qty, 2)
            total_pnl = round(float(pos.get("partial_pnl", 0.0)) + rem_pnl, 2)
            ledger["realized_pnl"] = round(float(ledger["realized_pnl"]) + rem_pnl, 2)
            closed = dict(pos)
            closed.update({
                "exit_date": candle_ts,
                "exit_price": round(exit_p, 4),
                "total_pnl": total_pnl,
                "return_pct": round((total_pnl / float(pos["invested_inr"])) * 100.0, 2),
                "status": "🎯 TARGET HIT",
                "rem_qty": 0,
            })
            ledger["closed_trades"].append(closed)
            events.append(f"{display_sym}: 🎯 TARGET HIT ({total_pnl:+.0f})")
            if notify:
                send_telegram(
                    cfg,
                    f"🎯 TARGET HIT | 📝 PAPER CLOSED ({_format_mode_tag(pos['mode'])})\n"
                    f"Stock: {display_sym} | Exit: ₹{exit_p:.2f} (Entry: ₹{entry:.2f})\n"
                    f"Trade Net P&L: ₹{total_pnl:+,.0f} ({closed['return_pct']:+.2f}%)\n"
                    f"Total Realized P&L: ₹{ledger['realized_pnl']:+,.0f}",
                )
            continue

        # 4. 20 EMA Trend Reversal Exit (captures unlimited upside runners!)
        if c < ema20:
            rem_pnl = round((c - entry) * rem_qty, 2)
            total_pnl = round(float(pos.get("partial_pnl", 0.0)) + rem_pnl, 2)
            ledger["realized_pnl"] = round(float(ledger["realized_pnl"]) + rem_pnl, 2)
            closed = dict(pos)
            closed.update({
                "exit_date": candle_ts,
                "exit_price": round(c, 4),
                "total_pnl": total_pnl,
                "return_pct": round((total_pnl / float(pos["invested_inr"])) * 100.0, 2),
                "status": "🏆 20EMA TRAIL EXIT" if total_pnl > 0 else "🔄 20EMA EXIT",
                "rem_qty": 0,
            })
            ledger["closed_trades"].append(closed)
            events.append(f"{display_sym}: {closed['status']} ({total_pnl:+.0f})")
            if notify:
                send_telegram(
                    cfg,
                    f"{closed['status']} | 📝 PAPER CLOSED ({_format_mode_tag(pos['mode'])})\n"
                    f"Stock: {display_sym} | Exit: ₹{c:.2f} (Entry: ₹{entry:.2f})\n"
                    f"Trade Net P&L: ₹{total_pnl:+,.0f} ({closed['return_pct']:+.2f}%)\n"
                    f"Total Realized P&L: ₹{ledger['realized_pnl']:+,.0f}",
                )
            continue

        # Still Open — Update live mark-to-market
        pos["last_price"] = round(c, 4)
        pos["last_date"] = candle_ts
        pos["unrealized_pnl"] = round((c - entry) * rem_qty, 2)
        still_open.append(pos)

    ledger["open_positions"] = still_open
    return events


# ---------------------------------------------------------------------------
# Full Batch Scan Runner (Top 3 Profit Engines + Early BOSS)
# ---------------------------------------------------------------------------

def run_full_scan(cfg: Dict, state: Dict) -> int:
    settings = cfg["settings"]
    watch = cfg["watchlists"]
    batch_size = int(settings.get("batch_size", 50))
    delay = float(settings.get("request_delay_seconds", 0.25))
    min_price = float(settings.get("min_nse_price", 50.0))
    min_turnover = float(settings.get("min_nse_avg_turnover_inr", 50000000))

    enable_nr7 = settings.get("enable_nr7_breakout", True)
    enable_ema20 = settings.get("enable_ema20_pullback", True)
    enable_st = settings.get("enable_supertrend_flip", True)
    enable_eb = settings.get("enable_early_boss", True)

    prefix = cfg["telegram"].get("alert_prefix", "[MULTI-SCANNER]")
    active_map = state.setdefault("active_positions", {})
    paper_ledger = load_paper_ledger(cfg)
    alerts_sent = 0

    nse_syms = watch.get("stocks_nse", [])
    comm_syms = watch.get("commodities", [])
    crypto_syms = watch.get("crypto_binance", [])

    nifty_sym = settings.get("nifty_benchmark_symbol", "^NSEI")
    yf_list = nse_syms + comm_syms
    yf_daily_list = [nifty_sym] + yf_list
    log.info(
        "Batch downloading data for %d NSE + %d Commodities + %d Crypto...",
        len(nse_syms),
        len(comm_syms),
        len(crypto_syms),
    )
    yf_data = {
        "1d": fetch_yfinance_batch(yf_daily_list, "1d", batch_size=batch_size, delay=delay),
        "1w": fetch_yfinance_batch(yf_list, "1w", batch_size=batch_size, delay=delay) if enable_eb else {},
        "1m": fetch_yfinance_batch(yf_list, "1m", batch_size=batch_size, delay=delay) if enable_eb else {},
    }

    df_nifty = yf_data["1d"].get(nifty_sym)
    nifty_idx = get_daily_eval_offset(df_nifty, "NSE", include_live=False)
    nifty_tide = get_nifty_market_tide(df_nifty, cfg, eval_idx=nifty_idx)
    paper_ledger["market_regime"] = nifty_tide["regime"]
    log.info(
        "Nifty 50 Market Tide: %s (Close %.2f vs 20 EMA %.2f -> Paper Size %.0f%%)",
        nifty_tide["regime"], nifty_tide["close"], nifty_tide["ema20"], nifty_tide["size_mult"] * 100,
    )

    crypto_data: Dict[str, Dict[str, Optional[pd.DataFrame]]] = {"1d": {}, "1w": {}, "1m": {}}
    if crypto_syms:
        tfs = ("1d", "1w", "1m") if enable_eb else ("1d",)
        for sym in crypto_syms:
            for tf in tfs:
                crypto_data[tf][sym] = fetch_binance_klines(sym, tf)
                time.sleep(0.08)

    all_assets: List[Tuple[str, str]] = (
        [("NSE", s) for s in nse_syms]
        + [("COMMODITY", s) for s in comm_syms]
        + [("CRYPTO", s) for s in crypto_syms]
    )

    def _get_df(market: str, sym: str, tf: str) -> Optional[pd.DataFrame]:
        return crypto_data[tf].get(sym) if market == "CRYPTO" else yf_data[tf].get(sym)

    mode_tfs = [
        ("NR7-BREAKOUT", "1d"),
        ("20EMA-PULLBACK", "1d"),
        ("SUPERTREND-FLIP", "1d"),
        ("EARLY-BOSS", "D+W+M"),
    ]

    for market, symbol in all_assets:
        df_d = _get_df(market, symbol, "1d")
        df_w = _get_df(market, symbol, "1w")
        df_m = _get_df(market, symbol, "1m")
        d_idx = get_daily_eval_offset(df_d, market, include_live=False)

        # 1. Check Trend Reversal / SL Hit on active signals
        for mode_key, label_tf in mode_tfs:
            pos_key = f"{symbol}|{mode_key}"
            if pos_key in active_map and df_d is not None:
                rev_sig = check_trend_reversal(df_d, label_tf, active_map[pos_key], eval_idx=d_idx)
                if rev_sig:
                    send_telegram(cfg, format_telegram_message(prefix, market, symbol, rev_sig))
                    del active_map[pos_key]
                    alerts_sent += 1
                    log.info("REVERSAL SENT: %s %s (%s)", symbol, mode_key, rev_sig["reason"])

        # 1b. Update & Check Auto Paper Exits / 50% Partial Booking (NSE Stocks)
        if market == "NSE" and df_d is not None:
            process_paper_exits(paper_ledger, symbol, df_d, d_idx, cfg, prefix, notify=True)

        # Liquidity filter for NSE stocks
        if market == "NSE" and not passes_nse_liquidity(df_d, min_price, min_turnover, eval_idx=d_idx):
            continue

        # 2. Evaluate Top 3 Profit Engines + Early BOSS
        candidates: List[Tuple[str, Optional[Dict]]] = []
        if enable_nr7:
            candidates.append(("NR7-BREAKOUT", evaluate_nr7_breakout(df_d, eval_idx=d_idx)))
        if enable_ema20:
            candidates.append(("20EMA-PULLBACK", evaluate_ema20_pullback(df_d, eval_idx=d_idx)))
        if enable_st:
            candidates.append(("SUPERTREND-FLIP", evaluate_supertrend_flip(df_d, eval_idx=d_idx)))
        if enable_eb:
            candidates.append(("EARLY-BOSS", evaluate_early_boss(df_d, df_w, df_m, daily_idx=d_idx)))

        for mode_key, sig in candidates:
            if not sig:
                continue
            if sig["direction"] == "BUY" and not settings.get("enable_buy_alerts", True):
                continue
            if sig["direction"] == "SELL" and not settings.get("enable_sell_alerts", True):
                continue

            dedup_key = f"{symbol}|{mode_key}|{sig['direction']}"
            if state.get(dedup_key) == sig["candle_ts"]:
                continue

            if market == "NSE" and sig["direction"] == "BUY":
                is_ext, ext_note = check_extension_guard(df_d, d_idx, cfg)
                sig["extended"] = is_ext
                sig["extended_note"] = ext_note

            send_telegram(cfg, format_telegram_message(prefix, market, symbol, sig))
            state[dedup_key] = sig["candle_ts"]
            active_map[f"{symbol}|{mode_key}"] = {
                "mode": sig["mode"],
                "direction": sig["direction"],
                "entry_price": sig["price"],
                "sl": sig["sl"],
                "candle_ts": sig["candle_ts"],
            }
            alerts_sent += 1
            log.info("ALERT SENT: %s %s %s @ %s", symbol, mode_key, sig["direction"], sig["price"])
            # Auto-open paper trade for NSE BUY alerts (respects Nifty Tide, No-Chase, 5/day limit)
            open_paper_trade(paper_ledger, market, symbol, sig, cfg, prefix, nifty_tide=nifty_tide, notify=True)

    paper_ledger["last_updated"] = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    save_json(PAPER_FILE, paper_ledger)
    save_json(STATE_FILE, state)
    return alerts_sent


# ---------------------------------------------------------------------------
# Fast Vectorized Historical Backtest Engine (Real Market Data, Zero Lookahead)
# ---------------------------------------------------------------------------

def _precompute_tf_bias_series(df_tf: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Precomputes closed-bar Weekly/Monthly Mid-BB + RSI bias for O(log N) lookup."""
    if df_tf is None or len(df_tf) < 25:
        return None
    mid, _, _ = calc_bollinger_bands(df_tf["Close"], 20, 2.0)
    rsi = calc_rsi(df_tf["Close"], 14)
    m_prev = mid.shift(1)
    bull = (df_tf["Close"] > mid) & (mid >= m_prev) & (rsi > 55.0)
    bear = (df_tf["Close"] < mid) & (mid <= m_prev) & (rsi < 45.0)
    return pd.DataFrame(
        {"bull": bull.fillna(False), "bear": bear.fillna(False), "rsi": rsi.fillna(50.0)},
        index=df_tf.index,
    )


def _lookup_closed_tf_bias(bias_df: Optional[pd.DataFrame], signal_ts: pd.Timestamp) -> Tuple[bool, bool, float]:
    """Finds the latest completed W/M candle strictly before or at signal_ts (excluding current forming bar)."""
    if bias_df is None or bias_df.empty:
        return False, False, 50.0
    sig_naive = signal_ts.tz_localize(None) if signal_ts.tzinfo is not None else signal_ts
    idx = bias_df.index.tz_localize(None) if bias_df.index.tzinfo is not None else bias_df.index
    pos = int(idx.searchsorted(sig_naive, side="right")) - 1
    if pos < 1:
        return False, False, 50.0
    if idx[pos] >= sig_naive and pos >= 1:
        pos -= 1
    row = bias_df.iloc[pos]
    return bool(row["bull"]), bool(row["bear"]), float(row["rsi"])


def _simulate_trade_outcome(
    df_d: pd.DataFrame,
    ema20_s: pd.Series,
    entry_idx: int,
    direction: str,
    entry_price: float,
    sl: float,
    target: float,
) -> Dict:
    """Walks forward on real daily candles from entry_idx + 1 to compute real exit & Return %."""
    n = len(df_d)
    for j in range(entry_idx + 1, n):
        o = float(df_d["Open"].iloc[j])
        h = float(df_d["High"].iloc[j])
        l = float(df_d["Low"].iloc[j])
        c = float(df_d["Close"].iloc[j])
        ema20_val = float(ema20_s.iloc[j])
        exit_ts = str(df_d.index[j])[:10]

        if direction == "BUY":
            if l <= sl:
                exit_p = min(o, sl) if o < sl else sl
                ret = ((exit_p - entry_price) / entry_price) * 100.0
                return {"status": "❌ SL HIT", "exit_price": round(exit_p, 4), "exit_date": exit_ts, "exit_idx": j, "hold_days": j - entry_idx, "return_pct": round(ret, 2)}
            if h >= target:
                exit_p = max(o, target) if o > target else target
                ret = ((exit_p - entry_price) / entry_price) * 100.0
                return {"status": "🎯 TARGET HIT", "exit_price": round(exit_p, 4), "exit_date": exit_ts, "exit_idx": j, "hold_days": j - entry_idx, "return_pct": round(ret, 2)}
            if c < ema20_val:
                ret = ((c - entry_price) / entry_price) * 100.0
                return {"status": "🔄 20EMA EXIT", "exit_price": round(c, 4), "exit_date": exit_ts, "exit_idx": j, "hold_days": j - entry_idx, "return_pct": round(ret, 2)}
        else:
            if h >= sl:
                exit_p = max(o, sl) if o > sl else sl
                ret = ((entry_price - exit_p) / entry_price) * 100.0
                return {"status": "❌ SL HIT", "exit_price": round(exit_p, 4), "exit_date": exit_ts, "exit_idx": j, "hold_days": j - entry_idx, "return_pct": round(ret, 2)}
            if l <= target:
                exit_p = min(o, target) if o < target else target
                ret = ((entry_price - exit_p) / entry_price) * 100.0
                return {"status": "🎯 TARGET HIT", "exit_price": round(exit_p, 4), "exit_date": exit_ts, "exit_idx": j, "hold_days": j - entry_idx, "return_pct": round(ret, 2)}
            if c > ema20_val:
                ret = ((entry_price - c) / entry_price) * 100.0
                return {"status": "🔄 20EMA EXIT", "exit_price": round(c, 4), "exit_date": exit_ts, "exit_idx": j, "hold_days": j - entry_idx, "return_pct": round(ret, 2)}

    last_c = float(df_d["Close"].iloc[-1])
    last_ts = str(df_d.index[-1])[:10]
    ret = ((last_c - entry_price) / entry_price) * 100.0 if direction == "BUY" else ((entry_price - last_c) / entry_price) * 100.0
    return {"status": "⏳ OPEN", "exit_price": round(last_c, 4), "exit_date": last_ts, "exit_idx": n - 1, "hold_days": (n - 1) - entry_idx, "return_pct": round(ret, 2)}


def backtest_asset_history(
    market: str,
    symbol: str,
    df_d: Optional[pd.DataFrame],
    df_w: Optional[pd.DataFrame],
    df_m: Optional[pd.DataFrame],
    lookback_days: int = 60,
    run_nr7: bool = True,
    run_ema20: bool = True,
    run_st: bool = True,
    run_eb: bool = True,
    apply_liq: bool = True,
    min_price: float = 50.0,
    min_turnover: float = 50000000.0,
) -> List[Dict]:
    """Runs fast, zero-lookahead historical backtest on one asset over the last `lookback_days` trading days."""
    trades: List[Dict] = []
    if df_d is None or len(df_d) < 60:
        return trades

    d = df_d.copy()
    d["ema20"] = calc_ema(d["Close"], 20)
    d["ema50"] = calc_ema(d["Close"], 50)
    d["ema200"] = calc_ema(d["Close"], 200)
    d["bb_mid"], d["bb_up"], d["bb_dn"] = calc_bollinger_bands(d["Close"], 20, 2.0)
    d["rsi"] = calc_rsi(d["Close"], 14)
    d["atr"] = calc_atr(d, 14)
    d["vol_avg20"] = d["Volume"].rolling(20).mean()
    d["turnover20"] = (d["Close"] * d["Volume"]).rolling(20).mean()
    d["rng"] = d["High"] - d["Low"]
    d["nr7_min"] = d["rng"].rolling(7).min()
    if run_st:
        d["st_line"], d["st_dir"] = calc_supertrend(d, 10, 3.0)

    w_bias = _precompute_tf_bias_series(df_w) if run_eb else None
    m_bias = _precompute_tf_bias_series(df_m) if run_eb else None

    n = len(d)
    start_pos = max(25, n - lookback_days)
    next_nr7 = -1
    next_ema20 = -1
    next_st = -1
    next_eb = -1
    display_sym = COMMODITY_LABELS.get(symbol, symbol.replace(".NS", ""))

    for pos in range(start_pos, n):
        close = float(d["Close"].iloc[pos])
        if market == "NSE" and apply_liq:
            t20 = d["turnover20"].iloc[pos]
            if close < min_price or pd.isna(t20) or float(t20) < min_turnover:
                continue

        vol_avg = d["vol_avg20"].iloc[pos]
        if pd.isna(vol_avg) or float(vol_avg) <= 0:
            continue

        open_p = float(d["Open"].iloc[pos])
        high = float(d["High"].iloc[pos])
        low = float(d["Low"].iloc[pos])
        rng = max(high - low, 1e-9)
        rsi = float(d["rsi"].iloc[pos])
        prev_rsi = float(d["rsi"].iloc[pos - 1])
        atr = float(d["atr"].iloc[pos])
        vol_ratio = float(d["Volume"].iloc[pos] / vol_avg)
        ema20 = float(d["ema20"].iloc[pos])
        ema50 = float(d["ema50"].iloc[pos])
        ema200 = float(d["ema200"].iloc[pos])
        strong_green = close > open_p and ((close - low) / rng >= 0.55)
        ts_str = str(d.index[pos])[:10]

        # 1. 🏆 NR7 Breakout (requires >= 200 bars)
        if run_nr7 and pos >= 200 and pos > next_nr7:
            prev_nr7_min = d["nr7_min"].iloc[pos - 1]
            prev_rng = float(d["rng"].iloc[pos - 1])
            prev_high = float(d["High"].iloc[pos - 1])
            if not pd.isna(prev_nr7_min) and prev_rng <= float(prev_nr7_min) + 1e-9:
                if close > ema50 > ema200 and close > prev_high and strong_green and vol_ratio >= 1.3 and 50.0 <= rsi <= 72.0:
                    raw_sl = min(ema20, close - 1.8 * atr)
                    if raw_sl >= close:
                        raw_sl = close - 1.8 * atr
                    sl = round(raw_sl, 4)
                    risk = max(close - sl, atr)
                    target = round(close + 2.5 * risk, 4)
                    out = _simulate_trade_outcome(d, d["ema20"], pos, "BUY", close, sl, target)
                    next_nr7 = out["exit_idx"]
                    trades.append({
                        "Signal Date": ts_str, "Market": market, "Symbol": display_sym,
                        "Mode": "🏆 NR7-BREAKOUT", "Direction": "🟢 BUY",
                        "Entry Price": round(close, 4), "SL": sl, "Target": target,
                        "Exit Price": out["exit_price"], "Exit Date": out["exit_date"],
                        "Hold Days": out["hold_days"], "Return %": out["return_pct"], "Status": out["status"],
                        "Setup": f"NR7 Breakout > {prev_high:.2f} | RSI {rsi:.1f} + Vol {vol_ratio:.1f}x",
                    })

        # 2. 🎯 20 EMA Pullback (requires >= 200 bars)
        if run_ema20 and pos >= 200 and pos > next_ema20:
            if close > ema50 > ema200 and low <= ema20 * 1.01 and close > ema20 and strong_green and 45.0 <= rsi <= 65.0 and vol_ratio >= 1.2:
                sl = round(close - 2.0 * atr, 4)
                risk = max(close - sl, atr)
                target = round(close + 2.5 * risk, 4)
                out = _simulate_trade_outcome(d, d["ema20"], pos, "BUY", close, sl, target)
                next_ema20 = out["exit_idx"]
                trades.append({
                    "Signal Date": ts_str, "Market": market, "Symbol": display_sym,
                    "Mode": "🎯 20EMA-PULLBACK", "Direction": "🟢 BUY",
                    "Entry Price": round(close, 4), "SL": sl, "Target": target,
                    "Exit Price": out["exit_price"], "Exit Date": out["exit_date"],
                    "Hold Days": out["hold_days"], "Return %": out["return_pct"], "Status": out["status"],
                    "Setup": f"20 EMA ({ema20:.2f}) Bounce | RSI {rsi:.1f} + Vol {vol_ratio:.1f}x",
                })

        # 3. ⚡ SuperTrend(10,3) Flip + Vol (requires >= 200 bars)
        if run_st and pos >= 200 and pos > next_st:
            st_now = int(d["st_dir"].iloc[pos])
            st_prev = int(d["st_dir"].iloc[pos - 1])
            st_line = float(d["st_line"].iloc[pos])
            if st_prev == -1 and st_now == 1 and close > ema50 and strong_green and vol_ratio >= 1.3 and 50.0 <= rsi <= 75.0:
                raw_sl = min(st_line, close - 1.8 * atr)
                if raw_sl >= close:
                    raw_sl = close - 1.8 * atr
                sl = round(raw_sl, 4)
                risk = max(close - sl, atr)
                target = round(close + 2.5 * risk, 4)
                out = _simulate_trade_outcome(d, d["ema20"], pos, "BUY", close, sl, target)
                next_st = out["exit_idx"]
                trades.append({
                    "Signal Date": ts_str, "Market": market, "Symbol": display_sym,
                    "Mode": "⚡ SUPERTREND-FLIP", "Direction": "🟢 BUY",
                    "Entry Price": round(close, 4), "SL": sl, "Target": target,
                    "Exit Price": out["exit_price"], "Exit Date": out["exit_date"],
                    "Hold Days": out["hold_days"], "Return %": out["return_pct"], "Status": out["status"],
                    "Setup": f"SuperTrend(10,3) Flip > 50 EMA | RSI {rsi:.1f} + Vol {vol_ratio:.1f}x",
                })

        # 4. 🔥 Early BOSS
        if run_eb and pos > next_eb and w_bias is not None and m_bias is not None:
            bb_up = d["bb_up"].iloc[pos]
            bb_dn = d["bb_dn"].iloc[pos]
            prev_up = d["bb_up"].iloc[pos - 1]
            prev_dn = d["bb_dn"].iloc[pos - 1]
            if not (pd.isna(bb_up) or pd.isna(prev_up)):
                w_bull, w_bear, _ = _lookup_closed_tf_bias(w_bias, d.index[pos])
                m_bull, m_bear, _ = _lookup_closed_tf_bias(m_bias, d.index[pos])
                prev_c = float(d["Close"].iloc[pos - 1])
                fresh_up = prev_c <= float(prev_up) and close > float(bb_up)
                fresh_dn = prev_c >= float(prev_dn) and close < float(bb_dn)
                eb_buy = w_bull and m_bull and fresh_up and 55.0 <= rsi <= 68.0 and rsi > prev_rsi and vol_ratio >= 1.8 and ((close - low) / rng >= 0.70)
                eb_sell = w_bear and m_bear and fresh_dn and 32.0 <= rsi <= 45.0 and rsi < prev_rsi and vol_ratio >= 1.8 and ((high - close) / rng >= 0.70)
                if eb_buy or eb_sell:
                    direction = "BUY" if eb_buy else "SELL"
                    sl = round(min(low, close - 1.5 * atr), 4) if direction == "BUY" else round(max(high, close + 1.5 * atr), 4)
                    risk = max(abs(close - sl), atr)
                    target = round(close + 2.5 * risk, 4) if direction == "BUY" else round(close - 2.5 * risk, 4)
                    out = _simulate_trade_outcome(d, d["ema20"], pos, direction, close, sl, target)
                    next_eb = out["exit_idx"]
                    trades.append({
                        "Signal Date": ts_str, "Market": market, "Symbol": display_sym,
                        "Mode": "🔥 EARLY-BOSS", "Direction": "🟢 BUY" if direction == "BUY" else "🔴 SELL",
                        "Entry Price": round(close, 4), "SL": sl, "Target": target,
                        "Exit Price": out["exit_price"], "Exit Date": out["exit_date"],
                        "Hold Days": out["hold_days"], "Return %": out["return_pct"], "Status": out["status"],
                        "Setup": f"BB {'Breakout' if direction == 'BUY' else 'Breakdown'} + W/M Aligned + RSI {rsi:.1f} + Vol {vol_ratio:.1f}x",
                    })

    return trades


# ---------------------------------------------------------------------------
# Offline Self-Test
# ---------------------------------------------------------------------------

def run_self_test(cfg: Dict) -> None:
    log.info("Running offline indicator & 4-engine signal self-test...")

    # 1. Uptrend series (240 bars) for NR7, 20EMA Pullback, SuperTrend Flip
    idx_up = pd.date_range("2025-12-01", periods=240, freq="B", tz=IST)
    base_up = np.linspace(100.0, 220.0, 240) + np.sin(np.linspace(0, 30 * np.pi, 240)) * 5.0
    base_up[-5:-1] -= 4.0
    df_up = pd.DataFrame(
        {
            "Open": base_up - 0.5,
            "High": base_up + 1.5,
            "Low": base_up - 1.5,
            "Close": base_up,
            "Volume": np.full(240, 600000.0),
        },
        index=idx_up,
    )

    # Test NR7 Breakout on last bar
    df_nr7 = df_up.copy()
    # Make bar -2 an ultra-narrow NR7 candle
    df_nr7.iloc[-2, df_nr7.columns.get_loc("High")] = df_nr7["Close"].iloc[-2] + 0.1
    df_nr7.iloc[-2, df_nr7.columns.get_loc("Low")] = df_nr7["Close"].iloc[-2] - 0.1
    # Make bar -1 a strong green breakout above prev High with 2x vol
    df_nr7.iloc[-1, df_nr7.columns.get_loc("Open")] = df_nr7["Close"].iloc[-2]
    df_nr7.iloc[-1, df_nr7.columns.get_loc("Low")] = df_nr7["Close"].iloc[-2] - 0.2
    df_nr7.iloc[-1, df_nr7.columns.get_loc("Close")] = df_nr7["Close"].iloc[-2] + 4.0
    df_nr7.iloc[-1, df_nr7.columns.get_loc("High")] = df_nr7["Close"].iloc[-2] + 4.5
    df_nr7.iloc[-1, df_nr7.columns.get_loc("Volume")] = 1200000.0
    sig_nr7 = evaluate_nr7_breakout(df_nr7, eval_idx=-1)
    assert sig_nr7 is not None and sig_nr7["mode"] == "NR7-BREAKOUT", f"Expected NR7-BREAKOUT, got {sig_nr7}"

    # Test 20 EMA Pullback
    df_ema = df_up.copy()
    ema20_last = float(calc_ema(df_ema["Close"], 20).iloc[-1])
    df_ema.iloc[-1, df_ema.columns.get_loc("Low")] = ema20_last * 0.995
    df_ema.iloc[-1, df_ema.columns.get_loc("Open")] = ema20_last * 1.002
    df_ema.iloc[-1, df_ema.columns.get_loc("Close")] = ema20_last * 1.025
    df_ema.iloc[-1, df_ema.columns.get_loc("High")] = ema20_last * 1.03
    df_ema.iloc[-1, df_ema.columns.get_loc("Volume")] = 1000000.0
    # Adjust RSI into 45-65 range by adding a mild 5-day pullback before today
    for k in range(-6, -1):
        df_ema.iloc[k, df_ema.columns.get_loc("Close")] -= 3.5
    sig_ema = evaluate_ema20_pullback(df_ema, eval_idx=-1)
    assert sig_ema is not None and sig_ema["mode"] == "20EMA-PULLBACK", f"Expected 20EMA-PULLBACK, got {sig_ema}"

    # Test SuperTrend(10,3) Flip
    df_st = df_up.copy()
    for k in range(-12, -1):
        df_st.iloc[k, df_st.columns.get_loc("Close")] -= 18.0
        df_st.iloc[k, df_st.columns.get_loc("High")] -= 18.0
        df_st.iloc[k, df_st.columns.get_loc("Low")] -= 18.0
    df_st.iloc[-1, df_st.columns.get_loc("Open")] = df_st["Close"].iloc[-2]
    df_st.iloc[-1, df_st.columns.get_loc("Low")] = df_st["Close"].iloc[-2] - 0.5
    df_st.iloc[-1, df_st.columns.get_loc("Close")] = df_st["Close"].iloc[-1] + 8.0
    df_st.iloc[-1, df_st.columns.get_loc("High")] = df_st["Close"].iloc[-1] + 0.5
    df_st.iloc[-1, df_st.columns.get_loc("Volume")] = 1500000.0
    sig_st = evaluate_supertrend_flip(df_st, eval_idx=-1)
    assert sig_st is not None and sig_st["mode"] == "SUPERTREND-FLIP", f"Expected SUPERTREND-FLIP, got {sig_st}"

    # Test Early BOSS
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

    # Test Trend Reversal
    df_rev = df_nr7.copy()
    df_rev.iloc[-1, df_rev.columns.get_loc("Close")] = 150.0
    df_rev.iloc[-1, df_rev.columns.get_loc("Low")] = 148.0
    sig_rev = check_trend_reversal(
        df_rev, "1d",
        {"mode": "NR7-BREAKOUT", "direction": "BUY", "entry_price": sig_nr7["price"], "sl": sig_nr7["sl"], "candle_ts": "2026-10-01"},
        eval_idx=-1,
    )
    assert sig_rev is not None and sig_rev["direction"] == "REVERSAL", f"Expected REVERSAL, got {sig_rev}"

    # Test Backtest
    bt_trades = backtest_asset_history(
        "NSE", "RELIANCE.NS", df_nr7, df_eb_w, df_eb_m,
        lookback_days=30, run_nr7=True, run_ema20=True, run_st=True, run_eb=False, apply_liq=True,
    )
    assert len(bt_trades) >= 1 and "Return %" in bt_trades[0], f"Expected backtest trade, got {bt_trades}"

    # Test Auto Paper Trader v2 (₹3L Cap, ₹50k/Trade, 5/Day Cap, Nifty WEAK 50% Size, No-Chase, Unlimited 20EMA Trail)
    test_ledger = {
        "virtual_capital_inr": 300000.0,
        "max_deployed_basket_inr": 250000.0,
        "market_regime": "BULL",
        "realized_pnl": 0.0,
        "open_positions": [],
        "closed_trades": [],
        "last_updated": "",
    }
    bull_tide = {"regime": "BULL", "size_mult": 1.0}
    weak_tide = {"regime": "WEAK", "size_mult": 0.5}

    # 1) Normal BULL entry -> ₹50,000 cap -> 500 qty @ ₹100 (SL ₹92 -> ₹8 risk -> ₹4000/8 = 500 qty)
    sig_bull = {"mode": "NR7-BREAKOUT", "direction": "BUY", "candle_ts": "2026-10-01", "price": 100.0, "sl": 92.0, "target": 120.0}
    opened = open_paper_trade(test_ledger, "NSE", "TEST.NS", sig_bull, cfg, "[TEST]", nifty_tide=bull_tide, notify=False)
    assert opened is not None and opened["init_qty"] == 500, f"Expected 500 qty (₹50k), got {opened}"

    # 2) No-Chase Extended Guard -> must skip
    sig_ext = dict(sig_bull, extended=True, extended_note="EXTENDED")
    assert open_paper_trade(test_ledger, "NSE", "EXT.NS", sig_ext, cfg, "[TEST]", nifty_tide=bull_tide, notify=False) is None

    # 3) Nifty WEAK -> 50% defensive sizing (₹25,000 cap -> 250 qty)
    opened_weak = open_paper_trade(test_ledger, "NSE", "WEAKTEST.NS", sig_bull, cfg, "[TEST]", nifty_tide=weak_tide, notify=False)
    assert opened_weak is not None and opened_weak["init_qty"] == 250, f"Expected 250 qty in WEAK market, got {opened_weak}"

    # 4) Daily limit 5 trades/day -> open 3 more (total 5), 6th must be skipped
    for k in range(3):
        o_k = open_paper_trade(test_ledger, "NSE", f"DAY{k}.NS", sig_bull, cfg, "[TEST]", nifty_tide=bull_tide, notify=False)
        assert o_k is not None
    assert open_paper_trade(test_ledger, "NSE", "DAY6.NS", sig_bull, cfg, "[TEST]", nifty_tide=bull_tide, notify=False) is None

    # 5) Unlimited 20EMA Runner: Day 2 hits 1.5R (112) -> books 50%; Day 3 rockets to 135 (past 2.5R=120!) and STAYS OPEN; Day 4 breaks 20EMA -> exits with big profit
    idx_pt = pd.date_range("2026-09-10", periods=32, freq="B", tz=IST)
    df_pt = pd.DataFrame(
        {"Open": np.full(32, 100.0), "High": np.full(32, 101.0), "Low": np.full(32, 99.0), "Close": np.full(32, 100.0), "Volume": np.full(32, 500000.0)},
        index=idx_pt,
    )
    df_pt.iloc[-3] = [104.0, 113.0, 103.0, 112.0, 500000.0]  # Hits 1.5R (112.0) -> 50% booked + SL->100
    df_pt.iloc[-2] = [115.0, 136.0, 114.0, 135.0, 500000.0]  # Passes 2.5R (120.0) -> MUST STAY OPEN (Unlimited Trail)
    df_pt.iloc[-1] = [105.0, 106.0, 101.0, 102.0, 500000.0]  # Closes below 20EMA (~104.5) -> 20EMA Trail Exit
    process_paper_exits(test_ledger, "TEST.NS", df_pt, -3, cfg, "[TEST]", notify=False)
    t_pos = [x for x in test_ledger["open_positions"] if x["symbol"] == "TEST.NS"][0]
    assert t_pos["partial_booked"] is True and t_pos["sl"] == 100.0
    process_paper_exits(test_ledger, "TEST.NS", df_pt, -2, cfg, "[TEST]", notify=False)
    assert any(x["symbol"] == "TEST.NS" for x in test_ledger["open_positions"]), "Must stay open past 2.5R for Unlimited 20EMA Trail!"
    process_paper_exits(test_ledger, "TEST.NS", df_pt, -1, cfg, "[TEST]", notify=False)
    assert not any(x["symbol"] == "TEST.NS" for x in test_ledger["open_positions"])
    assert test_ledger["closed_trades"][-1]["status"] == "🏆 20EMA TRAIL EXIT"

    prefix = cfg["telegram"]["alert_prefix"]
    log.info(
        "ALL 4-ENGINE SELF-TESTS PASSED!\n\nSample NR7 Alert:\n%s\n\nSample 20EMA Alert:\n%s\n\nSample SuperTrend Alert:\n%s\n\nSample EARLY-BOSS Alert:\n%s",
        format_telegram_message(prefix, "NSE", "TRENT.NS", sig_nr7),
        format_telegram_message(prefix, "NSE", "BEL.NS", sig_ema),
        format_telegram_message(prefix, "NSE", "MCX.NS", sig_st),
        format_telegram_message(prefix, "NSE", "CDSL.NS", sig_eb),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Top 3 + Early BOSS Multi-Asset Scanner")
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
    if args.scan_now:
        count = run_full_scan(cfg, state)
        log.info("Batch scan complete. Total alerts sent: %d", count)
        return

    poll = int(cfg["settings"].get("poll_interval_seconds", 300))
    log.info("Starting continuous scanner loop (poll every %ds)...", poll)
    while True:
        try:
            count = run_full_scan(cfg, state)
            log.info("Cycle complete. Alerts sent: %d", count)
        except Exception as exc:
            log.exception("Scan cycle error: %s", exc)
        time.sleep(poll)


if __name__ == "__main__":
    main()
