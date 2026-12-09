#!/usr/bin/env python3
"""
Multi-Asset, Multi-Timeframe Trend Confirmation Scanner + Telegram Alerts
Markets: Indian Stocks (NSE via yfinance), Commodities (Futures via yfinance), Crypto (Binance Public API)
Timeframes: Intraday (5m, 10m, 15m, 30m, 1h), Swing (1d), Long-Term (1w, 1m)
Signals: Both BUY (Long) and SELL (Short / Exit Warning) on confirmed closed candles.
Designed to run lightweight & isolated on Android Termux alongside other strategies.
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
    "NG=F": "NATURAL GAS",
    "HG=F": "COPPER",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("multi_scanner")


# ---------------------------------------------------------------------------
# Pure Pandas / NumPy Technical Indicators (No TA-Lib C-build needed on Termux)
# ---------------------------------------------------------------------------

def calc_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def calc_bollinger_bands(close: pd.Series, period: int = 20, std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std(ddof=0)
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return mid, upper, lower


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


def calc_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )

    atr = calc_atr(df, period).replace(0, np.nan)
    plus_di = 100.0 * (plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr)
    minus_di = 100.0 * (minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr)

    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * ((plus_di - minus_di).abs() / di_sum)
    adx = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return adx.fillna(0.0)


def calc_session_vwap(df: pd.DataFrame) -> pd.Series:
    """Computes session-reset VWAP grouped by calendar date (IST)."""
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].fillna(0.0)
    tp_vol = typical_price * vol

    idx = df.index
    if getattr(idx, "tz", None) is not None:
        dates = idx.tz_convert(IST).date
    else:
        dates = idx.date

    cum_tp_vol = tp_vol.groupby(dates).cumsum()
    cum_vol = vol.groupby(dates).cumsum().replace(0, np.nan)
    return cum_tp_vol / cum_vol


def resample_5m_to_10m(df_5m: pd.DataFrame) -> pd.DataFrame:
    """Resamples 5-minute OHLCV candles cleanly into 10-minute candles aligned to session start."""
    if df_5m.empty:
        return df_5m
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    return (
        df_5m.resample("10min", origin="start", label="left", closed="left")
        .agg(agg)
        .dropna(subset=["Open", "Close"])
    )


# ---------------------------------------------------------------------------
# Signal Evaluation Engine (Zero Repainting: Evaluates Last Closed Candle)
# ---------------------------------------------------------------------------

def evaluate_intraday(df: pd.DataFrame, tf: str) -> Optional[Dict]:
    """
    Intraday (5m, 10m, 15m, 30m, 1h) BUY & SELL confirmation on last closed candle.
    Rules:
      - BUY:  Close > VWAP, EMA9 > EMA21 > EMA50, ADX > 22, 58 < RSI < 78, Vol >= 1.5x Avg20
      - SELL: Close < VWAP, EMA9 < EMA21 < EMA50, ADX > 22, 22 < RSI < 42, Vol >= 1.5x Avg20
    """
    if df is None or len(df) < 60:
        return None

    data = df.copy()
    data["ema9"] = calc_ema(data["Close"], 9)
    data["ema21"] = calc_ema(data["Close"], 21)
    data["ema50"] = calc_ema(data["Close"], 50)
    data["rsi"] = calc_rsi(data["Close"], 14)
    data["adx"] = calc_adx(data, 14)
    data["atr"] = calc_atr(data, 14)
    data["vwap"] = calc_session_vwap(data)
    data["vol_avg20"] = data["Volume"].rolling(20).mean()

    row = data.iloc[-2]  # Strictly last CLOSED candle
    prev = data.iloc[-3]
    ts = str(data.index[-2])

    if pd.isna(row["vwap"]) or pd.isna(row["vol_avg20"]) or row["vol_avg20"] <= 0:
        return None

    close = float(row["Close"])
    vwap = float(row["vwap"])
    ema9, ema21, ema50 = float(row["ema9"]), float(row["ema21"]), float(row["ema50"])
    rsi = float(row["rsi"])
    adx = float(row["adx"])
    atr = float(row["atr"])
    vol_ratio = float(row["Volume"] / row["vol_avg20"])

    buy_cond = (
        close > vwap
        and ema9 > ema21 > ema50
        and adx > 22.0
        and 58.0 < rsi < 78.0
        and vol_ratio >= 1.5
        and close > float(row["Open"])
    )
    sell_cond = (
        close < vwap
        and ema9 < ema21 < ema50
        and adx > 22.0
        and 22.0 < rsi < 42.0
        and vol_ratio >= 1.5
        and close < float(row["Open"])
    )

    if not buy_cond and not sell_cond:
        return None

    direction = "BUY" if buy_cond else "SELL"
    sl = round(close - 1.5 * atr, 4) if direction == "BUY" else round(close + 1.5 * atr, 4)
    risk = abs(close - sl)
    target = round(close + 2.0 * risk, 4) if direction == "BUY" else round(close - 2.0 * risk, 4)

    fresh_cross = (
        (direction == "BUY" and float(prev["Close"]) <= float(prev["vwap"]))
        or (direction == "SELL" and float(prev["Close"]) >= float(prev["vwap"]))
    )

    return {
        "mode": "INTRADAY",
        "timeframe": tf,
        "direction": direction,
        "candle_ts": ts,
        "price": round(close, 4),
        "sl": sl,
        "target": target,
        "rsi": round(rsi, 1),
        "adx": round(adx, 1),
        "vol_ratio": round(vol_ratio, 2),
        "reason": (
            f"VWAP {'Breakout' if fresh_cross else 'Aligned'} + EMA 9/21/50 Stack + "
            f"ADX {adx:.1f} + RSI {rsi:.1f} + Vol {vol_ratio:.1f}x"
        ),
    }


def evaluate_swing_daily(df: pd.DataFrame) -> Optional[Dict]:
    """
    Swing (1D) BUY & SELL confirmation on last closed daily candle.
    Rules:
      - BUY:  Close > EMA50 > EMA200, EMA20 rising, RSI 55-72, Vol >= 1.5x Avg20,
              AND (20-day High breakout OR pullback within 2.5% of EMA20 with green candle)
      - SELL: Close < EMA50 < EMA200, EMA20 falling, RSI 28-45, Vol >= 1.5x Avg20,
              AND (20-day Low breakdown OR rejection within 2.5% of EMA20 with red candle)
    """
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

    row = data.iloc[-2]
    ema20_prev = float(data["ema20"].iloc[-5])
    ts = str(data.index[-2])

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
        "adx": None,
        "vol_ratio": round(vol_ratio, 2),
        "reason": f"{setup_tag} + EMA 50/200 Aligned + RSI {rsi:.1f} + Vol {vol_ratio:.1f}x",
    }


def evaluate_long_term(df: pd.DataFrame, tf: str, fundamentals: Optional[Dict] = None) -> Optional[Dict]:
    """
    Long-Term (1w, 1m) Stage 2 BUY & Stage 4 SELL/Exit confirmation.
    Rules:
      - BUY:  Close > EMA20 > EMA50, EMA20 rising, RSI > 55 (+ Fundamental filter for NSE)
      - SELL: Close < EMA20 < EMA50, EMA20 falling, RSI < 45 (Exit / Downtrend warning)
    """
    if df is None or len(df) < 55:
        return None

    data = df.copy()
    data["ema20"] = calc_ema(data["Close"], 20)
    data["ema50"] = calc_ema(data["Close"], 50)
    data["rsi"] = calc_rsi(data["Close"], 14)
    data["atr"] = calc_atr(data, 14)

    row = data.iloc[-2]
    ema20_prev = float(data["ema20"].iloc[-4])
    ts = str(data.index[-2])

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
        "adx": None,
        "vol_ratio": None,
        "reason": f"Stage {'2 Uptrend' if direction == 'BUY' else '4 Downtrend'} (EMA 20/50) + RSI {rsi:.1f}{fund_note}",
    }




def evaluate_early_boss(
    df_daily: pd.DataFrame,
    df_weekly: pd.DataFrame,
    df_monthly: pd.DataFrame,
) -> Optional[Dict]:
    """
    Early BOSS (Day-1 Momentum Breakout / Breakdown) across Daily + Weekly + Monthly.
    BUY:
      - Monthly & Weekly: Close > 20 Mid-Band (rising) and RSI(14) > 55
      - Daily (last closed): Fresh crossover above Upper BB(20,2), 55 <= RSI <= 68 (rising),
        Volume >= 1.8x Avg20, Strong close in top 30% of candle range.
    SELL:
      - Monthly & Weekly: Close < 20 Mid-Band (falling) and RSI(14) < 45
      - Daily (last closed): Fresh cross below Lower BB(20,2), 32 <= RSI <= 45 (falling),
        Volume >= 1.8x Avg20, Strong close in bottom 30% of candle range.
    """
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

    row = d.iloc[-2]
    prev = d.iloc[-3]
    ts = str(d.index[-2])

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
        "adx": None,
        "vol_ratio": round(vol_ratio, 2),
        "reason": (
            f"Fresh Daily BB {'Breakout' if direction == 'BUY' else 'Breakdown'} + "
            f"W/M Mid-BB Aligned + RSI D:{rsi:.1f}/W:{w_rsi:.0f}/M:{m_rsi:.0f} + Vol {vol_ratio:.1f}x"
        ),
    }




def check_trend_reversal(df: pd.DataFrame, tf: str, active: Dict) -> Optional[Dict]:
    """
    Checks if an active BUY or SELL signal has hit SL or confirmed a Trend Reversal
    on the latest closed candle.
    """
    if df is None or len(df) < 25 or not active:
        return None

    mode = active.get("mode", "INTRADAY")
    direction = active.get("direction")
    sl = float(active.get("sl", 0.0))
    entry_price = float(active.get("entry_price", 0.0))
    entry_ts = active.get("candle_ts", "")

    data = df.copy()
    row = data.iloc[-2]
    ts = str(data.index[-2])
    if ts == entry_ts:
        return None  # Wait for a newer closed candle after entry

    close = float(row["Close"])
    high = float(row["High"])
    low = float(row["Low"])
    reason = None

    if mode == "INTRADAY":
        data["ema9"] = calc_ema(data["Close"], 9)
        data["ema21"] = calc_ema(data["Close"], 21)
        data["vwap"] = calc_session_vwap(data)
        r = data.iloc[-2]
        if direction == "BUY":
            if sl > 0 and low <= sl:
                reason = f"SL Hit ({sl})"
            elif not pd.isna(r["vwap"]) and close < float(r["vwap"]) and float(r["ema9"]) < float(r["ema21"]):
                reason = "Trend Reversal (Close < VWAP + EMA 9 < EMA 21)"
        elif direction == "SELL":
            if sl > 0 and high >= sl:
                reason = f"SL Hit ({sl})"
            elif not pd.isna(r["vwap"]) and close > float(r["vwap"]) and float(r["ema9"]) > float(r["ema21"]):
                reason = "Trend Reversal (Close > VWAP + EMA 9 > EMA 21)"
    else:
        # SWING, EARLY-BOSS, LONG-TERM
        data["ema20"] = calc_ema(data["Close"], 20)
        ema20 = float(data["ema20"].iloc[-2])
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
# Data Fetchers (Binance Public API for Crypto, yfinance for NSE & Commodities)
# ---------------------------------------------------------------------------

def fetch_binance_klines(symbol: str, tf: str) -> Optional[pd.DataFrame]:
    """Fetches real-time OHLCV candles from Binance Public REST API (no key needed)."""
    tf_map = {
        "5m": ("5m", 150),
        "10m": ("5m", 260),
        "15m": ("15m", 150),
        "30m": ("30m", 150),
        "1h": ("1h", 150),
        "1d": ("1d", 260),
        "1w": ("1w", 120),
        "1m": ("1M", 80),
    }
    if tf not in tf_map:
        return None

    interval, limit = tf_map[tf]
    url = "https://api.binance.com/api/v3/klines"
    try:
        resp = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=10)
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
        df = df.set_index("open_time")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        if tf == "10m":
            df = resample_5m_to_10m(df)
        return df
    except Exception as exc:
        log.warning("Binance fetch failed for %s (%s): %s", symbol, tf, exc)
        return None


def fetch_yfinance_ohlcv(symbol: str, tf: str) -> Optional[pd.DataFrame]:
    """Fetches OHLCV candles for NSE stocks and Commodities via yfinance."""
    if yf is None:
        log.error("yfinance not installed. Run: pip install yfinance")
        return None

    tf_map = {
        "5m": ("5d", "5m"),
        "10m": ("5d", "5m"),
        "15m": ("15d", "15m"),
        "30m": ("30d", "30m"),
        "1h": ("60d", "60m"),
        "1d": ("2y", "1d"),
        "1w": ("5y", "1wk"),
        "1m": ("10y", "1mo"),
    }
    if tf not in tf_map:
        return None

    period, interval = tf_map[tf]
    try:
        df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        needed = ["Open", "High", "Low", "Close", "Volume"]
        if not all(col in df.columns for col in needed):
            return None
        df = df[needed].dropna()
        if tf == "10m":
            df = resample_5m_to_10m(df)
        return df
    except Exception as exc:
        log.warning("yfinance fetch failed for %s (%s): %s", symbol, tf, exc)
        return None


def get_nse_fundamentals(symbol: str, cache: Dict) -> Optional[Dict]:
    """Fetches and caches basic NSE fundamentals once per day."""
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
    except Exception as exc:
        log.debug("Fundamentals unavailable for %s: %s", symbol, exc)
        return None


# ---------------------------------------------------------------------------
# Telegram Delivery & State Management (Anti-Spam)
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
        log.info("[Telegram Disabled] %s", text.replace("\n", " | "))
        return True
    token = os.getenv("TELEGRAM_BOT_TOKEN") or tg.get("bot_token", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or tg.get("chat_id", "")
    if not token or "YOUR_TELEGRAM" in token or not chat_id or "YOUR_TELEGRAM" in chat_id:
        log.warning("Telegram token/chat_id not configured. Printing alert:\n%s", text)
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(url, json={"chat_id": chat_id, "text": text}, timeout=10)
        resp.raise_for_status()
        return True
    except Exception as exc:
        log.error("Telegram send failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Market Hours & Scheduling Helpers
# ---------------------------------------------------------------------------

def is_nse_open(cfg: Dict, now_ist: datetime) -> bool:
    if now_ist.weekday() >= 5:
        return False
    hrs = cfg["settings"]["nse_market_hours_ist"]
    sh, sm = map(int, hrs["start"].split(":"))
    eh, em = map(int, hrs["end"].split(":"))
    start_dt = now_ist.replace(hour=sh, minute=sm, second=0, microsecond=0)
    end_dt = now_ist.replace(hour=eh, minute=em, second=0, microsecond=0)
    return start_dt <= now_ist <= end_dt


def is_timeframe_due(tf: str, now_ist: datetime, last_runs: Dict[str, str]) -> bool:
    """Triggers each timeframe once shortly after its candle closes."""
    minute = now_ist.minute
    hour = now_ist.hour
    key = None

    if tf == "5m" and minute % 5 == 0:
        key = now_ist.strftime("%Y%m%d_%H%M")
    elif tf == "10m" and minute % 10 == 0:
        key = now_ist.strftime("%Y%m%d_%H%M")
    elif tf == "15m" and minute % 15 == 0:
        key = now_ist.strftime("%Y%m%d_%H%M")
    elif tf == "30m" and minute % 30 == 0:
        key = now_ist.strftime("%Y%m%d_%H%M")
    elif tf == "1h" and minute == 1:
        key = now_ist.strftime("%Y%m%d_%H")
    elif tf in ("1d", "1w", "1m") and hour in (9, 15, 21) and minute == 40:
        key = f"{now_ist.strftime('%Y%m%d_%H')}_{tf}"

    if key is None:
        return False
    if last_runs.get(tf) == key:
        return False
    last_runs[tf] = key
    return True


# ---------------------------------------------------------------------------
# Main Scanner Execution
# ---------------------------------------------------------------------------

def scan_timeframe(
    cfg: Dict,
    tf: str,
    state: Dict,
    fund_cache: Dict,
    force_all_markets: bool = False,
) -> int:
    now_ist = datetime.now(IST)
    settings = cfg["settings"]
    watch = cfg["watchlists"]
    delay = float(settings.get("request_delay_seconds", 0.4))
    prefix = cfg["telegram"].get("alert_prefix", "[MULTI-SCANNER]")
    alerts_sent = 0

    is_intraday = tf in settings["timeframes"]["intraday"]
    is_swing = tf in settings["timeframes"]["swing"]
    is_long_term = tf in settings["timeframes"]["long_term"]

    jobs: List[Tuple[str, str, str]] = []

    if force_all_markets or not is_intraday or is_nse_open(cfg, now_ist):
        for s in watch.get("stocks_nse", []):
            jobs.append(("NSE", "yfinance", s))

    if force_all_markets or now_ist.weekday() < 5:
        for s in watch.get("commodities", []):
            jobs.append(("COMMODITY", "yfinance", s))

    for s in watch.get("crypto_binance", []):
        jobs.append(("CRYPTO", "binance", s))

    log.info("Scanning %d assets on timeframe [%s]...", len(jobs), tf)

    for market, source, symbol in jobs:
        df = fetch_binance_klines(symbol, tf) if source == "binance" else fetch_yfinance_ohlcv(symbol, tf)
        time.sleep(delay)
        if df is None or df.empty:
            continue

        active_map = state.setdefault("active_positions", {})
        pos_key = f"{symbol}|{tf}"
        if pos_key in active_map:
            rev_sig = check_trend_reversal(df, tf, active_map[pos_key])
            if rev_sig:
                msg = format_telegram_message(prefix, market, symbol, rev_sig)
                send_telegram(cfg, msg)
                del active_map[pos_key]
                alerts_sent += 1
                log.info("REVERSAL ALERT SENT: %s %s @ %s (%s)", symbol, tf, rev_sig["price"], rev_sig["reason"])

        sig = None
        if is_intraday:
            sig = evaluate_intraday(df, tf)
        elif is_swing:
            sig = evaluate_swing_daily(df)
        elif is_long_term:
            funds = None
            if market == "NSE" and settings.get("enable_fundamentals_on_longterm", True):
                funds = get_nse_fundamentals(symbol, fund_cache)
            sig = evaluate_long_term(df, tf, funds)

        if not sig:
            continue

        if sig["direction"] == "BUY" and not settings.get("enable_buy_alerts", True):
            continue
        if sig["direction"] == "SELL" and not settings.get("enable_sell_alerts", True):
            continue

        dedup_key = f"{symbol}|{tf}|{sig['direction']}"
        if state.get(dedup_key) == sig["candle_ts"]:
            continue

        msg = format_telegram_message(prefix, market, symbol, sig)
        send_telegram(cfg, msg)
        state[dedup_key] = sig["candle_ts"]
        active_map[pos_key] = {
            "mode": sig["mode"],
            "direction": sig["direction"],
            "entry_price": sig["price"],
            "sl": sig["sl"],
            "candle_ts": sig["candle_ts"],
        }
        alerts_sent += 1
        log.info("ALERT SENT: %s %s %s @ %s", symbol, tf, sig["direction"], sig["price"])

    save_json(STATE_FILE, state)
    save_json(FUNDAMENTALS_CACHE_FILE, fund_cache)
    return alerts_sent


def scan_early_boss(cfg: Dict, state: Dict) -> int:
    """Runs the Triple-Timeframe Early BOSS (D+W+M) scanner across all watchlists."""
    settings = cfg["settings"]
    watch = cfg["watchlists"]
    delay = float(settings.get("request_delay_seconds", 0.4))
    prefix = cfg["telegram"].get("alert_prefix", "[MULTI-SCANNER]")
    alerts_sent = 0

    jobs: List[Tuple[str, str, str]] = (
        [("NSE", "yfinance", s) for s in watch.get("stocks_nse", [])]
        + [("COMMODITY", "yfinance", s) for s in watch.get("commodities", [])]
        + [("CRYPTO", "binance", s) for s in watch.get("crypto_binance", [])]
    )
    log.info("Scanning %d assets for [EARLY-BOSS D+W+M]...", len(jobs))

    for market, source, symbol in jobs:
        fetcher = fetch_binance_klines if source == "binance" else fetch_yfinance_ohlcv
        df_d = fetcher(symbol, "1d")
        time.sleep(delay)
        if df_d is None or df_d.empty:
            continue
        df_w = fetcher(symbol, "1w")
        time.sleep(delay)
        df_m = fetcher(symbol, "1m")
        time.sleep(delay)

        active_map = state.setdefault("active_positions", {})
        pos_key = f"{symbol}|EARLY-BOSS"
        if pos_key in active_map:
            rev_sig = check_trend_reversal(df_d, "D+W+M", active_map[pos_key])
            if rev_sig:
                msg = format_telegram_message(prefix, market, symbol, rev_sig)
                send_telegram(cfg, msg)
                del active_map[pos_key]
                alerts_sent += 1
                log.info("EARLY-BOSS REVERSAL SENT: %s @ %s (%s)", symbol, rev_sig["price"], rev_sig["reason"])

        sig = evaluate_early_boss(df_d, df_w, df_m)
        if not sig:
            continue
        if sig["direction"] == "BUY" and not settings.get("enable_buy_alerts", True):
            continue
        if sig["direction"] == "SELL" and not settings.get("enable_sell_alerts", True):
            continue

        dedup_key = f"{symbol}|EARLY-BOSS|{sig['direction']}"
        if state.get(dedup_key) == sig["candle_ts"]:
            continue

        msg = format_telegram_message(prefix, market, symbol, sig)
        send_telegram(cfg, msg)
        state[dedup_key] = sig["candle_ts"]
        active_map[pos_key] = {
            "mode": "EARLY-BOSS",
            "direction": sig["direction"],
            "entry_price": sig["price"],
            "sl": sig["sl"],
            "candle_ts": sig["candle_ts"],
        }
        alerts_sent += 1
        log.info("EARLY-BOSS ALERT SENT: %s %s @ %s", symbol, sig["direction"], sig["price"])

    save_json(STATE_FILE, state)
    return alerts_sent


def run_self_test(cfg: Dict) -> None:
    """Verifies indicator math, 10m resampling, and Buy/Sell signal logic offline."""
    log.info("Running offline indicator & signal self-test...")
    idx_5m = pd.date_range("2026-12-09 09:15", periods=160, freq="5min", tz=IST)
    steps_up = np.where(np.arange(len(idx_5m)) % 3 == 0, -0.35, 0.40)
    base_up = 100.0 + np.cumsum(steps_up)
    base_up[-2] = base_up[-3] + 0.50
    df_up = pd.DataFrame(
        {
            "Open": base_up - 0.15,
            "High": base_up + 0.35,
            "Low": base_up - 0.25,
            "Close": base_up + 0.20,
            "Volume": np.full(len(idx_5m), 1000.0),
        },
        index=idx_5m,
    )
    df_up.iloc[-2, df_up.columns.get_loc("Volume")] = 3000.0
    df_10m = resample_5m_to_10m(df_up)
    assert len(df_10m) == len(df_up) // 2, f"10m resampling mismatch: {len(df_10m)}"

    sig_buy = evaluate_intraday(df_up, "5m")
    assert sig_buy is not None and sig_buy["direction"] == "BUY", f"Expected BUY, got {sig_buy}"

    steps_dn = np.where(np.arange(len(idx_5m)) % 3 == 0, 0.35, -0.40)
    base_dn = 150.0 + np.cumsum(steps_dn)
    base_dn[-2] = base_dn[-3] - 0.50
    df_dn = pd.DataFrame(
        {
            "Open": base_dn + 0.15,
            "High": base_dn + 0.25,
            "Low": base_dn - 0.35,
            "Close": base_dn - 0.20,
            "Volume": np.full(len(idx_5m), 1000.0),
        },
        index=idx_5m,
    )
    df_dn.iloc[-2, df_dn.columns.get_loc("Volume")] = 3000.0
    sig_sell = evaluate_intraday(df_dn, "5m")
    assert sig_sell is not None and sig_sell["direction"] == "SELL", f"Expected SELL, got {sig_sell}"

    # Swing Daily test (220 bars)
    idx_d = pd.date_range("2025-11-01", periods=220, freq="B", tz=IST)
    steps_d = np.where(np.arange(len(idx_d)) % 3 == 0, -0.60, 0.70)
    close_d = 100.0 + np.cumsum(steps_d)
    close_d[-6:-2] -= 1.5
    close_d[-2] = np.max(close_d[-22:-2]) + 1.2
    df_d = pd.DataFrame(
        {
            "Open": close_d - 0.5,
            "High": close_d + 1.0,
            "Low": close_d - 1.0,
            "Close": close_d,
            "Volume": np.full(len(idx_d), 50000.0),
        },
        index=idx_d,
    )
    df_d.iloc[-2, df_d.columns.get_loc("Volume")] = 120000.0
    sig_swing = evaluate_swing_daily(df_d)
    assert sig_swing is not None and sig_swing["direction"] == "BUY", f"Expected Swing BUY, got {sig_swing}"

    # Long-term Weekly test (70 bars)
    idx_w = pd.date_range("2024-01-05", periods=70, freq="W-FRI", tz=IST)
    close_w = np.linspace(100.0, 200.0, len(idx_w)) + np.sin(np.linspace(0, 10 * np.pi, len(idx_w))) * 2.0
    df_w = pd.DataFrame(
        {
            "Open": close_w - 1.0,
            "High": close_w + 2.0,
            "Low": close_w - 2.0,
            "Close": close_w,
            "Volume": np.full(len(idx_w), 200000.0),
        },
        index=idx_w,
    )
    sig_lt = evaluate_long_term(df_w, "1w", {"roe": 21.5, "debt_to_equity": 0.18, "revenue_growth": 18.2})
    assert sig_lt is not None and sig_lt["direction"] == "BUY", f"Expected LT BUY, got {sig_lt}"

    # Early BOSS (D+W+M) BUY test
    idx_eb_d = pd.date_range("2026-09-01", periods=50, freq="B", tz=IST)
    flat_d = np.full(len(idx_eb_d), 100.0) + np.sin(np.linspace(0, 12 * np.pi, len(idx_eb_d))) * 0.8
    flat_d[-3] = 100.2
    flat_d[-2] = 102.6  # Fresh Day-1 Upper BB breakout
    df_eb_d = pd.DataFrame(
        {
            "Open": flat_d - 0.3,
            "High": flat_d + 0.15,
            "Low": flat_d - 0.9,
            "Close": flat_d,
            "Volume": np.full(len(idx_eb_d), 10000.0),
        },
        index=idx_eb_d,
    )
    df_eb_d.iloc[-2, df_eb_d.columns.get_loc("Volume")] = 25000.0

    idx_eb_w = pd.date_range("2025-06-01", periods=35, freq="W-FRI", tz=IST)
    w_up = np.linspace(80.0, 102.0, len(idx_eb_w))
    df_eb_w = pd.DataFrame({"Open": w_up - 0.5, "High": w_up + 1.0, "Low": w_up - 1.0, "Close": w_up, "Volume": np.full(len(idx_eb_w), 50000.0)}, index=idx_eb_w)

    idx_eb_m = pd.date_range("2023-01-31", periods=35, freq="ME", tz=IST)
    m_up = np.linspace(60.0, 102.0, len(idx_eb_m))
    df_eb_m = pd.DataFrame({"Open": m_up - 0.5, "High": m_up + 1.0, "Low": m_up - 1.0, "Close": m_up, "Volume": np.full(len(idx_eb_m), 200000.0)}, index=idx_eb_m)

    sig_eb = evaluate_early_boss(df_eb_d, df_eb_w, df_eb_m)
    assert sig_eb is not None and sig_eb["direction"] == "BUY", f"Expected Early BOSS BUY, got {sig_eb}"

    # Trend Reversal / SL Hit test on Early BOSS active BUY
    df_rev = df_eb_d.copy()
    df_rev.iloc[-2, df_rev.columns.get_loc("Close")] = 98.0
    df_rev.iloc[-2, df_rev.columns.get_loc("Low")] = 97.5
    active_mock = {
        "mode": "EARLY-BOSS",
        "direction": "BUY",
        "entry_price": sig_eb["price"],
        "sl": sig_eb["sl"],
        "candle_ts": "2026-11-01 00:00:00+05:30",
    }
    sig_rev = check_trend_reversal(df_rev, "D+W+M", active_mock)
    assert sig_rev is not None and sig_rev["direction"] == "REVERSAL", f"Expected REVERSAL, got {sig_rev}"

    sample_msg = format_telegram_message(cfg["telegram"]["alert_prefix"], "NSE", "RELIANCE.NS", sig_eb)
    sample_rev = format_telegram_message(cfg["telegram"]["alert_prefix"], "NSE", "RELIANCE.NS", sig_rev)
    log.info("ALL SELF-TESTS PASSED!\nSample Early-BOSS Alert:\n%s\n\nSample Reversal Alert:\n%s", sample_msg, sample_rev)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Asset Multi-Timeframe Scanner")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to scanner_config.json")
    parser.add_argument("--test", action="store_true", help="Run offline indicator & signal self-test")
    parser.add_argument("--scan-now", action="store_true", help="Run one immediate scan across all timeframes + Early BOSS")
    parser.add_argument("--early-boss-only", action="store_true", help="Run only the Early BOSS (D+W+M) scanner")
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
    all_tfs = (
        cfg["settings"]["timeframes"]["intraday"]
        + cfg["settings"]["timeframes"]["swing"]
        + cfg["settings"]["timeframes"]["long_term"]
    )

    if args.early_boss_only:
        total = scan_early_boss(cfg, state)
        log.info("Early BOSS scan complete. Total new alerts: %d", total)
        return

    if args.scan_now:
        total = 0
        for tf in all_tfs:
            total += scan_timeframe(cfg, tf, state, fund_cache, force_all_markets=True)
        total += scan_early_boss(cfg, state)
        log.info("One-shot scan complete. Total new alerts: %d", total)
        return

    log.info("Multi-Asset Scanner started (Isolated Termux Mode). Timeframes: %s", ", ".join(all_tfs))
    send_telegram(
        cfg,
        f"{cfg['telegram'].get('alert_prefix', '[MULTI-SCANNER]')} Scanner Started!\n"
        f"Markets: NSE Stocks + Commodities + Crypto\n"
        f"Timeframes: {', '.join(all_tfs)} (BUY + SELL)",
    )

    last_runs: Dict[str, str] = {}
    poll_sec = int(cfg["settings"].get("poll_interval_seconds", 20))

    while True:
        try:
            now_ist = datetime.now(IST)
            if now_ist.second >= 12:
                for tf in all_tfs:
                    if is_timeframe_due(tf, now_ist, last_runs):
                        scan_timeframe(cfg, tf, state, fund_cache, force_all_markets=False)
                        if tf == "1d":
                            scan_early_boss(cfg, state)
            time.sleep(poll_sec)
        except KeyboardInterrupt:
            log.info("Scanner stopped by user.")
            break
        except Exception as exc:
            log.exception("Unexpected loop error: %s", exc)
            time.sleep(15)


if __name__ == "__main__":
    main()
