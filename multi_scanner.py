#!/usr/bin/env python3
"""
Focused 2-Engine Multi-Asset Scanner + Telegram Alerts
Engines:
  1. 🔥 EARLY-BOSS (D+W+M): High-conviction Day-1 multi-timeframe momentum breakouts/breakdowns
     across ~500 Liquid NSE Stocks (Nifty 500), 8 Commodities, and 20 Crypto pairs.
  2. 🛡️ RS-OUTPERFORMER (1D vs Nifty 50): Bear-Proof & Market-Leader Relative Strength stocks
     across ~500 Liquid NSE Stocks in EVERY market condition (Nifty red or green).
  3. 🔄 TREND REVERSAL / SL HIT: Automatic exit & stop-loss tracking for active signals.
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
# Nifty 50 Benchmark & Signal Evaluation Engines
# ---------------------------------------------------------------------------

def get_nifty_benchmark_stats(df_nifty: Optional[pd.DataFrame], eval_idx: int = -1) -> Optional[Dict]:
    """Computes Nifty 50 1D return, 20D return, 20 EMA, and Market Regime (BEAR/WEAK vs BULL/STRONG)."""
    if df_nifty is None or len(df_nifty) < 25:
        return None

    close_s = df_nifty["Close"]
    ema20_s = calc_ema(close_s, 20)
    pos = len(df_nifty) + eval_idx if eval_idx < 0 else eval_idx
    if pos < 20 or pos >= len(df_nifty):
        return None

    c_now = float(close_s.iloc[pos])
    c_prev = float(close_s.iloc[pos - 1])
    c_20d = float(close_s.iloc[pos - 20])
    ema20 = float(ema20_s.iloc[pos])

    if c_prev <= 0 or c_20d <= 0 or pd.isna(ema20):
        return None

    ret_1d = round(((c_now / c_prev) - 1.0) * 100.0, 2)
    ret_20d = round(((c_now / c_20d) - 1.0) * 100.0, 2)
    is_weak = (ret_1d < 0.0) or (c_now < ema20)
    regime = "BEAR/WEAK" if is_weak else "BULL/STRONG"

    return {
        "close": round(c_now, 2),
        "ema20": round(ema20, 2),
        "ret_1d": ret_1d,
        "ret_20d": ret_20d,
        "regime": regime,
        "candle_ts": str(df_nifty.index[pos])[:10],
    }


def evaluate_rs_outperformer(
    df_daily: Optional[pd.DataFrame],
    nifty_stats: Optional[Dict],
    eval_idx: int = -1,
) -> Optional[Dict]:
    """
    🛡️ RS-OUTPERFORMER (Bear-Proof & Market-Leader Swing):
    Finds liquid NSE stocks outperforming Nifty 50 with intact EMA uptrend,
    strong green candle close, healthy RSI, and institutional volume surge.
    Runs in EVERY market condition (Nifty red or green).
    """
    if df_daily is None or nifty_stats is None or len(df_daily) < 60:
        return None

    pos = len(df_daily) + eval_idx if eval_idx < 0 else eval_idx
    if pos < 25 or pos >= len(df_daily):
        return None

    d = df_daily.copy()
    d["ema20"] = calc_ema(d["Close"], 20)
    d["ema50"] = calc_ema(d["Close"], 50)
    d["rsi"] = calc_rsi(d["Close"], 14)
    d["atr"] = calc_atr(d, 14)
    d["vol_avg20"] = d["Volume"].rolling(20).mean()

    row = d.iloc[pos]
    prev = d.iloc[pos - 1]
    c_20d = float(d["Close"].iloc[pos - 20])
    ema20_3d_ago = float(d["ema20"].iloc[pos - 3])
    ts = str(d.index[pos])[:10]

    if pd.isna(row["vol_avg20"]) or row["vol_avg20"] <= 0 or c_20d <= 0 or float(prev["Close"]) <= 0:
        return None

    close = float(row["Close"])
    open_p = float(row["Open"])
    high = float(row["High"])
    low = float(row["Low"])
    rng = max(high - low, 1e-9)
    ema20 = float(row["ema20"])
    ema50 = float(row["ema50"])
    rsi = float(row["rsi"])
    atr = float(row["atr"])
    vol_ratio = float(row["Volume"] / row["vol_avg20"])

    stock_1d_pct = ((close / float(prev["Close"])) - 1.0) * 100.0
    stock_20d_pct = ((close / c_20d) - 1.0) * 100.0
    rs_20d_spread = stock_20d_pct - float(nifty_stats["ret_20d"])
    rs_1d_spread = stock_1d_pct - float(nifty_stats["ret_1d"])

    strong_green_close = close > open_p and ((close - low) / rng >= 0.65)

    cond = (
        rs_20d_spread >= 5.0
        and stock_1d_pct >= 1.5
        and stock_1d_pct > float(nifty_stats["ret_1d"])
        and close > ema20 > ema50
        and ema20 >= ema20_3d_ago
        and strong_green_close
        and 55.0 <= rsi <= 78.0
        and vol_ratio >= 1.5
    )
    if not cond:
        return None

    # Tight SL: min(20 EMA, Close - 1.5*ATR), bounded between 1.5% and 7.0% risk
    raw_sl = min(ema20, close - 1.5 * atr)
    sl = max(raw_sl, close * 0.93)
    sl = min(sl, close * 0.985)
    sl = round(sl, 4)
    risk = max(close - sl, close * 0.015)
    target = round(close + 2.5 * risk, 4)

    regime = nifty_stats["regime"]
    pos_hint = "⚠️ 50% Position Size (Weak Market)" if regime == "BEAR/WEAK" else "Normal Size (Bull Market)"

    return {
        "mode": "RS-OUTPERFORMER",
        "timeframe": "1d",
        "direction": "BUY",
        "candle_ts": ts,
        "price": round(close, 4),
        "sl": sl,
        "target": target,
        "rsi": round(rsi, 1),
        "vol_ratio": round(vol_ratio, 2),
        "rs_20d_spread": round(rs_20d_spread, 2),
        "rs_1d_spread": round(rs_1d_spread, 2),
        "market_regime": regime,
        "pos_hint": pos_hint,
        "reason": (
            f"RS 20D +{rs_20d_spread:.1f}% vs Nifty (Stock {stock_20d_pct:+.1f}% vs Nifty {nifty_stats['ret_20d']:+.1f}%) | "
            f"1D {stock_1d_pct:+.1f}% (Nifty {nifty_stats['ret_1d']:+.1f}%) | "
            f"EMA 20/50 Up + RSI {rsi:.1f} + Vol {vol_ratio:.1f}x"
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
    if mode == "EARLY-BOSS":
        return "🔥 EARLY-BOSS"
    if mode == "RS-OUTPERFORMER":
        return "🛡️ RS-OUTPERFORMER"
    return mode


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
    extra_lines = ""
    if sig["mode"] == "RS-OUTPERFORMER":
        extra_lines = (
            f"Market Regime: {sig.get('market_regime', 'N/A')} | {sig.get('pos_hint', '')}\n"
        )

    return (
        f"{prefix} {arrow} | {mode_tag} ({sig['timeframe'].upper()})\n"
        f"Asset: {display_sym} [{market}]\n"
        f"Entry Price: {sig['price']}\n"
        f"Stop Loss (SL): {sig['sl']}\n"
        f"Target: {sig['target']}\n"
        f"{extra_lines}"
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
# Full Batch Scan Runner (2 Clean Engines: Early BOSS + RS Outperformer)
# ---------------------------------------------------------------------------

def run_full_scan(cfg: Dict, state: Dict) -> int:
    settings = cfg["settings"]
    watch = cfg["watchlists"]
    batch_size = int(settings.get("batch_size", 50))
    delay = float(settings.get("request_delay_seconds", 0.25))
    min_price = float(settings.get("min_nse_price", 50.0))
    min_turnover = float(settings.get("min_nse_avg_turnover_inr", 50000000))
    nifty_sym = settings.get("nifty_benchmark_symbol", "^NSEI")
    enable_eb = settings.get("enable_early_boss", True)
    enable_rs = settings.get("enable_rs_outperformer", True)
    prefix = cfg["telegram"].get("alert_prefix", "[MULTI-SCANNER]")
    active_map = state.setdefault("active_positions", {})
    alerts_sent = 0

    nse_syms = watch.get("stocks_nse", [])
    comm_syms = watch.get("commodities", [])
    crypto_syms = watch.get("crypto_binance", [])

    yf_daily_list = ([nifty_sym] if enable_rs else []) + nse_syms + comm_syms
    yf_wm_list = nse_syms + comm_syms

    log.info(
        "Batch downloading D/W/M for %d NSE + %d Commodities (+ Nifty 50 benchmark)...",
        len(nse_syms),
        len(comm_syms),
    )
    yf_data = {
        "1d": fetch_yfinance_batch(yf_daily_list, "1d", batch_size=batch_size, delay=delay),
        "1w": fetch_yfinance_batch(yf_wm_list, "1w", batch_size=batch_size, delay=delay) if enable_eb else {},
        "1m": fetch_yfinance_batch(yf_wm_list, "1m", batch_size=batch_size, delay=delay) if enable_eb else {},
    }

    df_nifty = yf_data["1d"].get(nifty_sym)
    nifty_idx = get_daily_eval_offset(df_nifty, "NSE", include_live=False)
    nifty_stats = get_nifty_benchmark_stats(df_nifty, eval_idx=nifty_idx) if enable_rs else None
    if nifty_stats:
        log.info(
            "Nifty 50 Benchmark (%s): Close %.2f | 1D %+.2f%% | 20D %+.2f%% | Regime: %s",
            nifty_stats["candle_ts"],
            nifty_stats["close"],
            nifty_stats["ret_1d"],
            nifty_stats["ret_20d"],
            nifty_stats["regime"],
        )
    elif enable_rs:
        log.warning("Could not load Nifty 50 (%s) benchmark; RS Outperformer skipped this run.", nifty_sym)

    crypto_data: Dict[str, Dict[str, Optional[pd.DataFrame]]] = {"1d": {}, "1w": {}, "1m": {}}
    if enable_eb and crypto_syms:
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

        # 1. Check Trend Reversal / SL Hit on active signals (EARLY-BOSS & RS-OUTPERFORMER)
        for mode_key, label_tf in [("EARLY-BOSS", "D+W+M"), ("RS-OUTPERFORMER", "1d")]:
            pos_key = f"{symbol}|{mode_key}"
            if pos_key in active_map and df_d is not None:
                rev_sig = check_trend_reversal(df_d, label_tf, active_map[pos_key], eval_idx=d_idx)
                if rev_sig:
                    send_telegram(cfg, format_telegram_message(prefix, market, symbol, rev_sig))
                    del active_map[pos_key]
                    alerts_sent += 1
                    log.info("REVERSAL SENT: %s %s (%s)", symbol, mode_key, rev_sig["reason"])

        # Liquidity filter for NSE stocks
        if market == "NSE" and not passes_nse_liquidity(df_d, min_price, min_turnover, eval_idx=d_idx):
            continue

        # 2. Evaluate ONLY our 2 High-Conviction Engines
        candidates: List[Tuple[str, Optional[Dict]]] = []
        if enable_eb:
            candidates.append(("EARLY-BOSS", evaluate_early_boss(df_d, df_w, df_m, daily_idx=d_idx)))
        if enable_rs and market == "NSE" and nifty_stats is not None:
            candidates.append(("RS-OUTPERFORMER", evaluate_rs_outperformer(df_d, nifty_stats, eval_idx=d_idx)))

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
    out = pd.DataFrame(
        {"bull": bull.fillna(False), "bear": bear.fillna(False), "rsi": rsi.fillna(50.0)},
        index=df_tf.index,
    )
    return out


def _lookup_closed_tf_bias(bias_df: Optional[pd.DataFrame], signal_ts: pd.Timestamp) -> Tuple[bool, bool, float]:
    """Finds the latest completed W/M candle strictly before or at signal_ts (excluding current forming bar)."""
    if bias_df is None or bias_df.empty:
        return False, False, 50.0
    sig_naive = signal_ts.tz_localize(None) if signal_ts.tzinfo is not None else signal_ts
    idx = bias_df.index.tz_localize(None) if bias_df.index.tzinfo is not None else bias_df.index
    # Use the bar strictly prior to the current forming period (pos - 1 if exact match, else latest <= sig)
    pos = int(idx.searchsorted(sig_naive, side="right")) - 1
    if pos < 1:
        return False, False, 50.0
    # Step back 1 bar if the matched bar's period is still forming on signal_ts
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
    nifty_df: Optional[pd.DataFrame],
    lookback_days: int = 60,
    run_eb: bool = True,
    run_rs: bool = True,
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
    d["bb_mid"], d["bb_up"], d["bb_dn"] = calc_bollinger_bands(d["Close"], 20, 2.0)
    d["rsi"] = calc_rsi(d["Close"], 14)
    d["atr"] = calc_atr(d, 14)
    d["vol_avg20"] = d["Volume"].rolling(20).mean()
    d["turnover20"] = (d["Close"] * d["Volume"]).rolling(20).mean()

    w_bias = _precompute_tf_bias_series(df_w) if run_eb else None
    m_bias = _precompute_tf_bias_series(df_m) if run_eb else None

    nifty_lookup: Dict[str, Tuple[float, float]] = {}
    if run_rs and market == "NSE" and nifty_df is not None and len(nifty_df) >= 25:
        n_c = nifty_df["Close"]
        n_1d = ((n_c / n_c.shift(1)) - 1.0) * 100.0
        n_20d = ((n_c / n_c.shift(20)) - 1.0) * 100.0
        for dt_idx, r1, r20 in zip(nifty_df.index, n_1d, n_20d):
            if not pd.isna(r1) and not pd.isna(r20):
                nifty_lookup[str(dt_idx)[:10]] = (float(r1), float(r20))

    n = len(d)
    start_pos = max(25, n - lookback_days)
    next_allowed_eb = -1
    next_allowed_rs = -1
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
        ts_str = str(d.index[pos])[:10]

        # 1. Early BOSS check
        if run_eb and pos > next_allowed_eb and w_bias is not None and m_bias is not None:
            bb_up = d["bb_up"].iloc[pos]
            bb_dn = d["bb_dn"].iloc[pos]
            prev_up = d["bb_up"].iloc[pos - 1]
            prev_dn = d["bb_dn"].iloc[pos - 1]
            if not (pd.isna(bb_up) or pd.isna(prev_up)):
                w_bull, w_bear, w_rsi = _lookup_closed_tf_bias(w_bias, d.index[pos])
                m_bull, m_bear, m_rsi = _lookup_closed_tf_bias(m_bias, d.index[pos])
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
                    next_allowed_eb = out["exit_idx"]
                    trades.append({
                        "Signal Date": ts_str,
                        "Market": market,
                        "Symbol": display_sym,
                        "Mode": "🔥 EARLY-BOSS",
                        "Direction": "🟢 BUY" if direction == "BUY" else "🔴 SELL",
                        "Entry Price": round(close, 4),
                        "SL": sl,
                        "Target": target,
                        "Exit Price": out["exit_price"],
                        "Exit Date": out["exit_date"],
                        "Hold Days": out["hold_days"],
                        "Return %": out["return_pct"],
                        "Status": out["status"],
                        "Setup": f"BB {'Breakout' if direction == 'BUY' else 'Breakdown'} + W/M Aligned + RSI {rsi:.1f} + Vol {vol_ratio:.1f}x",
                    })

        # 2. RS Outperformer check
        if run_rs and market == "NSE" and pos > next_allowed_rs and ts_str in nifty_lookup and pos >= 50:
            n_1d, n_20d = nifty_lookup[ts_str]
            prev_c = float(d["Close"].iloc[pos - 1])
            c_20d = float(d["Close"].iloc[pos - 20])
            ema20 = float(d["ema20"].iloc[pos])
            ema50 = float(d["ema50"].iloc[pos])
            ema20_3d = float(d["ema20"].iloc[pos - 3])
            if prev_c > 0 and c_20d > 0:
                s_1d = ((close / prev_c) - 1.0) * 100.0
                s_20d = ((close / c_20d) - 1.0) * 100.0
                rs_20d = s_20d - n_20d
                strong_green = close > open_p and ((close - low) / rng >= 0.65)
                if rs_20d >= 5.0 and s_1d >= 1.5 and s_1d > n_1d and close > ema20 > ema50 and ema20 >= ema20_3d and strong_green and 55.0 <= rsi <= 78.0 and vol_ratio >= 1.5:
                    raw_sl = min(ema20, close - 1.5 * atr)
                    sl = round(min(max(raw_sl, close * 0.93), close * 0.985), 4)
                    risk = max(close - sl, close * 0.015)
                    target = round(close + 2.5 * risk, 4)
                    out = _simulate_trade_outcome(d, d["ema20"], pos, "BUY", close, sl, target)
                    next_allowed_rs = out["exit_idx"]
                    trades.append({
                        "Signal Date": ts_str,
                        "Market": market,
                        "Symbol": display_sym,
                        "Mode": "🛡️ RS-OUTPERFORMER",
                        "Direction": "🟢 BUY",
                        "Entry Price": round(close, 4),
                        "SL": sl,
                        "Target": target,
                        "Exit Price": out["exit_price"],
                        "Exit Date": out["exit_date"],
                        "Hold Days": out["hold_days"],
                        "Return %": out["return_pct"],
                        "Status": out["status"],
                        "Setup": f"RS 20D +{rs_20d:.1f}% vs Nifty | 1D {s_1d:+.1f}% | RSI {rsi:.1f} + Vol {vol_ratio:.1f}x",
                    })

    return trades


# ---------------------------------------------------------------------------
# Offline Self-Test
# ---------------------------------------------------------------------------

def run_self_test(cfg: Dict) -> None:
    log.info("Running offline indicator & 2-engine signal self-test...")

    # 1. Nifty 50 BEAR/WEAK benchmark test
    idx_n = pd.date_range("2026-08-01", periods=70, freq="B", tz=IST)
    nifty_close = np.linspace(25000.0, 24000.0, len(idx_n))
    nifty_close[-1] = nifty_close[-2] * 0.99  # -1% red day
    df_nifty = pd.DataFrame(
        {
            "Open": nifty_close + 50,
            "High": nifty_close + 100,
            "Low": nifty_close - 100,
            "Close": nifty_close,
            "Volume": np.full(len(idx_n), 1000000.0),
        },
        index=idx_n,
    )
    nifty_stats = get_nifty_benchmark_stats(df_nifty, eval_idx=-1)
    assert nifty_stats is not None and nifty_stats["regime"] == "BEAR/WEAK", f"Unexpected nifty stats: {nifty_stats}"

    # 2. RS Outperformer BUY test (stock rising strongly with natural pullbacks in weak market)
    steps_rs = np.where(np.arange(len(idx_n)) % 3 == 0, -2.5, 3.2)
    stock_close = 400.0 + np.cumsum(steps_rs)
    stock_close[-3] = stock_close[-4] - 3.0
    stock_close[-2] = stock_close[-3] - 2.0
    stock_close[-1] = stock_close[-2] * 1.032  # +3.2% strong green day
    df_rs = pd.DataFrame(
        {
            "Open": stock_close - 4.0,
            "High": stock_close + 2.0,
            "Low": stock_close - 6.0,
            "Close": stock_close,
            "Volume": np.full(len(idx_n), 500000.0),
        },
        index=idx_n,
    )
    df_rs.iloc[-1, df_rs.columns.get_loc("Volume")] = 1100000.0  # 2.2x volume
    assert passes_nse_liquidity(df_rs, 50.0, 50000000.0, eval_idx=-1)
    sig_rs = evaluate_rs_outperformer(df_rs, nifty_stats, eval_idx=-1)
    assert sig_rs is not None and sig_rs["mode"] == "RS-OUTPERFORMER", f"Expected RS-OUTPERFORMER, got {sig_rs}"
    assert sig_rs["market_regime"] == "BEAR/WEAK"

    # 3. Early BOSS BUY test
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

    # 4. Trend Reversal / SL Hit test
    df_rev = df_rs.copy()
    df_rev.iloc[-1, df_rev.columns.get_loc("Close")] = 440.0
    df_rev.iloc[-1, df_rev.columns.get_loc("Low")] = 435.0
    sig_rev = check_trend_reversal(
        df_rev,
        "1d",
        {"mode": "RS-OUTPERFORMER", "direction": "BUY", "entry_price": sig_rs["price"], "sl": sig_rs["sl"], "candle_ts": "2026-10-01"},
        eval_idx=-1,
    )
    assert sig_rev is not None and sig_rev["direction"] == "REVERSAL", f"Expected REVERSAL, got {sig_rev}"

    # 5. Historical Backtest check (both Early BOSS & RS Outperformer on 70-day series)
    idx_bt_d = pd.date_range("2026-08-01", periods=70, freq="B", tz=IST)
    bt_flat = np.full(len(idx_bt_d), 100.0) + np.sin(np.linspace(0, 16 * np.pi, len(idx_bt_d))) * 0.8
    bt_flat[-4] = 100.2
    bt_flat[-3] = 102.6
    bt_flat[-2] = 105.0
    bt_flat[-1] = 107.0
    df_bt_d = pd.DataFrame(
        {"Open": bt_flat - 0.3, "High": bt_flat + 0.2, "Low": bt_flat - 0.9, "Close": bt_flat, "Volume": np.full(len(idx_bt_d), 10000.0)},
        index=idx_bt_d,
    )
    df_bt_d.iloc[-3, df_bt_d.columns.get_loc("Volume")] = 25000.0
    idx_bt_w = pd.date_range("2025-12-01", periods=52, freq="W-FRI", tz=IST)
    bt_w_up = np.linspace(80.0, 108.0, len(idx_bt_w))
    df_bt_w = pd.DataFrame({"Open": bt_w_up - 0.5, "High": bt_w_up + 1.0, "Low": bt_w_up - 1.0, "Close": bt_w_up, "Volume": np.full(len(idx_bt_w), 50000.0)}, index=idx_bt_w)
    idx_bt_m = pd.date_range("2024-01-31", periods=36, freq="ME", tz=IST)
    bt_m_up = np.linspace(60.0, 108.0, len(idx_bt_m))
    df_bt_m = pd.DataFrame({"Open": bt_m_up - 0.5, "High": bt_m_up + 1.0, "Low": bt_m_up - 1.0, "Close": bt_m_up, "Volume": np.full(len(idx_bt_m), 200000.0)}, index=idx_bt_m)

    bt_trades = backtest_asset_history(
        "NSE", "CDSL.NS", df_bt_d, df_bt_w, df_bt_m, df_nifty,
        lookback_days=30, run_eb=True, run_rs=False, apply_liq=False,
    )
    assert len(bt_trades) >= 1 and "Return %" in bt_trades[0], f"Expected Early BOSS backtest trade, got {bt_trades}"
    bt_rs_trades = backtest_asset_history(
        "NSE", "SUNPHARMA.NS", df_rs, df_bt_w, df_bt_m, df_nifty,
        lookback_days=30, run_eb=False, run_rs=True, apply_liq=True,
    )
    assert len(bt_rs_trades) >= 1 and "Return %" in bt_rs_trades[0], f"Expected RS backtest trade, got {bt_rs_trades}"

    prefix = cfg["telegram"]["alert_prefix"]
    log.info(
        "ALL SELF-TESTS PASSED!\n\nSample RS-OUTPERFORMER Alert:\n%s\n\nSample EARLY-BOSS Alert:\n%s\n\nSample REVERSAL Alert:\n%s",
        format_telegram_message(prefix, "NSE", "SUNPHARMA.NS", sig_rs),
        format_telegram_message(prefix, "NSE", "CDSL.NS", sig_eb),
        format_telegram_message(prefix, "NSE", "SUNPHARMA.NS", sig_rev),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Early BOSS + RS Outperformer Multi-Asset Scanner")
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
