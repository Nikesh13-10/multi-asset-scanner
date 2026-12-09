#!/usr/bin/env python3
"""
Streamlit Dashboard: Early BOSS + Multi-Timeframe Scanner
Supports Indian Stocks (NSE), Commodities, and Crypto (Binance).
Imports core indicator & scanner logic directly from multi_scanner.py.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

import multi_scanner as ms

st.set_page_config(
    page_title="BOSS & Multi-Asset Screener",
    page_icon="📈",
    layout="wide",
)

CONFIG_PATH = Path(__file__).resolve().parent / "scanner_config.json"


@st.cache_data(ttl=600)
def load_config() -> Dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        "telegram": {"bot_token": "", "chat_id": "", "alert_prefix": "[MULTI-SCANNER]", "enabled": True},
        "settings": {
            "timeframes": {
                "intraday": ["5m", "10m", "15m", "30m", "1h"],
                "swing": ["1d"],
                "long_term": ["1w", "1m"],
            }
        },
        "watchlists": {
            "stocks_nse": ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "INFY.NS", "TRENT.NS", "BEL.NS", "HAL.NS"],
            "commodities": ["GC=F", "SI=F", "CL=F", "NG=F"],
            "crypto_binance": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"],
        },
    }


def evaluate_classic_boss(df_d: pd.DataFrame, df_w: pd.DataFrame, df_m: pd.DataFrame) -> Dict | None:
    """Classic Chartink BOSS Screener: Daily/Weekly/Monthly Close > Upper BB & RSI > 60 & Vol > 20D Avg."""
    if df_d is None or df_w is None or df_m is None:
        return None
    if len(df_d) < 30 or len(df_w) < 25 or len(df_m) < 25:
        return None

    def _upper_check(df_tf: pd.DataFrame):
        _, up, dn = ms.calc_bollinger_bands(df_tf["Close"], 20, 2.0)
        rsi = ms.calc_rsi(df_tf["Close"], 14)
        c = float(df_tf["Close"].iloc[-2])
        u = float(up.iloc[-2])
        l = float(dn.iloc[-2])
        r = float(rsi.iloc[-2])
        if pd.isna(u) or pd.isna(l):
            return False, False, 50.0
        return (c > u and r > 60.0), (c < l and r < 40.0), r

    d_bull, d_bear, d_rsi = _upper_check(df_d)
    w_bull, w_bear, w_rsi = _upper_check(df_w)
    m_bull, m_bear, m_rsi = _upper_check(df_m)

    vol_avg = float(df_d["Volume"].rolling(20).mean().iloc[-2])
    vol_now = float(df_d["Volume"].iloc[-2])
    if pd.isna(vol_avg) or vol_avg <= 0 or vol_now <= vol_avg:
        return None

    vol_ratio = round(vol_now / vol_avg, 2)
    close = float(df_d["Close"].iloc[-2])
    atr = float(ms.calc_atr(df_d, 14).iloc[-2])

    if d_bull and w_bull and m_bull:
        sl = round(close - 1.5 * atr, 4)
        return {
            "mode": "CLASSIC-BOSS",
            "timeframe": "D+W+M",
            "direction": "BUY",
            "candle_ts": str(df_d.index[-2]),
            "price": round(close, 4),
            "sl": sl,
            "target": round(close + 2.5 * (close - sl), 4),
            "rsi": round(d_rsi, 1),
            "vol_ratio": vol_ratio,
            "reason": f"Triple Upper BB + RSI D:{d_rsi:.0f}/W:{w_rsi:.0f}/M:{m_rsi:.0f} + Vol {vol_ratio}x",
        }
    if d_bear and w_bear and m_bear:
        sl = round(close + 1.5 * atr, 4)
        return {
            "mode": "CLASSIC-BOSS",
            "timeframe": "D+W+M",
            "direction": "SELL",
            "candle_ts": str(df_d.index[-2]),
            "price": round(close, 4),
            "sl": sl,
            "target": round(close - 2.5 * (sl - close), 4),
            "rsi": round(d_rsi, 1),
            "vol_ratio": vol_ratio,
            "reason": f"Triple Lower BB + RSI D:{d_rsi:.0f}/W:{w_rsi:.0f}/M:{m_rsi:.0f} + Vol {vol_ratio}x",
        }
    return None


def send_telegram_from_ui(cfg: Dict, msg: str) -> bool:
    token = ""
    chat_id = ""
    try:
        token = st.secrets.get("TELEGRAM_BOT_TOKEN", "")
        chat_id = st.secrets.get("TELEGRAM_CHAT_ID", "")
    except Exception:
        pass
    token = token or os.getenv("TELEGRAM_BOT_TOKEN") or cfg.get("telegram", {}).get("bot_token", "")
    chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID") or cfg.get("telegram", {}).get("chat_id", "")
    if not token or "YOUR_TELEGRAM" in token or not chat_id or "YOUR_TELEGRAM" in chat_id:
        return False
    test_cfg = {"telegram": {"bot_token": token, "chat_id": chat_id, "enabled": True}}
    return ms.send_telegram(test_cfg, msg)


def main() -> None:
    cfg = load_config()
    st.title("🔥 Early BOSS & Multi-Timeframe Screener")
    st.caption(f"Markets: NSE Stocks • Commodities • Crypto (Binance) | Updated: {datetime.now(ms.IST).strftime('%d-%b-%Y %H:%M IST')}")

    with st.sidebar:
        st.header("Scanner Controls")
        scanner_mode = st.radio(
            "Screener Mode",
            ["🔥 Early BOSS (Day-1 D+W+M)", "👑 Classic BOSS (Triple BB)", "📊 Multi-Timeframe (Intraday/Swing/LT)"],
        )
        markets_selected = st.multiselect(
            "Markets",
            ["NSE Stocks", "Commodities", "Crypto"],
            default=["NSE Stocks", "Commodities", "Crypto"],
        )
        direction_filter = st.multiselect("Direction", ["BUY", "SELL"], default=["BUY", "SELL"])

        tf_selected = "D+W+M"
        if scanner_mode.startswith("📊"):
            tf_selected = st.selectbox("Timeframe", ["5m", "10m", "15m", "30m", "1h", "1d", "1w", "1m"], index=5)

        extra_symbols = st.text_input("Extra Symbols (comma-separated, e.g. ZOMATO.NS, DOGEUSDT)", "")
        send_tg = st.checkbox("Send matches to Telegram", value=False)
        run_btn = st.button("🚀 Run Scan Now", type="primary", use_container_width=True)

    if not run_btn:
        st.info("Select your mode and markets in the left sidebar, then click **🚀 Run Scan Now**.")
        return

    watch = cfg["watchlists"]
    jobs: List[tuple] = []
    if "NSE Stocks" in markets_selected:
        jobs += [("NSE", "yfinance", s) for s in watch.get("stocks_nse", [])]
    if "Commodities" in markets_selected:
        jobs += [("COMMODITY", "yfinance", s) for s in watch.get("commodities", [])]
    if "Crypto" in markets_selected:
        jobs += [("CRYPTO", "binance", s) for s in watch.get("crypto_binance", [])]

    if extra_symbols.strip():
        for raw in extra_symbols.split(","):
            sym = raw.strip().upper()
            if not sym:
                continue
            if sym.endswith("USDT"):
                jobs.append(("CRYPTO", "binance", sym))
            elif "=F" in sym:
                jobs.append(("COMMODITY", "yfinance", sym))
            else:
                if not sym.endswith(".NS") and not sym.endswith(".BO"):
                    sym = f"{sym}.NS"
                jobs.append(("NSE", "yfinance", sym))

    results: List[Dict] = []
    progress = st.progress(0, text="Scanning markets...")

    for idx, (market, source, symbol) in enumerate(jobs):
        fetcher = ms.fetch_binance_klines if source == "binance" else ms.fetch_yfinance_ohlcv
        sig = None

        if scanner_mode.startswith("🔥") or scanner_mode.startswith("👑"):
            df_d = fetcher(symbol, "1d")
            if df_d is not None and not df_d.empty:
                df_w = fetcher(symbol, "1w")
                df_m = fetcher(symbol, "1m")
                if scanner_mode.startswith("🔥"):
                    sig = ms.evaluate_early_boss(df_d, df_w, df_m)
                else:
                    sig = evaluate_classic_boss(df_d, df_w, df_m)
        else:
            df = fetcher(symbol, tf_selected)
            if df is not None and not df.empty:
                if tf_selected in ["5m", "10m", "15m", "30m", "1h"]:
                    sig = ms.evaluate_intraday(df, tf_selected)
                elif tf_selected == "1d":
                    sig = ms.evaluate_swing_daily(df)
                else:
                    sig = ms.evaluate_long_term(df, tf_selected, None)

        if sig and sig["direction"] in direction_filter:
            display_sym = ms.COMMODITY_LABELS.get(symbol, symbol.replace(".NS", ""))
            results.append(
                {
                    "Market": market,
                    "Symbol": display_sym,
                    "Direction": "🟢 BUY" if sig["direction"] == "BUY" else "🔴 SELL",
                    "Mode": sig["mode"],
                    "TF": sig["timeframe"].upper(),
                    "Entry Price": sig["price"],
                    "Stop Loss (SL)": sig["sl"],
                    "Target": sig["target"],
                    "RSI": sig["rsi"],
                    "Vol Ratio": sig.get("vol_ratio"),
                    "Setup": sig["reason"],
                    "Candle": sig["candle_ts"],
                }
            )
            if send_tg:
                msg = ms.format_telegram_message("[STREAMLIT-SCAN]", market, symbol, sig)
                send_telegram_from_ui(cfg, msg)

        progress.progress((idx + 1) / max(len(jobs), 1), text=f"Scanned {idx + 1}/{len(jobs)}: {symbol}")

    progress.empty()

    if not results:
        st.warning("No stocks/assets matched the selected criteria on the latest closed candle.")
        return

    df_res = pd.DataFrame(results)
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Matches", len(df_res))
    col2.metric("🟢 BUY Signals", int((df_res["Direction"] == "🟢 BUY").sum()))
    col3.metric("🔴 SELL Signals", int((df_res["Direction"] == "🔴 SELL").sum()))

    st.dataframe(df_res, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Results (CSV)",
        data=df_res.to_csv(index=False).encode("utf-8"),
        file_name=f"boss_scan_{datetime.now(ms.IST).strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
