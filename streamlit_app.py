#!/usr/bin/env python3
"""
Streamlit Dashboard: Early BOSS, Classic BOSS, Swing (1D) & Long-Term (1W/1M) Screener
Covers ~194 NSE Stocks (Large, Mid, Liquid Small Cap), 8 Commodities, and 20 Crypto pairs.
Supports Auto Today's Closed Candle after 15:35 IST + Optional Live Candle toggle for 3:15 PM BTST.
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
    page_title="BOSS & Multi-Asset Screener (200+ Assets)",
    page_icon="🔥",
    layout="wide",
)

CONFIG_PATH = Path(__file__).resolve().parent / "scanner_config.json"


@st.cache_data(ttl=600)
def load_config() -> Dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        "telegram": {"bot_token": "", "chat_id": "", "alert_prefix": "[MULTI-SCANNER]", "enabled": True},
        "settings": {"batch_size": 50, "min_nse_price": 50.0, "min_nse_avg_turnover_inr": 50000000},
        "watchlists": {
            "stocks_nse": ["RELIANCE.NS", "TCS.NS", "CDSL.NS", "MCX.NS", "BEL.NS", "HAL.NS"],
            "commodities": ["GC=F", "SI=F", "CL=F", "NG=F"],
            "crypto_binance": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"],
        },
    }


def evaluate_classic_boss(
    df_d: pd.DataFrame, df_w: pd.DataFrame, df_m: pd.DataFrame, daily_idx: int = -2
) -> Dict | None:
    if df_d is None or df_w is None or df_m is None:
        return None
    if len(df_d) < 30 or len(df_w) < 25 or len(df_m) < 25:
        return None

    def _upper_check(df_tf: pd.DataFrame, idx: int):
        _, up, dn = ms.calc_bollinger_bands(df_tf["Close"], 20, 2.0)
        rsi = ms.calc_rsi(df_tf["Close"], 14)
        c = float(df_tf["Close"].iloc[idx])
        u = float(up.iloc[idx])
        l = float(dn.iloc[idx])
        r = float(rsi.iloc[idx])
        if pd.isna(u) or pd.isna(l):
            return False, False, 50.0
        return (c > u and r > 60.0), (c < l and r < 40.0), r

    d_bull, d_bear, d_rsi = _upper_check(df_d, daily_idx)
    w_bull, w_bear, w_rsi = _upper_check(df_w, -2)
    m_bull, m_bear, m_rsi = _upper_check(df_m, -2)

    vol_avg = float(df_d["Volume"].rolling(20).mean().iloc[daily_idx])
    vol_now = float(df_d["Volume"].iloc[daily_idx])
    if pd.isna(vol_avg) or vol_avg <= 0 or vol_now <= vol_avg:
        return None

    vol_ratio = round(vol_now / vol_avg, 2)
    close = float(df_d["Close"].iloc[daily_idx])
    atr = float(ms.calc_atr(df_d, 14).iloc[daily_idx])
    ts = str(df_d.index[daily_idx])[:10]

    if d_bull and w_bull and m_bull:
        sl = round(close - 1.5 * atr, 4)
        return {
            "mode": "CLASSIC-BOSS",
            "timeframe": "D+W+M",
            "direction": "BUY",
            "candle_ts": ts,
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
            "candle_ts": ts,
            "price": round(close, 4),
            "sl": sl,
            "target": round(close - 2.5 * (sl - close), 4),
            "rsi": round(d_rsi, 1),
            "vol_ratio": vol_ratio,
            "reason": f"Triple Lower BB + RSI D:{d_rsi:.0f}/W:{w_rsi:.0f}/M:{m_rsi:.0f} + Vol {vol_ratio}x",
        }
    return None


def send_telegram_from_ui(cfg: Dict, msg: str) -> bool:
    token, chat_id = "", ""
    try:
        token = st.secrets.get("TELEGRAM_BOT_TOKEN", "")
        chat_id = st.secrets.get("TELEGRAM_CHAT_ID", "")
    except Exception:
        pass
    token = token or os.getenv("TELEGRAM_BOT_TOKEN") or cfg.get("telegram", {}).get("bot_token", "")
    chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID") or cfg.get("telegram", {}).get("chat_id", "")
    if not token or "YOUR_TELEGRAM" in token or not chat_id or "YOUR_TELEGRAM" in chat_id:
        return False
    return ms.send_telegram({"telegram": {"bot_token": token, "chat_id": chat_id, "enabled": True}}, msg)


def main() -> None:
    cfg = load_config()
    watch = cfg["watchlists"]
    settings = cfg.get("settings", {})

    st.title("🔥 Early BOSS, Swing & Long-Term Screener")
    st.caption(
        f"Universe: {len(watch.get('stocks_nse', []))} NSE Stocks (Large + Mid + Small Cap) • "
        f"{len(watch.get('commodities', []))} Commodities • {len(watch.get('crypto_binance', []))} Crypto | "
        f"{datetime.now(ms.IST).strftime('%d-%b-%Y %H:%M IST')}"
    )

    with st.sidebar:
        st.header("Scanner Controls")
        scanner_mode = st.radio(
            "Screener Mode",
            [
                "🔥 Early BOSS (Day-1 D+W+M)",
                "👑 Classic BOSS (Triple BB)",
                "📈 Swing Trading (1D)",
                "🏦 Long-Term (1W)",
                "🏛️ Long-Term (1M)",
            ],
        )
        markets_selected = st.multiselect(
            "Markets",
            ["NSE Stocks", "Commodities", "Crypto"],
            default=["NSE Stocks", "Commodities", "Crypto"],
        )
        direction_filter = st.multiselect("Direction", ["BUY", "SELL"], default=["BUY", "SELL"])
        include_live = st.checkbox("Include Today's Live Candle (3:15 PM BTST)", value=False)
        apply_liq = st.checkbox("Filter Illiquid NSE Stocks (Turnover >= ₹5 Cr)", value=True)
        extra_symbols = st.text_input("Extra Symbols (comma-separated, e.g. KPITTECH.NS, SUIUSDT)", "")
        send_tg = st.checkbox("Send matches to Telegram", value=False)
        run_btn = st.button("🚀 Run Batch Scan", type="primary", use_container_width=True)

    if not run_btn:
        st.info("Select your mode and markets on the left, then click **🚀 Run Batch Scan** (~25-40 seconds for 220+ assets).")
        return

    nse_list = list(watch.get("stocks_nse", [])) if "NSE Stocks" in markets_selected else []
    comm_list = list(watch.get("commodities", [])) if "Commodities" in markets_selected else []
    crypto_list = list(watch.get("crypto_binance", [])) if "Crypto" in markets_selected else []

    if extra_symbols.strip():
        for raw in extra_symbols.split(","):
            sym = raw.strip().upper()
            if not sym:
                continue
            if sym.endswith("USDT") and sym not in crypto_list:
                crypto_list.append(sym)
            elif "=F" in sym and sym not in comm_list:
                comm_list.append(sym)
            else:
                if not sym.endswith(".NS") and not sym.endswith(".BO"):
                    sym = f"{sym}.NS"
                if sym not in nse_list:
                    nse_list.append(sym)

    yf_all = nse_list + comm_list
    batch_size = int(settings.get("batch_size", 50))
    min_price = float(settings.get("min_nse_price", 50.0))
    min_turnover = float(settings.get("min_nse_avg_turnover_inr", 50000000))

    with st.spinner(f"Batch downloading market data for {len(yf_all) + len(crypto_list)} assets..."):
        need_dwm = scanner_mode.startswith("🔥") or scanner_mode.startswith("👑")
        yf_d = ms.fetch_yfinance_batch(yf_all, "1d", batch_size) if (need_dwm or "1D" in scanner_mode or apply_liq) else {}
        yf_w = ms.fetch_yfinance_batch(yf_all, "1w", batch_size) if (need_dwm or "1W" in scanner_mode) else {}
        yf_m = ms.fetch_yfinance_batch(yf_all, "1m", batch_size) if (need_dwm or "1M" in scanner_mode) else {}

        cr_d, cr_w, cr_m = {}, {}, {}
        for sym in crypto_list:
            if need_dwm or "1D" in scanner_mode:
                cr_d[sym] = ms.fetch_binance_klines(sym, "1d")
            if need_dwm or "1W" in scanner_mode:
                cr_w[sym] = ms.fetch_binance_klines(sym, "1w")
            if need_dwm or "1M" in scanner_mode:
                cr_m[sym] = ms.fetch_binance_klines(sym, "1m")

    assets = [("NSE", s) for s in nse_list] + [("COMMODITY", s) for s in comm_list] + [("CRYPTO", s) for s in crypto_list]
    results: List[Dict] = []

    for market, symbol in assets:
        df_d = cr_d.get(symbol) if market == "CRYPTO" else yf_d.get(symbol)
        df_w = cr_w.get(symbol) if market == "CRYPTO" else yf_w.get(symbol)
        df_m = cr_m.get(symbol) if market == "CRYPTO" else yf_m.get(symbol)
        d_idx = ms.get_daily_eval_offset(df_d, market, include_live=include_live)

        if market == "NSE" and apply_liq and not ms.passes_nse_liquidity(df_d, min_price, min_turnover, eval_idx=d_idx):
            continue

        sig = None
        if scanner_mode.startswith("🔥"):
            sig = ms.evaluate_early_boss(df_d, df_w, df_m, daily_idx=d_idx)
        elif scanner_mode.startswith("👑"):
            sig = evaluate_classic_boss(df_d, df_w, df_m, daily_idx=d_idx)
        elif "1D" in scanner_mode:
            sig = ms.evaluate_swing_daily(df_d, eval_idx=d_idx)
        elif "1W" in scanner_mode:
            sig = ms.evaluate_long_term(df_w, "1w", None, eval_idx=-2)
        elif "1M" in scanner_mode:
            sig = ms.evaluate_long_term(df_m, "1m", None, eval_idx=-2)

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
                send_telegram_from_ui(cfg, ms.format_telegram_message("[STREAMLIT-SCAN]", market, symbol, sig))

    if not results:
        st.warning("No assets matched the selected criteria on the evaluated candle.")
        return

    df_res = pd.DataFrame(results)
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Matches", len(df_res))
    c2.metric("🟢 BUY Signals", int((df_res["Direction"] == "🟢 BUY").sum()))
    c3.metric("🔴 SELL Signals", int((df_res["Direction"] == "🔴 SELL").sum()))

    st.dataframe(df_res, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Results (CSV)",
        data=df_res.to_csv(index=False).encode("utf-8"),
        file_name=f"boss_scan_{datetime.now(ms.IST).strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
