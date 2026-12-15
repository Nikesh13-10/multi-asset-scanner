#!/usr/bin/env python3
"""
Streamlit Dashboard: Top 3 Profit-Tested Engines + Early BOSS Multi-Asset Screener
  1. 🏆 NR7 Breakout (Uptrend 50>200 EMA + Vol)
  2. 🎯 20 EMA Pullback (Uptrend 50>200 EMA + Vol)
  3. ⚡ SuperTrend(10,3) Flip + Vol (>50 EMA)
  4. 🔥 Early BOSS (Day-1 D+W+M Breakout/Breakdown — NSE + Commodities + Crypto)
  5. 📊 Historical Backtest (Last 30 / 60 / 90 / 120 Trading Days on Real Market Data)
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
    page_title="Top 3 + Early BOSS Multi-Asset Screener",
    page_icon="🏆",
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
            "batch_size": 50,
            "request_delay_seconds": 0.25,
            "min_nse_price": 50.0,
            "min_nse_avg_turnover_inr": 50000000,
        },
        "watchlists": {
            "stocks_nse": ["RELIANCE.NS", "TCS.NS", "CDSL.NS", "MCX.NS", "BEL.NS", "HAL.NS"],
            "commodities": ["GC=F", "SI=F", "CL=F", "NG=F"],
            "crypto_binance": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"],
        },
    }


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

    st.title("🏆 Top 3 + 🔥 Early BOSS Multi-Asset Screener")
    st.caption(
        f"Universe: {len(watch.get('stocks_nse', []))} NSE Stocks • "
        f"{len(watch.get('commodities', []))} Commodities • {len(watch.get('crypto_binance', []))} Crypto | "
        f"{datetime.now(ms.IST).strftime('%d-%b-%Y %H:%M IST')}"
    )

    with st.sidebar:
        st.header("Scanner Controls")
        run_type = st.radio(
            "Action",
            [
                "📡 Live / Today Scan",
                "📊 Historical Backtest (Real Data)",
            ],
        )
        scanner_mode = st.radio(
            "Screener Engine",
            [
                "🚀 All 4 Profit Engines (Top 3 + BOSS)",
                "🏆 NR7 Breakout (Uptrend)",
                "🎯 20 EMA Pullback (Uptrend)",
                "⚡ SuperTrend(10,3) Flip + Vol",
                "🔥 Early BOSS (Day-1 D+W+M)",
            ],
        )
        lookback_days = 90
        if run_type.startswith("📊"):
            lookback_days = st.select_slider(
                "Backtest Period (Trading Days)",
                options=[30, 60, 90, 120],
                value=90,
            )

        markets_selected = st.multiselect(
            "Markets",
            ["NSE Stocks", "Commodities", "Crypto"],
            default=["NSE Stocks", "Commodities", "Crypto"],
        )
        direction_filter = st.multiselect("Direction", ["BUY", "SELL"], default=["BUY", "SELL"])

        include_live = False
        send_tg = False
        if run_type.startswith("📡"):
            include_live = st.checkbox("Include Today's Live Candle (3:15 PM BTST)", value=False)
            send_tg = st.checkbox("Send matches to Telegram", value=False)

        apply_liq = st.checkbox("Filter Illiquid NSE Stocks (Turnover >= ₹5 Cr)", value=True)
        extra_symbols = st.text_input("Extra Symbols (comma-separated, e.g. KPITTECH.NS, SUIUSDT)", "")
        btn_label = "📊 Run Real-Data Backtest" if run_type.startswith("📊") else "🚀 Run Batch Scan"
        run_btn = st.button(btn_label, type="primary", use_container_width=True)

    if not run_btn:
        st.info(
            "Select **📡 Live / Today Scan** or **📊 Historical Backtest (Real Data)** on the left, "
            "then click the button (~45–90 seconds for ~487 NSE stocks + Commodities + Crypto)."
        )
        return

    run_all = scanner_mode.startswith("🚀")
    run_nr7 = run_all or scanner_mode.startswith("🏆")
    run_ema20 = run_all or scanner_mode.startswith("🎯")
    run_st = run_all or scanner_mode.startswith("⚡")
    run_eb = run_all or scanner_mode.startswith("🔥")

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

    batch_size = int(settings.get("batch_size", 50))
    delay = float(settings.get("request_delay_seconds", 0.25))
    min_price = float(settings.get("min_nse_price", 50.0))
    min_turnover = float(settings.get("min_nse_avg_turnover_inr", 50000000))

    yf_list = nse_list + comm_list

    with st.spinner(f"Downloading real market data for {len(nse_list) + len(comm_list) + len(crypto_list)} assets..."):
        yf_d = ms.fetch_yfinance_batch(yf_list, "1d", batch_size=batch_size, delay=delay) if yf_list else {}
        yf_w = ms.fetch_yfinance_batch(yf_list, "1w", batch_size=batch_size, delay=delay) if (run_eb and yf_list) else {}
        yf_m = ms.fetch_yfinance_batch(yf_list, "1m", batch_size=batch_size, delay=delay) if (run_eb and yf_list) else {}

        cr_d, cr_w, cr_m = {}, {}, {}
        if crypto_list:
            for sym in crypto_list:
                cr_d[sym] = ms.fetch_binance_klines(sym, "1d")
                if run_eb:
                    cr_w[sym] = ms.fetch_binance_klines(sym, "1w")
                    cr_m[sym] = ms.fetch_binance_klines(sym, "1m")

    assets = (
        [("NSE", s) for s in nse_list]
        + [("COMMODITY", s) for s in comm_list]
        + [("CRYPTO", s) for s in crypto_list]
    )

    # -----------------------------------------------------------------------
    # MODE A: Historical Backtest (Real Market Data)
    # -----------------------------------------------------------------------
    if run_type.startswith("📊"):
        all_trades: List[Dict] = []
        for market, symbol in assets:
            df_d = cr_d.get(symbol) if market == "CRYPTO" else yf_d.get(symbol)
            df_w = cr_w.get(symbol) if market == "CRYPTO" else yf_w.get(symbol)
            df_m = cr_m.get(symbol) if market == "CRYPTO" else yf_m.get(symbol)
            t_list = ms.backtest_asset_history(
                market=market,
                symbol=symbol,
                df_d=df_d,
                df_w=df_w,
                df_m=df_m,
                lookback_days=lookback_days,
                run_nr7=run_nr7,
                run_ema20=run_ema20,
                run_st=run_st,
                run_eb=run_eb,
                apply_liq=apply_liq,
                min_price=min_price,
                min_turnover=min_turnover,
            )
            for tr in t_list:
                dir_code = "BUY" if "BUY" in tr["Direction"] else "SELL"
                if dir_code in direction_filter:
                    all_trades.append(tr)

        if not all_trades:
            st.warning(f"No historical trades triggered in the last {lookback_days} trading days for the selected filters.")
            return

        df_bt = pd.DataFrame(all_trades).sort_values(by=["Signal Date", "Return %"], ascending=[False, False]).reset_index(drop=True)
        total = len(df_bt)
        wins = int((df_bt["Return %"] > 0).sum())
        win_rate = round((wins / total) * 100.0, 1) if total else 0.0
        targets_hit = int((df_bt["Status"] == "🎯 TARGET HIT").sum())
        sl_hit = int((df_bt["Status"] == "❌ SL HIT").sum())
        avg_ret = round(float(df_bt["Return %"].mean()), 2)
        best_ret = round(float(df_bt["Return %"].max()), 2)

        st.subheader(f"📊 Real-Data Backtest Results (Last {lookback_days} Trading Days)")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Signals", total)
        c2.metric("Win Rate (Ret > 0%)", f"{win_rate}%")
        c3.metric("🎯 Target / ❌ SL", f"{targets_hit} / {sl_hit}")
        c4.metric("Avg Return / Trade", f"{avg_ret:+.2f}%")
        c5.metric("Best Trade", f"{best_ret:+.2f}%")

        st.dataframe(df_bt, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Backtest Report (CSV)",
            data=df_bt.to_csv(index=False).encode("utf-8"),
            file_name=f"backtest_{lookback_days}d_{datetime.now(ms.IST).strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
        )
        return

    # -----------------------------------------------------------------------
    # MODE B: Live / Today Scan
    # -----------------------------------------------------------------------
    results: List[Dict] = []
    for market, symbol in assets:
        df_d = cr_d.get(symbol) if market == "CRYPTO" else yf_d.get(symbol)
        df_w = cr_w.get(symbol) if market == "CRYPTO" else yf_w.get(symbol)
        df_m = cr_m.get(symbol) if market == "CRYPTO" else yf_m.get(symbol)
        d_idx = ms.get_daily_eval_offset(df_d, market, include_live=include_live)

        if market == "NSE" and apply_liq and not ms.passes_nse_liquidity(df_d, min_price, min_turnover, eval_idx=d_idx):
            continue

        sigs: List[Dict] = []
        if run_nr7:
            s_nr7 = ms.evaluate_nr7_breakout(df_d, eval_idx=d_idx)
            if s_nr7:
                sigs.append(s_nr7)
        if run_ema20:
            s_ema = ms.evaluate_ema20_pullback(df_d, eval_idx=d_idx)
            if s_ema:
                sigs.append(s_ema)
        if run_st:
            s_st = ms.evaluate_supertrend_flip(df_d, eval_idx=d_idx)
            if s_st:
                sigs.append(s_st)
        if run_eb:
            s_eb = ms.evaluate_early_boss(df_d, df_w, df_m, daily_idx=d_idx)
            if s_eb:
                sigs.append(s_eb)

        for sig in sigs:
            if sig["direction"] not in direction_filter:
                continue
            display_sym = ms.COMMODITY_LABELS.get(symbol, symbol.replace(".NS", ""))
            results.append(
                {
                    "Mode": ms._format_mode_tag(sig["mode"]),
                    "Market": market,
                    "Symbol": display_sym,
                    "Direction": "🟢 BUY" if sig["direction"] == "BUY" else "🔴 SELL",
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
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Matches", len(df_res))
    c2.metric("🏆 NR7 Breakout", int((df_res["Mode"] == "🏆 NR7-BREAKOUT").sum()))
    c3.metric("🎯 20 EMA Pullback", int((df_res["Mode"] == "🎯 20EMA-PULLBACK").sum()))
    c4.metric("⚡ SuperTrend Flip", int((df_res["Mode"] == "⚡ SUPERTREND-FLIP").sum()))
    c5.metric("🔥 Early BOSS", int((df_res["Mode"] == "🔥 EARLY-BOSS").sum()))

    st.dataframe(df_res, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Results (CSV)",
        data=df_res.to_csv(index=False).encode("utf-8"),
        file_name=f"top3_boss_scan_{datetime.now(ms.IST).strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
