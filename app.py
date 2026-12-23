#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Crypto Research Dashboard
=========================
Образовательный инструмент для анализа криптовалютных временных рядов.

Возможности:
- Живой мониторинг свечей Binance с индикаторами (SMA, Bollinger, RSI, MACD)
- Статистический бэктестинг паттерна: пересечение SMA(20) снизу вверх + RSI < 30
- Расчёт Win Rate и среднего изменения цены через 3, 5, 10 свечей
- Визуализация успешных и ложных исторических сигналов на графике

Режим строго "только чтение". Без API-ключей, кошельков и исполнения ордеров.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import ta
from streamlit_autorefresh import st_autorefresh

# ----------------------------------------------------------------------
# Конфигурация страницы
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Crypto Research Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

BINANCE_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"
COINGECKO_OHLC_URL = "https://api.coingecko.com/api/v3"


# ----------------------------------------------------------------------
# Работа с данными (публичный REST API Binance, только чтение)
# ----------------------------------------------------------------------
def fetch_klines(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """Загружает свечи из Binance, затем пробует Kraken и CoinGecko."""
    params = {"symbol": symbol.upper(), "interval": interval, "limit": int(limit)}
    errors = []

    try:
        response = requests.get(BINANCE_KLINES_URL, params=params, timeout=30)
        response.raise_for_status()
        raw = response.json()
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"Binance API вернул некорректный ответ: {raw}")

        df = pd.DataFrame(
            raw,
            columns=[
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_asset_volume", "number_of_trades",
                "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore",
            ],
        )
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df.attrs["source"] = "Binance"
    except Exception as exc:
        errors.append(f"Binance: {exc}")
        df = pd.DataFrame()

    if df.empty:
        try:
            df = fetch_kraken_ohlc(symbol, interval, limit)
            df.attrs["source"] = "Kraken"
        except Exception as exc:
            errors.append(f"Kraken: {exc}")
            df = pd.DataFrame()

    if df.empty:
        try:
            df = fetch_coingecko_ohlc(symbol, interval, limit)
            df.attrs["source"] = "CoinGecko"
        except Exception as exc:
            errors.append(f"CoinGecko: {exc}")

    if df.empty:
        raise RuntimeError("Не удалось загрузить свечи ни из одного источника. " + "; ".join(errors))

    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=numeric_cols).tail(limit).copy()
    if df.empty:
        raise RuntimeError("Источники вернули данные без корректных числовых значений.")
    return df[["open_time", "open", "high", "low", "close", "volume"]]


def split_symbol(symbol: str):
    symbol = symbol.upper()
    for quote in ("USDT", "USDC", "FDUSD", "BUSD", "EUR", "USD", "BTC", "ETH"):
        if symbol.endswith(quote) and len(symbol) > len(quote):
            return symbol[:-len(quote)], quote
    raise ValueError(f"Не удалось определить базовую и котируемую валюту для {symbol}")


def fetch_kraken_ohlc(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    base, quote = split_symbol(symbol)
    kraken_quote = "USD" if quote in ("USDT", "USDC", "USD") else quote
    kraken_base = "XBT" if base == "BTC" else base
    interval_map = {
        "1m": 1, "3m": 5, "5m": 5, "15m": 15, "30m": 30,
        "1h": 60, "2h": 240, "4h": 240, "6h": 240,
        "8h": 240, "12h": 1440, "1d": 1440,
    }
    response = requests.get(
        KRAKEN_OHLC_URL,
        params={"pair": f"{kraken_base}{kraken_quote}", "interval": interval_map.get(interval, 60)},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("error"):
        raise ValueError(", ".join(payload["error"]))

    result = payload.get("result", {})
    ohlc_key = next((key for key in result if key != "last"), None)
    if not ohlc_key:
        raise ValueError("Kraken не вернул массив свечей")

    rows = result[ohlc_key][-limit:]
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "vwap", "volume", "count"])
    df["open_time"] = pd.to_datetime(pd.to_numeric(df["time"]), unit="s", utc=True)
    return df[["open_time", "open", "high", "low", "close", "volume"]]


COINGECKO_IDS = {
    "BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana",
    "BNB": "binancecoin", "XRP": "ripple", "ADA": "cardano",
    "DOGE": "dogecoin", "DOT": "polkadot", "AVAX": "avalanche-2",
    "LINK": "chainlink", "LTC": "litecoin", "XLM": "stellar",
    "ATOM": "cosmos", "UNI": "uniswap", "MATIC": "matic-network",
    "NEAR": "near",
}


def fetch_coingecko_ohlc(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    base, quote = split_symbol(symbol)
    coin_id = COINGECKO_IDS.get(base)
    if not coin_id:
        raise ValueError(f"CoinGecko fallback не настроен для {base}")

    vs_currency = "usd" if quote in ("USDT", "USDC", "FDUSD", "BUSD", "USD") else quote.lower()
    minutes = {
        "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
        "1h": 60, "2h": 120, "4h": 240, "6h": 360,
        "8h": 480, "12h": 720, "1d": 1440,
    }.get(interval, 60)
    estimated_days = min(365, max(1, (limit * minutes + 1439) // 1440))
    allowed_days = [1, 7, 14, 30, 90, 180, 365]
    days = min(allowed_days, key=lambda value: abs(value - estimated_days))

    response = requests.get(
        f"{COINGECKO_OHLC_URL}/coins/{coin_id}/ohlc",
        params={"vs_currency": vs_currency, "days": days},
        timeout=30,
    )
    response.raise_for_status()
    raw = response.json()
    if not isinstance(raw, list) or not raw:
        raise ValueError("CoinGecko не вернул массив OHLC")

    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close"])
    df["open_time"] = pd.to_datetime(pd.to_numeric(df["timestamp"]), unit="ms", utc=True)
    df["volume"] = 0.0
    return df[["open_time", "open", "high", "low", "close", "volume"]]


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Расчёт технических индикаторов с помощью библиотека ta:
    - SMA(20)
    - Полосы Боллинджера (20, 2)
    - RSI(14)
    - MACD (12, 26, 9)
    """
    df = df.copy()

    # SMA 20
    df["sma_20"] = ta.trend.SMAIndicator(close=df["close"], window=20).sma_indicator()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close=df["close"], window=20, window_dev=2)
    df["bb_high"] = bb.bollinger_hband()
    df["bb_low"] = bb.bollinger_lband()
    df["bb_mid"] = bb.bollinger_mavg()

    # RSI 14
    df["rsi_14"] = ta.momentum.RSIIndicator(close=df["close"], window=14).rsi()

    # MACD
    macd = ta.trend.MACD(
        close=df["close"],
        window_slow=26,
        window_fast=12,
        window_sign=9,
    )
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()

    return df


def detect_pattern_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Обнаружение паттерна на истории:
    - цена закрытия пересекла SMA(20) снизу вверх
    - RSI(14) находится в зоне перепроданности (< 30)
    """
    df = df.copy()
    df["prev_close"] = df["close"].shift(1)
    df["prev_sma"] = df["sma_20"].shift(1)

    df["signal"] = (
        (df["close"] > df["sma_20"])
        & (df["prev_close"] <= df["prev_sma"])
        & (df["rsi_14"] < 30)
    )
    return df


def calculate_performance(df: pd.DataFrame, lookaheads: list = [3, 5, 10]):
    """
    Проверяет, двигалась ли цена в ожидаемом направлении (вверх) через N свечей
    после каждого сигнала. Возвращает DataFrame с сигналами и словарь метрик.
    """
    df = df.copy()

    for n in lookaheads:
        df[f"future_close_{n}"] = df["close"].shift(-n)
        df[f"win_{n}"] = df[f"future_close_{n}"] > df["close"]
        df[f"pct_change_{n}"] = (df[f"future_close_{n}"] - df["close"]) / df["close"] * 100.0

    signals = df[df["signal"]].copy()
    results = {}

    for n in lookaheads:
        valid_mask = signals[f"win_{n}"].notna()
        total = int(valid_mask.sum())
        wins = int(signals.loc[valid_mask, f"win_{n}"].sum()) if total > 0 else 0
        win_rate = (wins / total * 100.0) if total > 0 else 0.0
        avg_change = (
            float(signals.loc[valid_mask, f"pct_change_{n}"].mean()) if total > 0 else 0.0
        )
        results[n] = {
            "total": total,
            "wins": wins,
            "losses": total - wins,
            "win_rate": win_rate,
            "avg_change": avg_change,
        }

    return signals, results


def is_pattern_active_now(df: pd.DataFrame) -> bool:
    """
    Проверяет, сформировался ли паттерн на последней закрытой свече.
    """
    if len(df) < 2:
        return False
    last = df.iloc[-1]
    prev = df.iloc[-2]
    return bool(
        last["close"] > last["sma_20"]
        and prev["close"] <= prev["sma_20"]
        and last["rsi_14"] < 30
    )


def build_plotly_chart(df: pd.DataFrame, signals: pd.DataFrame, symbol: str, lookahead_n: int = 5):
    """
    Строит интерактивный график Plotly с 3 панелями:
    1. Цена, SMA(20), Боллинджеры, исторические сигналы (стрелки)
    2. RSI(14)
    3. MACD
    """
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=(
            f"{symbol} — Цена, SMA(20), Боллинджеры",
            "RSI (14)",
            "MACD (12, 26, 9)",
        ),
    )

    # Японские свечи
    fig.add_trace(
        go.Candlestick(
            x=df["open_time"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Цена",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ),
        row=1,
        col=1,
    )

    # SMA 20
    fig.add_trace(
        go.Scatter(
            x=df["open_time"],
            y=df["sma_20"],
            mode="lines",
            line=dict(color="#2196f3", width=1.5),
            name="SMA 20",
        ),
        row=1,
        col=1,
    )

    # Полосы Боллинджера
    fig.add_trace(
        go.Scatter(
            x=df["open_time"],
            y=df["bb_high"],
            mode="lines",
            line=dict(color="rgba(200, 200, 200, 0.6)", width=1),
            name="BB Верх",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["open_time"],
            y=df["bb_low"],
            mode="lines",
            line=dict(color="rgba(200, 200, 200, 0.6)", width=1),
            name="BB Низ",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # Маркеры сигналов (зелёный = успешный, красный = ложный)
    win_col = f"win_{lookahead_n}"
    if win_col in signals.columns:
        win_signals = signals[signals[win_col] == True]
        loss_signals = signals[signals[win_col] == False]

        fig.add_trace(
            go.Scatter(
                x=win_signals["open_time"],
                y=win_signals["low"] * 0.997,
                mode="markers",
                marker=dict(
                    symbol="triangle-up",
                    color="#00e676",
                    size=12,
                    line=dict(width=1, color="#000000"),
                ),
                name=f"Успешный сигнал (N={lookahead_n})",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=loss_signals["open_time"],
                y=loss_signals["low"] * 0.997,
                mode="markers",
                marker=dict(
                    symbol="triangle-down",
                    color="#ff5252",
                    size=12,
                    line=dict(width=1, color="#000000"),
                ),
                name=f"Ложный сигнал (N={lookahead_n})",
            ),
            row=1,
            col=1,
        )

    # RSI
    fig.add_trace(
        go.Scatter(
            x=df["open_time"],
            y=df["rsi_14"],
            mode="lines",
            line=dict(color="#9c27b0", width=1.5),
            name="RSI 14",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=30, line_dash="dash", line_color="#ff5252", row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#ff5252", row=2, col=1)

    # MACD
    fig.add_trace(
        go.Scatter(
            x=df["open_time"],
            y=df["macd"],
            mode="lines",
            line=dict(color="#2196f3", width=1.5),
            name="MACD",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["open_time"],
            y=df["macd_signal"],
            mode="lines",
            line=dict(color="#ff9800", width=1.5),
            name="Signal",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=df["open_time"],
            y=df["macd_hist"],
            marker_color="rgba(150, 150, 150, 0.6)",
            name="Histogram",
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        height=900,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=60, b=10),
    )
    fig.update_yaxes(title_text="Цена", row=1, col=1)
    fig.update_yaxes(title_text="RSI", row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)

    return fig


# ----------------------------------------------------------------------
# Основной интерфейс Streamlit
# ----------------------------------------------------------------------
def main():
    st.title("📈 Crypto Research Dashboard — образовательный бэктестинг и мониторинг")
    st.markdown(
        "Режим **только чтение**. Исторические и текущие данные загружаются с Binance, "
        "с резервными публичными источниками Kraken и CoinGecko. "
        "Не подключается к кошелькам и не отправляет ордера."
    )

    # ------------------- Боковая панель -------------------
    with st.sidebar:
        st.header("Настройки")

        symbol = st.text_input("Торговая пара", value="BTCUSDT").strip().upper()
        interval = st.selectbox(
            "Таймфрейм",
            options=["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d"],
            index=2,
        )
        limit = st.slider("Количество свечей", min_value=100, max_value=1000, value=500, step=100)
        lookahead = st.selectbox("Проверка через N свечей", options=[3, 5, 10], index=1)

        st.divider()
        st.subheader("Автообновление")
        auto_refresh = st.toggle("Включить автообновление", value=False)
        refresh_ms = st.number_input("Интервал (мс)", min_value=5000, max_value=3600000, value=30000, step=5000)

        if auto_refresh:
            st_autorefresh(interval=refresh_ms, key="binance_autorefresh")

        if st.button("Применить и обновить данные", type="primary"):
            st.rerun()

    # ------------------- Загрузка и расчёт -------------------
    try:
        with st.spinner(f"Загрузка {limit} свечей для {symbol}..."):
            df_raw = fetch_klines(symbol, interval, limit)
        st.caption(f"Источник данных: {df_raw.attrs.get('source', 'неизвестен')}")

        if df_raw.empty or len(df_raw) < 50:
            st.error("Недостаточно данных. Проверьте тикер или таймфрейм.")
            st.stop()

        df = add_technical_indicators(df_raw)
        df = detect_pattern_signals(df)
        signals, performance = calculate_performance(df, lookaheads=[3, 5, 10])

        pattern_now = is_pattern_active_now(df)

    except Exception as e:
        st.error(f"Ошибка при загрузке/расчёте: {e}")
        st.stop()

    # ------------------- Статус текущей свечи -------------------
    st.subheader("🔎 Текущая рыночная ситуация")
    latest_close = float(df["close"].iloc[-1])
    latest_rsi = float(df["rsi_14"].iloc[-1])
    latest_sma = float(df["sma_20"].iloc[-1])

    col_status, col_m1, col_m2, col_m3 = st.columns([2, 1, 1, 1])

    with col_status:
        if pattern_now:
            st.success(
                f"Паттерн сформирован на последней свече.\n"
                f"Цена: {latest_close:.4f} | SMA20: {latest_sma:.4f} | RSI: {latest_rsi:.1f}"
            )
            res = performance[lookahead]
            st.info(
                f"На истории за последние {limit} свечей этот паттерн отработал "
                f"в **{res['win_rate']:.1f}%** случаев (через {lookahead} свечей)."
            )
        else:
            st.warning(
                f"Паттерн на последней свече не сформирован.\n"
                f"Цена: {latest_close:.4f} | SMA20: {latest_sma:.4f} | RSI: {latest_rsi:.1f}"
            )

    # ------------------- Блок метрик -------------------
    st.subheader("📊 Статистика по сигналам (история)")
    res3 = performance[3]
    res5 = performance[5]
    res10 = performance[10]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Всего сигналов", value=res5["total"])
    with m2:
        st.metric(f"Win Rate (N={lookahead})", value=f"{res5['win_rate']:.1f}%")
    with m3:
        false_rate = 100.0 - res5["win_rate"] if res5["total"] > 0 else 0.0
        st.metric("Ложных срабатываний", value=f"{false_rate:.1f}%")
    with m4:
        st.metric("Среднее изменение цены", value=f"{res5['avg_change']:+.2f}%")

    st.markdown("---")
    st.subheader("Детализация по горизонтам прогноза")

    detail_cols = st.columns(3)
    horizons = [(3, res3), (5, res5), (10, res10)]
    for col, (n, res) in zip(detail_cols, horizons):
        with col:
            st.markdown(f"**Через {n} свечи**")
            st.write(f"Всего: {res['total']}")
            st.write(f"Успешных: {res['wins']}")
            st.write(f"Ложных: {res['losses']}")
            st.write(f"Win Rate: {res['win_rate']:.1f}%")
            st.write(f"Средн. изменение: {res['avg_change']:+.2f}%")

    st.divider()

    # ------------------- График -------------------
    st.subheader("📉 График с историческими сигналами")
    fig = build_plotly_chart(df, signals, symbol, lookahead_n=lookahead)
    st.plotly_chart(fig, use_container_width=True)

    # ------------------- Таблица сигналов -------------------
    st.subheader("📋 Последние найденные сигналы на истории")
    if not signals.empty:
        display_cols = ["open_time", "close", "sma_20", "rsi_14"]
        for n in [3, 5, 10]:
            if f"pct_change_{n}" in signals.columns:
                display_cols.append(f"pct_change_{n}")
                display_cols.append(f"win_{n}")

        recent_signals = signals[display_cols].tail(20).copy()
        recent_signals["open_time"] = recent_signals["open_time"].dt.strftime("%Y-%m-%d %H:%M")

        for col in [f"pct_change_{n}" for n in [3, 5, 10] if f"pct_change_{n}" in recent_signals.columns]:
            recent_signals[col] = recent_signals[col].map(lambda x: f"{x:+.2f}%" if pd.notna(x) else "—")

        st.dataframe(recent_signals, use_container_width=True, hide_index=True)
    else:
        st.info("Сигналов по заданным условиям не найдено.")


if __name__ == "__main__":
    main()
