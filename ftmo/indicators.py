"""Индикаторы и подготовка данных.

Реализованы на pandas/numpy без обязательной зависимости от TA-Lib:
RSI/ATR/ADX используют классическое сглаживание Уайлдера (то же, что в TA-Lib),
поэтому результаты сопоставимы с оригинальным ботом, но библиотека больше не нужна.

Основная точка входа — :func:`prepare_frame`: считает индикаторы на H1, добавляет
закрытые бары H4 (без подглядывания в будущее) и возвращает единый DataFrame,
с которым работают стратегия, модель и бэктест.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import BotConfig

#: Минут в таймфрейме (для расчёта времени закрытия бара).
TF_MINUTES: Dict[str, int] = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440,
}


def tf_minutes(name: str) -> int:
    key = str(name).upper().strip()
    if key not in TF_MINUTES:
        raise ValueError(f"Неизвестный таймфрейм: {name!r} (ожидается одно из {list(TF_MINUTES)})")
    return TF_MINUTES[key]


# ---------------------------------------------------------------------------
# Базовые сглаживания
# ---------------------------------------------------------------------------
def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def _wilder(values: np.ndarray, period: int) -> np.ndarray:
    """Сглаживание Уайлдера с корректным «затравкой» по первому среднему."""
    out = np.full(values.shape, np.nan, dtype=float)
    if len(values) < period + 1:
        return out
    seed = np.nanmean(values[1:period + 1])
    if not np.isfinite(seed):
        return out
    out[period] = seed
    prev = seed
    for i in range(period + 1, len(values)):
        value = values[i]
        if not np.isfinite(value):
            value = 0.0
        prev = (prev * (period - 1) + value) / period
        out[i] = prev
    return out


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    values = close.to_numpy(dtype=float)
    delta = np.diff(values, prepend=np.nan)
    gain = _wilder(np.where(delta > 0, delta, 0.0), period)
    loss = _wilder(np.where(delta < 0, -delta, 0.0), period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.divide(gain, loss, out=np.full_like(gain, np.nan), where=loss > 0)
    result = 100.0 - 100.0 / (1.0 + rs)
    result = np.where((loss == 0) & np.isfinite(gain), 100.0, result)
    return pd.Series(result, index=close.index, name="rsi")


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    c = close.to_numpy(dtype=float)
    prev_close = np.roll(c, 1)
    prev_close[0] = np.nan
    tr = np.maximum.reduce([
        h - l,
        np.abs(h - prev_close),
        np.abs(l - prev_close),
    ])
    tr = np.where(np.isfinite(tr), tr, 0.0)
    smoothed = _wilder(tr, period)
    return pd.Series(smoothed, index=close.index, name="atr")


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    """Возвращает (ADX, +DI, -DI) по Уайлдеру."""
    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    c = close.to_numpy(dtype=float)

    up = np.diff(h, prepend=np.nan)
    down = -np.diff(l, prepend=np.nan)
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm[0] = np.nan
    minus_dm[0] = np.nan

    prev_close = np.roll(c, 1)
    prev_close[0] = np.nan
    tr = np.maximum.reduce([h - l, np.abs(h - prev_close), np.abs(l - prev_close)])
    tr = np.where(np.isfinite(tr), tr, 0.0)

    tr_s = _wilder(tr, period)
    plus_s = _wilder(plus_dm, period)
    minus_s = _wilder(minus_dm, period)

    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = np.divide(100.0 * plus_s, tr_s, out=np.full_like(tr_s, np.nan), where=tr_s > 0)
        minus_di = np.divide(100.0 * minus_s, tr_s, out=np.full_like(tr_s, np.nan), where=tr_s > 0)
        di_sum = plus_di + minus_di
        dx = np.divide(100.0 * np.abs(plus_di - minus_di), di_sum,
                       out=np.full_like(di_sum, np.nan), where=di_sum > 0)

    # ADX — сглаженное DX; первые (period-1) значений DX не определены.
    adx_out = np.full_like(dx, np.nan)
    start = period * 2 - 1
    if len(dx) > start:
        adx_out[start] = np.nanmean(dx[period:start + 1])
        prev = adx_out[start]
        for i in range(start + 1, len(dx)):
            value = dx[i] if np.isfinite(dx[i]) else 0.0
            prev = (prev * (period - 1) + value) / period
            adx_out[i] = prev

    index = close.index
    return (
        pd.Series(adx_out, index=index, name="adx"),
        pd.Series(plus_di, index=index, name="plus_di"),
        pd.Series(minus_di, index=index, name="minus_di"),
    )


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    return macd_line, signal_line, macd_line - signal_line


def bollinger_width(close: pd.Series, period: int = 20, mult: float = 2.0) -> pd.Series:
    middle = sma(close, period)
    std = close.rolling(period, min_periods=period).std(ddof=0)
    upper = middle + mult * std
    lower = middle - mult * std
    return (upper - lower) / middle.replace(0.0, np.nan)


def stochastic_k(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    lowest = low.rolling(period, min_periods=period).min()
    highest = high.rolling(period, min_periods=period).max()
    rng = (highest - lowest).replace(0.0, np.nan)
    raw = 100.0 * (close - lowest) / rng
    return raw.rolling(3, min_periods=3).mean()


# ---------------------------------------------------------------------------
# Полный расчёт
# ---------------------------------------------------------------------------
def add_indicators(df: pd.DataFrame, cfg: BotConfig) -> pd.DataFrame:
    """Добавляет в копию DataFrame все индикаторы, нужные стратегии и модели."""
    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"В данных нет колонок: {sorted(missing)}")

    out = df.copy()
    close, high, low = out["close"], out["high"], out["low"]

    out["fast_sma"] = sma(close, cfg.sma_fast)
    out["slow_sma"] = sma(close, cfg.sma_slow)
    out["ema_trend"] = ema(close, cfg.ema_trend)
    out["rsi"] = rsi(close, cfg.rsi_period)
    out["adx"], out["plus_di"], out["minus_di"] = adx(high, low, close, cfg.adx_period)
    out["atr"] = atr(high, low, close, cfg.atr_period)
    out["atr_pct"] = (out["atr"] / close.replace(0.0, np.nan)) * 100.0

    macd_line, macd_signal, macd_hist = macd(close)
    out["macd"] = macd_line
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_hist
    out["macd_hist_atr"] = macd_hist / out["atr"].replace(0.0, np.nan)

    out["bb_width"] = bollinger_width(close)
    out["stoch_k"] = stochastic_k(high, low, close)

    out["ret_1"] = close / close.shift(1) - 1.0
    out["ret_3"] = close / close.shift(3) - 1.0
    out["ret_5"] = close / close.shift(5) - 1.0
    out["slope_atr"] = (close - close.shift(5)) / out["atr"].replace(0.0, np.nan)
    out["dist_fast_atr"] = (close - out["fast_sma"]) / out["atr"].replace(0.0, np.nan)
    out["dist_slow_atr"] = (close - out["slow_sma"]) / out["atr"].replace(0.0, np.nan)
    out["dist_ema_atr"] = (close - out["ema_trend"]) / out["atr"].replace(0.0, np.nan)
    out["di_diff"] = (out["plus_di"] - out["minus_di"]) / 100.0

    prev_fast = out["fast_sma"].shift(1)
    prev_slow = out["slow_sma"].shift(1)
    out["cross_up"] = (out["fast_sma"] > out["slow_sma"]) & (prev_fast <= prev_slow)
    out["cross_down"] = (out["fast_sma"] < out["slow_sma"]) & (prev_fast >= prev_slow)
    return out


def merge_trend(h1: pd.DataFrame, h4: pd.DataFrame, tf_trend_minutes: int = 240) -> pd.DataFrame:
    """Подмешивает в H1 индикаторы H4, используя только ЗАКРЫТЫЕ бары H4.

    Бар H4 со временем t закрывается в t+4ч, поэтому сливаем по времени закрытия.
    Это убирает подглядывание в будущее, которое было в исходной версии.
    """
    if h4 is None or len(h4) == 0:
        out = h1.copy()
        for name in ("fast_sma", "slow_sma", "ema_trend", "close", "rsi", "adx"):
            out[f"h4_{name}"] = np.nan
        out["h4_trend"] = 0
        out["h4_dist_ema_atr"] = np.nan
        out["h4_slope_atr"] = np.nan
        return out

    left = h1.copy()
    right = h4.copy()
    left["time"] = pd.to_datetime(left["time"])
    right["time"] = pd.to_datetime(right["time"])

    right = right.sort_values("time").reset_index(drop=True)
    right["time_closed"] = right["time"] + pd.Timedelta(minutes=tf_trend_minutes)
    right = right.rename(columns={
        "fast_sma": "h4_fast_sma",
        "slow_sma": "h4_slow_sma",
        "ema_trend": "h4_ema_trend",
        "close": "h4_close",
        "rsi": "h4_rsi",
        "adx": "h4_adx",
        "atr": "h4_atr",
    })
    cols = ["time_closed", "h4_fast_sma", "h4_slow_sma", "h4_ema_trend",
            "h4_close", "h4_rsi", "h4_adx", "h4_atr"]
    right = right[cols].dropna(subset=["h4_fast_sma", "h4_slow_sma"])

    merged = pd.merge_asof(
        left.sort_values("time"),
        right.sort_values("time_closed"),
        left_on="time",
        right_on="time_closed",
        direction="backward",
        allow_exact_matches=True,
    )

    fast = merged["h4_fast_sma"]
    slow = merged["h4_slow_sma"]
    close4 = merged["h4_close"]
    ema4 = merged["h4_ema_trend"]
    merged["h4_trend"] = np.select(
        [(fast > slow) & (close4 > ema4), (fast < slow) & (close4 < ema4)],
        [1, -1],
        default=0,
    ).astype(int)
    merged["h4_dist_ema_atr"] = (close4 - ema4) / merged["h4_atr"].replace(0.0, np.nan)
    merged["h4_slope_atr"] = (fast - slow) / merged["h4_atr"].replace(0.0, np.nan)
    return merged.reset_index(drop=True)


def prepare_frame(h1: pd.DataFrame, h4: pd.DataFrame, cfg: BotConfig) -> pd.DataFrame:
    """H1 с индикаторами + закрытые H4-колонки, готовый для стратегии/модели."""
    frame = add_indicators(h1, cfg)
    trend = add_indicators(h4, cfg) if h4 is not None and len(h4) else h4
    return merge_trend(frame, trend, tf_minutes(cfg.timeframe_trend))


def closed_bars(df: pd.DataFrame, tf_min: int, now_server: pd.Timestamp) -> pd.DataFrame:
    """Оставляет только полностью сформировавшиеся бары."""
    if df is None or len(df) == 0:
        return df
    close_time = pd.to_datetime(df["time"]) + pd.Timedelta(minutes=tf_min)
    return df.loc[close_time <= pd.Timestamp(now_server)].reset_index(drop=True)


def last_closed_bar_time(df: pd.DataFrame, tf_min: int) -> Optional[pd.Timestamp]:
    if df is None or len(df) == 0:
        return None
    times = pd.to_datetime(df["time"])
    return times.iloc[-1] + pd.Timedelta(minutes=tf_min)
