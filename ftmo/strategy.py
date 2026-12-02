"""Торговая стратегия: правила сетапа.

Логика — трендовый пробой на пересечении SMA(20/50) по H1 с подтверждением
тренда H4 (SMA + EMA200), фильтрами ADX/RSI/ATR и ограничением «не догонять
цену». Все решения принимаются по ЗАКРЫТОМУ бару: вызывающая сторона обязана
передать frame без формирующегося бара (см. ``indicators.closed_bars``).

Стратегия ничего не знает о брокере, риске и вероятностной модели — только
превращает DataFrame в :class:`Signal`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import BotConfig

#: Колонки, без которых стратегия не работает.
_REQUIRED_COLUMNS = (
    "time", "open", "high", "low", "close", "atr", "atr_pct",
    "fast_sma", "slow_sma", "ema_trend", "rsi", "adx",
    "cross_up", "cross_down", "h4_trend",
)


@dataclass
class Signal:
    direction: int                 # +1 покупка, -1 продажа
    index: int                     # позиция бара в DataFrame
    time: pd.Timestamp             # время сигнального бара
    price: float                   # close сигнального бара (ориентир)
    atr: float
    reason: str = ""
    features: Dict[str, float] = field(default_factory=dict)

    @property
    def side(self) -> str:
        return "BUY" if self.direction > 0 else "SELL"


class Strategy:
    """Правила входа. Без побочных эффектов и без обращений к MT5."""

    def __init__(self, cfg: BotConfig):
        self.cfg = cfg

    # ------------------------------------------------------------------ утилиты
    @staticmethod
    def _finite(*values: float) -> bool:
        return all(v is not None and np.isfinite(v) for v in values)

    def _row_ready(self, row: pd.Series) -> bool:
        return self._finite(row.get("atr"), row.get("fast_sma"), row.get("slow_sma"),
                            row.get("ema_trend"), row.get("rsi"), row.get("adx"))

    # ------------------------------------------------------------------ правила
    def _long_ok(self, row: pd.Series, prev: pd.Series) -> bool:
        c = self.cfg
        if not c.allow_long:
            return False
        if not bool(row.get("cross_up", False)):
            return False
        if not (c.rsi_os < row["rsi"] < c.rsi_ob and row["rsi"] > 45.0):
            return False
        if row["adx"] <= c.adx_min:
            return False
        if row["close"] <= row["ema_trend"]:
            return False
        if c.require_h4_agreement and int(row.get("h4_trend", 0)) <= 0:
            return False
        if abs(row["dist_fast_atr"]) > c.max_entry_distance_atr:
            return False
        if not (c.min_atr_pct <= row["atr_pct"] <= c.max_atr_pct):
            return False
        if c.require_body:
            body = row["close"] - row["open"]
            if body < c.min_body_atr * row["atr"]:
                return False
        return True

    def _short_ok(self, row: pd.Series, prev: pd.Series) -> bool:
        c = self.cfg
        if not c.allow_short:
            return False
        if not bool(row.get("cross_down", False)):
            return False
        if not (c.rsi_os < row["rsi"] < c.rsi_ob and row["rsi"] < 55.0):
            return False
        if row["adx"] <= c.adx_min:
            return False
        if row["close"] >= row["ema_trend"]:
            return False
        if c.require_h4_agreement and int(row.get("h4_trend", 0)) >= 0:
            return False
        if abs(row["dist_fast_atr"]) > c.max_entry_distance_atr:
            return False
        if not (c.min_atr_pct <= row["atr_pct"] <= c.max_atr_pct):
            return False
        if c.require_body:
            body = row["open"] - row["close"]
            if body < c.min_body_atr * row["atr"]:
                return False
        return True

    # ------------------------------------------------------------------ оценка
    def warmup(self) -> int:
        return max(int(self.cfg.ema_trend), int(self.cfg.sma_slow) * 3, 60)

    def evaluate_at(self, df: pd.DataFrame, i: int) -> Optional[Signal]:
        """Сетап на баре i (сигнал по закрытию бара i)."""
        if i < 1 or i >= len(df) or i < self.warmup():
            return None
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        if not self._row_ready(row):
            return None

        direction = 0
        reasons: List[str] = []
        if self._long_ok(row, prev):
            direction = 1
            reasons.append("SMA20>SMA50, H4 вверх")
        elif self._short_ok(row, prev):
            direction = -1
            reasons.append("SMA20<SMA50, H4 вниз")
        else:
            return None

        reason = (
            f"{reasons[0]}; ADX={row['adx']:.1f}, RSI={row['rsi']:.1f}, "
            f"ATR={row['atr_pct']:.2f}%, H4trend={int(row.get('h4_trend', 0)):+d}"
        )
        features = {
            "atr_pct": float(row["atr_pct"]),
            "rsi": float(row["rsi"]),
            "adx": float(row["adx"]),
            "h4_trend": int(row.get("h4_trend", 0)),
        }
        return Signal(
            direction=direction,
            index=int(i),
            time=pd.Timestamp(row["time"]),
            price=float(row["close"]),
            atr=float(row["atr"]),
            reason=reason,
            features=features,
        )

    def evaluate_last(self, df: pd.DataFrame) -> Optional[Signal]:
        if df is None or len(df) == 0:
            return None
        return self.evaluate_at(df, len(df) - 1)

    # --------------------------------------------------------- для обучения
    def candidates(self, df: pd.DataFrame) -> List[Tuple[int, int]]:
        """Все бары-кандидаты (i, direction) для разметки обучающей выборки.

        Фильтры те же, что и в торговле, но без проверки «это последний бар»
        и без учёта занятых слотов/лимитов.
        """
        if df is None or len(df) == 0:
            return []
        missing = [column for column in _REQUIRED_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"Нет колонок для стратегии: {missing}")

        result: List[Tuple[int, int]] = []
        start = max(1, self.warmup())
        for i in range(start, len(df) - 2):
            row = df.iloc[i]
            prev = df.iloc[i - 1]
            if not bool(row.get("cross_up", False)) and not bool(row.get("cross_down", False)):
                continue
            if not self._row_ready(row):
                continue
            if self._long_ok(row, prev):
                result.append((i, 1))
            elif self._short_ok(row, prev):
                result.append((i, -1))
        return result
