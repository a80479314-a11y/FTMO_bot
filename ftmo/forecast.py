"""Вероятностная модель для гейта входов.

Модуль не предсказывает будущую цену и не "угадывает" рынок. Он оценивает
**калиброванную вероятность** того, что после сигнала цена достигнет take-profit
раньше stop-loss (разметка triple barrier). Полученная вероятность умножается на
R-множитель TP и сравнивается с издержками, поэтому решение принимается не по
"магии", а по ожидаемой доходности в R.

Состав:
* :func:`features_from_row` — извлечение вектора признаков из строки H1;
* :func:`label_setup` — консервативная разметка "TP раньше SL";
* :func:`build_dataset` — сборка обучающей выборки из кандидатов входа;
* :class:`ForecastModel` — логистическая регрессия (IRLS/Newton, L2);
* :func:`metrics`, :func:`expected_r`, :func:`optimize_threshold` — оценка;
* :func:`walk_forward`, :func:`walk_forward_summary` — walk-forward валидация.

Зависимости — только numpy и pandas. Глобальных сайд-эффектов и печати в
библиотеке нет; все вычисления детерминированы (кроме отметки времени обучения).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    TypedDict,
    Union,
)

import numpy as np
import pandas as pd

# Порядок признаков зафиксирован: его нельзя менять без смены схемы модели.
FEATURES: List[str] = [
    "ret_1",
    "ret_3",
    "ret_5",
    "atr_pct",
    "rsi",
    "adx",
    "di_diff",
    "macd_hist_atr",
    "bb_width",
    "stoch_k",
    "slope_atr",
    "dist_fast_atr",
    "dist_slow_atr",
    "dist_ema_atr",
    "h4_trend",
    "h4_dist_ema_atr",
    "h4_slope_atr",
    "h4_rsi",
    "h4_adx",
    "hour_sin",
    "hour_cos",
    "dow",
]

# Первые 19 признаков берутся из колонок DataFrame, последние 3 считаются из time.
_ROW_FEATURES: Tuple[str, ...] = tuple(FEATURES[:-3])
_N_FEATURES: int = len(FEATURES)
_SCHEMA_VERSION: int = 1
# Сила L2-регуляризации. Признаки стандартизированы, поэтому lambda=1.0
# достаточно, чтобы веса оставались умеренными даже на разделимых выборках.
_L2_LAMBDA: float = 1.0
_EPS: float = 1e-12

# Колонки, без которых нельзя ни посчитать признаки, ни разметить сетап.
_REQUIRED_COLUMNS: Tuple[str, ...] = (
    "time",
    "open",
    "high",
    "low",
    "close",
    *FEATURES,
    "atr",
)

PathLike = Union[str, os.PathLike]


class ForecastConfig(Protocol):
    """Минимальный интерфейс конфигурации, нужный этому модулю.

    Структурно ему соответствует :class:`ftmo.config.BotConfig`, но жёсткой
    зависимости от config.py нет — подойдёт любой объект с этими полями.
    """

    sl_atr_mult: float
    tp_atr_mult: float
    forecast_horizon_bars: int
    ema_trend: int


class MetricsDict(TypedDict):
    """Метрики бинарной вероятностной модели."""

    auc: float
    accuracy: float
    brier: float
    logloss: float
    n: int
    base_rate: float


class ThresholdResult(TypedDict):
    """Результат подбора порога вероятности."""

    threshold: float
    n_trades: int
    win_rate: float
    expectancy_r: float
    total_r: float


@dataclass
class Dataset:
    """Обучающая/валидационная выборка сигналов.

    Attributes:
        X: матрица признаков ``(n, len(FEATURES))``, float64.
        y: метки 0/1 (1 — TP достигнут раньше SL).
        directions: направление сетапа, +1/-1.
        positions: позиции бара-сигнала в исходном h1 DataFrame.
        times: время сервера для каждого сигнала.
        feature_names: порядок колонок ``X``.
        extras: служебные данные (``skipped``, ``tp_r``, ``horizon_bars``...).
    """

    X: np.ndarray
    y: np.ndarray
    directions: np.ndarray
    positions: np.ndarray
    times: List[pd.Timestamp]
    feature_names: List[str] = field(default_factory=lambda: list(FEATURES))
    extras: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.int64)
        self.directions = np.asarray(self.directions, dtype=np.int64)
        self.positions = np.asarray(self.positions, dtype=np.int64)
        self.times = [pd.Timestamp(t) for t in self.times]
        self.feature_names = list(self.feature_names)
        self.extras = dict(self.extras)
        sizes = {
            len(self.X),
            len(self.y),
            len(self.directions),
            len(self.positions),
            len(self.times),
        }
        if len(sizes) != 1:
            raise ValueError(
                "Несогласованная длина полей Dataset: "
                f"X={len(self.X)}, y={len(self.y)}, directions={len(self.directions)}, "
                f"positions={len(self.positions)}, times={len(self.times)}"
            )


# --------------------------------------------------------------------------- utils
def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Численно устойчивая логистическая функция."""
    z = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _mean_finite(values: Iterable[Any]) -> float:
    """Среднее по конечным значениям; ``nan``, если конечных нет."""
    prepared: List[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            prepared.append(number)
    if not prepared:
        return float("nan")
    return float(np.mean(np.asarray(prepared, dtype=np.float64)))


def _json_safe(value: Any) -> Any:
    """Приводит значение к JSON-совместимому виду (nan/inf -> None)."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


# ------------------------------------------------------------------------ features
def features_from_row(row: pd.Series) -> Optional[np.ndarray]:
    """Собирает вектор признаков из строки h1 DataFrame.

    Значения rsi/adx/atr_pct и остальные НЕ нормируются — стандартизация
    выполняется внутри модели по обучающей выборке.

    Args:
        row: строка с гарантированными колонками контракта, включая ``time``.

    Returns:
        ``np.ndarray`` длины ``len(FEATURES)`` или ``None``, если хотя бы одно
        значение отсутствует/нечисловое/NaN/inf.
    """
    values: List[float] = []
    for name in _ROW_FEATURES:
        try:
            number = float(row[name])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        values.append(number)

    try:
        timestamp = pd.Timestamp(row["time"])
    except (KeyError, TypeError, ValueError):
        return None
    if pd.isna(timestamp):
        return None

    # Час сервера (naive) и день недели: циклические координаты времени.
    hour = float(timestamp.hour)
    angle = 2.0 * math.pi * hour / 24.0
    values.append(math.sin(angle))
    values.append(math.cos(angle))
    values.append(float(timestamp.weekday()) / 4.0)

    if len(values) != _N_FEATURES:
        return None
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        return None
    return array


# -------------------------------------------------------------------------- labels
def _label_from_arrays(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    atr: np.ndarray,
    i: int,
    direction: int,
    sl_mult: float,
    tp_mult: float,
    horizon: int,
) -> Optional[int]:
    """Внутренняя разметка по numpy-массивам (без pandas-оверхеда)."""
    n = int(opens.size)
    if horizon < 1 or i < 0 or i + 1 >= n or i + horizon >= n:
        return None

    atr_i = float(atr[i])
    entry = float(opens[i + 1])
    if not (math.isfinite(atr_i) and atr_i > 0.0 and math.isfinite(entry)):
        return None

    stop = entry - direction * sl_mult * atr_i
    take = entry + direction * tp_mult * atr_i
    if not (math.isfinite(stop) and math.isfinite(take)):
        return None

    for j in range(i + 1, i + horizon + 1):
        high = float(highs[j])
        low = float(lows[j])
        if not (math.isfinite(high) and math.isfinite(low)):
            return None
        # Внутри бара SL проверяем ПЕРВЫМ: консервативная оценка.
        if direction > 0:
            if low <= stop:
                return 0
            if high >= take:
                return 1
        else:
            if high >= stop:
                return 0
            if low <= take:
                return 1
    return 0  # таймаут горизонта — считаем неудачей


def label_setup(
    df: pd.DataFrame,
    i: int,
    direction: int,
    cfg: ForecastConfig,
) -> Optional[int]:
    """Размечает один сетап методом triple barrier.

    Вход — по ``open`` бара ``i + 1`` (сигнал получен по закрытому бару ``i``).
    SL = ``entry - direction * sl_atr_mult * atr[i]``,
    TP = ``entry + direction * tp_atr_mult * atr[i]``. Проверяются бары
    ``i+1 .. i+forecast_horizon_bars``; внутри бара SL имеет приоритет.

    Returns:
        1 — TP достигнут раньше SL; 0 — SL или таймаут; ``None`` — мало данных,
        невалидный ATR/цена или направление.
    """
    try:
        position = int(i)
        side = int(direction)
    except (TypeError, ValueError):
        return None
    if side not in (-1, 1):
        raise ValueError(f"direction должен быть +1 или -1, получено {direction!r}")

    sl_mult = float(cfg.sl_atr_mult)
    tp_mult = float(cfg.tp_atr_mult)
    horizon = int(cfg.forecast_horizon_bars)
    if not (math.isfinite(sl_mult) and sl_mult > 0.0):
        raise ValueError("cfg.sl_atr_mult должен быть конечным и > 0")
    if not (math.isfinite(tp_mult) and tp_mult > 0.0):
        raise ValueError("cfg.tp_atr_mult должен быть конечным и > 0")

    if position < 0 or position >= len(df):
        return None
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    atr = df["atr"].to_numpy(dtype=np.float64)
    return _label_from_arrays(
        opens, highs, lows, atr, position, side, sl_mult, tp_mult, horizon
    )


# ------------------------------------------------------------------------- dataset
def _empty_dataset(extras: Dict[str, Any]) -> Dataset:
    """Пустая выборка с правильной формой X."""
    return Dataset(
        X=np.empty((0, _N_FEATURES), dtype=np.float64),
        y=np.empty(0, dtype=np.int64),
        directions=np.empty(0, dtype=np.int64),
        positions=np.empty(0, dtype=np.int64),
        times=[],
        feature_names=list(FEATURES),
        extras=extras,
    )


def build_dataset(
    df: pd.DataFrame,
    candidates: Iterable[Tuple[int, int]],
    cfg: ForecastConfig,
) -> Dataset:
    """Собирает выборку из кандидатов входа.

    Отбрасываются кандидаты: ``i < warmup`` (``warmup = max(200, ema_trend)``),
    ``i + 1 + horizon >= len(df)``, с NaN/inf в признаках и с ``None``-меткой.
    Кандидаты сортируются по позиции бара, чтобы порядок был хронологическим
    (это важно для walk-forward). Дубликаты не удаляются.

    Args:
        df: h1 DataFrame с индикаторами и H4-колонками.
        candidates: iterable пар ``(i, direction)``.
        cfg: конфигурация с ``sl_atr_mult``/``tp_atr_mult``/``forecast_horizon_bars``.

    Returns:
        :class:`Dataset`; ``extras`` содержит ``skipped``, ``tp_r``,
        ``horizon_bars``, ``warmup`` и др.
    """
    horizon = int(cfg.forecast_horizon_bars)
    warmup = max(200, int(cfg.ema_trend))
    tp_r = float(cfg.tp_atr_mult) / float(cfg.sl_atr_mult) if cfg.sl_atr_mult else 0.0
    extras: Dict[str, Any] = {
        "skipped": 0,
        "tp_r": float(tp_r),
        "horizon_bars": horizon,
        "warmup": warmup,
        "cost_r": 0.0,
        "symbol": str(getattr(cfg, "symbol", "") or ""),
        "timeframe": str(getattr(cfg, "timeframe_entry", "H1") or "H1"),
    }
    if df is None or len(df) == 0:
        return _empty_dataset(extras)

    missing = [column for column in _REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"В DataFrame отсутствуют колонки: {', '.join(missing)}")

    n = len(df)
    parsed: List[Tuple[int, int]] = []
    skipped = 0
    for candidate in candidates:
        try:
            position = int(candidate[0])
            side = int(candidate[1])
        except (TypeError, ValueError, IndexError):
            skipped += 1
            continue
        if side not in (-1, 1):
            skipped += 1
            continue
        parsed.append((position, side))
    parsed.sort(key=lambda item: item[0])

    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    atr = df["atr"].to_numpy(dtype=np.float64)
    sl_mult = float(cfg.sl_atr_mult)
    tp_mult = float(cfg.tp_atr_mult)
    if not (math.isfinite(sl_mult) and sl_mult > 0.0):
        raise ValueError("cfg.sl_atr_mult должен быть конечным и > 0")
    if not (math.isfinite(tp_mult) and tp_mult > 0.0):
        raise ValueError("cfg.tp_atr_mult должен быть конечным и > 0")

    rows: List[np.ndarray] = []
    labels: List[int] = []
    directions: List[int] = []
    positions: List[int] = []
    times: List[pd.Timestamp] = []

    for position, side in parsed:
        if position < warmup or position >= n or position + 1 + horizon >= n:
            skipped += 1
            continue
        features = features_from_row(df.iloc[position])
        if features is None:
            skipped += 1
            continue
        label = _label_from_arrays(
            opens, highs, lows, atr, position, side, sl_mult, tp_mult, horizon
        )
        if label is None:
            skipped += 1
            continue
        rows.append(features)
        labels.append(int(label))
        directions.append(side)
        positions.append(position)
        times.append(pd.Timestamp(df["time"].iloc[position]))

    extras["skipped"] = int(skipped)
    extras["candidates"] = int(len(parsed))
    if not rows:
        return _empty_dataset(extras)

    return Dataset(
        X=np.vstack(rows).astype(np.float64, copy=False),
        y=np.asarray(labels, dtype=np.int64),
        directions=np.asarray(directions, dtype=np.int64),
        positions=np.asarray(positions, dtype=np.int64),
        times=times,
        feature_names=list(FEATURES),
        extras=extras,
    )


# --------------------------------------------------------------------------- model
class ForecastModel:
    """Логистическая регрессия с L2, обучаемая IRLS/Ньютоном.

    Модель хранит стандартизацию (``mean``/``std``), веса (``coef``), свободный
    член (``intercept``), рабочий порог (``threshold``) и метаданные (``meta``).
    Предсказания — калиброванная вероятность успеха сетапа, а не прогноз цены.
    """

    def __init__(self) -> None:
        self.mean: np.ndarray = np.zeros(_N_FEATURES, dtype=np.float64)
        self.std: np.ndarray = np.ones(_N_FEATURES, dtype=np.float64)
        self.coef: np.ndarray = np.zeros(_N_FEATURES, dtype=np.float64)
        self.intercept: float = 0.0
        self.threshold: float = 0.5
        self.meta: Dict[str, Any] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, dataset: Dataset) -> "ForecastModel":
        """Обучает модель на выборке.

        Используется penalized log-likelihood (L2 на весах, свободный член без
        штрафа), IRLS с шагом Ньютона и backtracking-линеаризацией. Максимум
        50 итераций, детерминированно. Порог подбирается на train через
        :func:`optimize_threshold`; при недостатке сделок остаётся 0.5.
        """
        X = np.asarray(dataset.X, dtype=np.float64)
        y = np.asarray(dataset.y, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X должен быть двумерным, получено измерений: {X.ndim}")
        if list(dataset.feature_names) != FEATURES:
            raise ValueError(
                "Датасет собран не на том наборе/порядке признаков: "
                f"ожидалось {FEATURES}"
            )
        if X.shape[1] != _N_FEATURES:
            raise ValueError(
                f"Ожидалось {_N_FEATURES} признаков, получено {X.shape[1]}"
            )
        n_samples = X.shape[0]
        if n_samples == 0 or y.size == 0:
            raise ValueError("Нельзя обучить модель на пустой выборке")
        if y.size != n_samples:
            raise ValueError("X и y имеют разную длину")
        if not np.all(np.isfinite(X)):
            raise ValueError("В X есть NaN/inf: отфильтруйте признаки до обучения")
        if not np.all(np.isin(y, (0.0, 1.0))):
            raise ValueError("y должен содержать только 0/1")

        # Стандартизация по train; нулевой разброс заменяем на 1.
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        std = np.where(np.isfinite(std) & (std > _EPS), std, 1.0)
        self.std = std.astype(np.float64, copy=False)
        Z = (X - self.mean) / self.std

        augmented = np.empty((n_samples, _N_FEATURES + 1), dtype=np.float64)
        augmented[:, 0] = 1.0
        augmented[:, 1:] = Z

        lam = _L2_LAMBDA
        weights = np.zeros(_N_FEATURES + 1, dtype=np.float64)

        def loss(candidate: np.ndarray) -> float:
            p = _sigmoid(augmented @ candidate)
            data_term = -np.sum(
                y * np.log(np.clip(p, _EPS, 1.0))
                + (1.0 - y) * np.log(np.clip(1.0 - p, _EPS, 1.0))
            )
            penalty = 0.5 * lam * float(np.dot(candidate[1:], candidate[1:]))
            return float(data_term + penalty)

        current_loss = loss(weights)
        for _ in range(50):
            p = _sigmoid(augmented @ weights)
            gradient = augmented.T @ (p - y)
            gradient[1:] += lam * weights[1:]
            if np.max(np.abs(gradient)) < 1e-9:
                break

            probability = np.clip(p * (1.0 - p), 1e-12, None)
            hessian = augmented.T @ (augmented * probability[:, None])
            hessian[1:, 1:] += lam * np.eye(_N_FEATURES)
            hessian[0, 0] += 1e-8
            hessian[1:, 1:] += 1e-10 * np.eye(_N_FEATURES)
            try:
                delta = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
            if not np.all(np.isfinite(delta)):
                break
            if abs(float(np.dot(gradient, delta))) < 1e-10:
                break

            # Backtracking: шаг только если penalized loss не вырос.
            step = 1.0
            candidate = weights - step * delta
            for _ in range(30):
                if np.all(np.isfinite(candidate)):
                    candidate_loss = loss(candidate)
                    if candidate_loss <= current_loss + 1e-12:
                        break
                step *= 0.5
                candidate = weights - step * delta
            else:
                break
            weights = candidate
            current_loss = candidate_loss
            if np.max(np.abs(step * delta)) < 1e-8:
                break

        self.coef = np.asarray(weights[1:], dtype=np.float64)
        self.intercept = float(weights[0])

        extras = dataset.extras
        tp_r = float(extras.get("tp_r", 0.0) or 0.0)
        cost_r = float(extras.get("cost_r", 0.0) or 0.0)
        train_probability = self.predict_proba(X)
        train_metrics = metrics(dataset.y, train_probability)
        best = optimize_threshold(
            dataset.y,
            train_probability,
            tp_r if tp_r > 0.0 else 1.0,
            cost_r=cost_r,
        )
        self.threshold = float(best["threshold"])

        self.meta = {
            "symbol": str(extras.get("symbol") or self.meta.get("symbol") or ""),
            "timeframe": str(
                extras.get("timeframe") or self.meta.get("timeframe") or "H1"
            ),
            "features": list(FEATURES),
            "tp_r": float(tp_r),
            "horizon_bars": int(extras.get("horizon_bars", 0) or 0),
            "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "samples": int(n_samples),
            "cost_r": float(cost_r),
            "metrics": train_metrics,
            "walk_forward": self.meta.get("walk_forward", {}),
        }
        return self

    # ------------------------------------------------------------- inference
    def predict_proba(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        """Возвращает вероятности успеха, клипнутые в [0.001, 0.999]."""
        array = np.asarray(X, dtype=np.float64)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2:
            raise ValueError(f"X должен быть 1D/2D, получено измерений: {array.ndim}")
        if array.shape[1] != self.coef.size:
            raise ValueError(
                f"Ожидалось {self.coef.size} признаков, получено {array.shape[1]}"
            )
        if array.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if not np.all(np.isfinite(array)):
            raise ValueError("В X есть NaN/inf — предсказание невозможно")
        z = self.intercept + ((array - self.mean) / self.std) @ self.coef
        probability = _sigmoid(z)
        return np.clip(probability, 0.001, 0.999)

    def predict_row(self, x1d: Sequence[float]) -> float:
        """Вероятность для одного вектора признаков."""
        array = np.asarray(x1d, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"Ожидался одномерный вектор, получено {array.ndim}D")
        if array.size != self.coef.size:
            raise ValueError(
                f"Ожидалось {self.coef.size} признаков, получено {array.size}"
            )
        return float(self.predict_proba(array.reshape(1, -1))[0])

    def is_compatible(self, features: List[str]) -> bool:
        """Совпадает ли набор/порядок признаков с обученной моделью."""
        try:
            return list(features) == FEATURES
        except TypeError:
            return False

    # ---------------------------------------------------------- serialization
    def to_dict(self) -> Dict[str, Any]:
        """Полное представление модели для JSON (схема 1)."""
        meta = self.meta or {}
        return {
            "schema": _SCHEMA_VERSION,
            "symbol": str(meta.get("symbol") or ""),
            "timeframe": str(meta.get("timeframe") or "H1"),
            "features": list(FEATURES),
            "mean": [float(value) for value in self.mean],
            "std": [float(value) for value in self.std],
            "coef": [float(value) for value in self.coef],
            "intercept": float(self.intercept),
            "threshold": float(self.threshold),
            "tp_r": float(meta.get("tp_r", 0.0) or 0.0),
            "horizon_bars": int(meta.get("horizon_bars", 0) or 0),
            "trained_at": str(meta.get("trained_at") or ""),
            "samples": int(meta.get("samples", 0) or 0),
            "metrics": _json_safe(meta.get("metrics", {})),
            "walk_forward": _json_safe(meta.get("walk_forward", {})),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ForecastModel":
        """Восстанавливает модель из dict, проверяя схему и признаки.

        Raises:
            ValueError: схема не поддерживается, набор/порядок признаков не
                совпадает, векторы битые или содержат NaN/inf.
        """
        if not isinstance(data, dict):
            raise ValueError("Ожидался dict с моделью, получено " f"{type(data).__name__}")
        if "schema" not in data:
            raise ValueError("В модели отсутствует поле 'schema'")
        schema = data.get("schema")
        if schema != _SCHEMA_VERSION:
            raise ValueError(
                f"Неподдерживаемая схема модели: {schema!r} (ожидается {_SCHEMA_VERSION})"
            )

        raw_features = data.get("features")
        if not isinstance(raw_features, (list, tuple)):
            raise ValueError("Поле 'features' должно быть списком")
        features = [str(name) for name in raw_features]
        if features != FEATURES:
            missing = [name for name in FEATURES if name not in features]
            extra = [name for name in features if name not in FEATURES]
            if missing or extra:
                raise ValueError(
                    "Несовместимый набор признаков модели: "
                    f"пропущены {missing}, лишние {extra}"
                )
            raise ValueError(
                "Порядок признаков модели не совпадает с FEATURES: "
                f"получено {features}"
            )

        def vector(name: str) -> np.ndarray:
            raw = data.get(name)
            if raw is None:
                raise ValueError(f"В модели отсутствует поле '{name}'")
            try:
                array = np.asarray(raw, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Поле '{name}' не является числовым вектором") from exc
            if array.size != _N_FEATURES:
                raise ValueError(
                    f"Поле '{name}' должно иметь длину {_N_FEATURES}, получено {array.size}"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"Поле '{name}' содержит NaN/inf")
            return array

        mean = vector("mean")
        std = vector("std")
        coef = vector("coef")
        if np.any(std <= 0.0):
            raise ValueError("Поле 'std' должно содержать только положительные значения")

        try:
            intercept = float(data["intercept"])
            threshold = float(data.get("threshold", 0.5))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Поля 'intercept'/'threshold' должны быть числами") from exc
        if not math.isfinite(intercept):
            raise ValueError("Поле 'intercept' содержит NaN/inf")
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("Поле 'threshold' должно быть в диапазоне [0, 1]")

        metrics_data = data.get("metrics") or {}
        walk_forward_data = data.get("walk_forward") or {}
        if not isinstance(metrics_data, dict):
            raise ValueError("Поле 'metrics' должно быть объектом")
        if not isinstance(walk_forward_data, (dict, list)):
            raise ValueError("Поле 'walk_forward' должно быть объектом или списком")

        try:
            samples = int(data.get("samples", 0) or 0)
            horizon_bars = int(data.get("horizon_bars", 0) or 0)
            tp_r = float(data.get("tp_r", 0.0) or 0.0)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Поля 'samples'/'horizon_bars'/'tp_r' должны быть числами"
            ) from exc

        model = cls()
        model.mean = mean
        model.std = std
        model.coef = coef
        model.intercept = intercept
        model.threshold = threshold
        model.meta = {
            "symbol": str(data.get("symbol") or ""),
            "timeframe": str(data.get("timeframe") or "H1"),
            "features": list(FEATURES),
            "tp_r": tp_r,
            "horizon_bars": horizon_bars,
            "trained_at": str(data.get("trained_at") or ""),
            "samples": samples,
            "metrics": dict(metrics_data),
            "walk_forward": walk_forward_data,
        }
        return model

    def save(self, path: PathLike) -> None:
        """Сохраняет модель в JSON (UTF-8)."""
        target = os.fspath(path)
        directory = os.path.dirname(os.path.abspath(target))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(
                self.to_dict(),
                handle,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            handle.write("\n")

    @classmethod
    def load(cls, path: PathLike) -> "ForecastModel":
        """Загружает модель из JSON; несовместимый файл даёт ValueError."""
        target = os.fspath(path)
        try:
            with open(target, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Файл модели '{target}' содержит некорректный JSON") from exc
        return cls.from_dict(data)


# ------------------------------------------------------------------------- metrics
def metrics(y: Sequence[int], p: Sequence[float]) -> MetricsDict:
    """Считает AUC (ранговый Манн—Уитни), accuracy, Brier, logloss.

    Args:
        y: истинные метки 0/1.
        p: вероятности в [0, 1].

    Returns:
        Словарь с ключами ``auc``, ``accuracy``, ``brier``, ``logloss``,
        ``n``, ``base_rate``. При одном классе AUC = ``nan``.
    """
    y_array = np.asarray(y, dtype=np.float64).reshape(-1)
    p_array = np.asarray(p, dtype=np.float64).reshape(-1)
    if y_array.size != p_array.size:
        raise ValueError(
            f"Длины y и p не совпадают: {y_array.size} != {p_array.size}"
        )
    n = int(y_array.size)
    if n == 0:
        return MetricsDict(
            auc=float("nan"),
            accuracy=float("nan"),
            brier=float("nan"),
            logloss=float("nan"),
            n=0,
            base_rate=float("nan"),
        )
    if not np.all(np.isfinite(p_array)):
        raise ValueError("В p есть NaN/inf")
    if not np.all(np.isin(y_array, (0.0, 1.0))):
        raise ValueError("y должен содержать только 0/1")

    positives = int(np.sum(y_array == 1.0))
    negatives = n - positives
    base_rate = positives / n

    # Ранговый AUC с корректной обработкой равных вероятностей.
    order = np.argsort(p_array, kind="mergesort")
    sorted_p = p_array[order]
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_p[end] == sorted_p[start]:
            end += 1
        average_rank = 0.5 * (start + 1 + end)  # средний ранг 1..n
        ranks[order[start:end]] = average_rank
        start = end

    if positives == 0 or negatives == 0:
        auc = float("nan")
    else:
        rank_sum = float(np.sum(ranks[y_array == 1.0]))
        auc = (rank_sum - positives * (positives + 1) / 2.0) / (
            positives * negatives
        )
        auc = float(min(1.0, max(0.0, auc)))

    clipped = np.clip(p_array, _EPS, 1.0 - _EPS)
    accuracy = float(np.mean((clipped >= 0.5) == (y_array == 1.0)))
    brier = float(np.mean((clipped - y_array) ** 2))
    logloss = float(
        -np.mean(
            y_array * np.log(clipped) + (1.0 - y_array) * np.log(1.0 - clipped)
        )
    )
    return MetricsDict(
        auc=auc,
        accuracy=accuracy,
        brier=brier,
        logloss=logloss,
        n=n,
        base_rate=float(base_rate),
    )


def expected_r(p: float, tp_r: float, cost_r: float = 0.0) -> float:
    """Ожидание сделки в R: ``p * tp_r - (1 - p) - cost_r``."""
    probability = float(p)
    take_profit_r = float(tp_r)
    costs = float(cost_r)
    return float(probability * take_profit_r - (1.0 - probability) - costs)


def optimize_threshold(
    y: Sequence[int],
    p: Sequence[float],
    tp_r: float,
    cost_r: float = 0.0,
    min_trades: int = 30,
) -> ThresholdResult:
    """Подбирает порог вероятности по максимуму expected_r.

    Перебираются пороги 0.40..0.80 с шагом 0.01. Выбирается порог с максимальным
    ``expectancy_r`` среди тех, где число сделок >= ``min_trades`` (при равенстве
    выигрывает более низкий порог). Если ни один порог не проходит условие —
    возвращается порог 0.5 и ``n_trades=0``.
    """
    y_array = np.asarray(y, dtype=np.float64).reshape(-1)
    p_array = np.asarray(p, dtype=np.float64).reshape(-1)
    if y_array.size != p_array.size:
        raise ValueError(
            f"Длины y и p не совпадают: {y_array.size} != {p_array.size}"
        )
    if not np.all(np.isfinite(p_array)):
        raise ValueError("В p есть NaN/inf")
    if not np.all(np.isin(y_array, (0.0, 1.0))):
        raise ValueError("y должен содержать только 0/1")
    if not math.isfinite(float(tp_r)) or float(tp_r) < 0.0:
        raise ValueError("tp_r должен быть конечным и >= 0")
    if not math.isfinite(float(cost_r)):
        raise ValueError("cost_r должен быть конечным")
    required_trades = max(1, int(min_trades))

    thresholds = [round(0.40 + 0.01 * step, 2) for step in range(41)]
    best: Optional[ThresholdResult] = None
    for threshold in thresholds:
        selected = p_array >= threshold
        n_trades = int(np.sum(selected))
        if n_trades < required_trades or n_trades == 0:
            continue
        wins = y_array[selected]
        win_rate = float(np.mean(wins))
        total_r = float(
            np.sum(wins * float(tp_r) - (1.0 - wins)) - float(cost_r) * n_trades
        )
        expectancy = total_r / n_trades
        if best is None or expectancy > best["expectancy_r"] + 1e-12:
            best = ThresholdResult(
                threshold=float(threshold),
                n_trades=n_trades,
                win_rate=win_rate,
                expectancy_r=float(expectancy),
                total_r=total_r,
            )

    if best is None:
        return ThresholdResult(
            threshold=0.5,
            n_trades=0,
            win_rate=0.0,
            expectancy_r=0.0,
            total_r=0.0,
        )
    return best


# ------------------------------------------------------------------- walk-forward
def _slice_dataset(dataset: Dataset, selection: slice) -> Dataset:
    """Срез Dataset с сохранением метаданных."""
    return Dataset(
        X=dataset.X[selection],
        y=dataset.y[selection],
        directions=dataset.directions[selection],
        positions=dataset.positions[selection],
        times=dataset.times[selection],
        feature_names=list(dataset.feature_names),
        extras=dict(dataset.extras),
    )


def walk_forward(
    dataset: Dataset,
    cfg: ForecastConfig,
    folds: int = 4,
) -> List[Dict[str, Any]]:
    """Walk-forward валидация с расширяющимся окном обучения.

    Первый train — первые ``1/folds`` выборки, дальше окно растёт на ``1/folds``;
    test — следующий непересекающийся блок. При ``folds=4`` получается 3
    OOS-фолда: последний блок нужен как тест, а не как обучение. Test никогда не
    попадает в train.

    Returns:
        Список словарей с ``fold``, ``n_train``, ``n_test``, ``auc``,
        ``accuracy``, ``brier``, ``logloss``, ``threshold`` и метриками порога
        (``n_trades``, ``win_rate``, ``expectancy_r``, ``total_r``). Для
        :func:`walk_forward_summary` дополнительно сохраняются OOS ``y``/``prob``
        и ``tp_r``/``cost_r``.
    """
    n = int(len(dataset.y))
    if n < 2:
        return []
    n_folds = max(2, int(folds))
    effective_folds = min(n_folds, n)
    block = max(1, n // effective_folds)
    results: List[Dict[str, Any]] = []

    for fold_index in range(1, effective_folds):
        train_end = fold_index * block
        test_end = n if fold_index == effective_folds - 1 else (fold_index + 1) * block
        if train_end < 1 or test_end <= train_end or train_end >= n:
            continue
        train = _slice_dataset(dataset, slice(0, train_end))
        test = _slice_dataset(dataset, slice(train_end, test_end))

        model = ForecastModel()
        model.fit(train)
        probability = model.predict_proba(test.X)
        fold_metrics = metrics(test.y, probability)

        tp_r = float(dataset.extras.get("tp_r", 0.0) or 0.0)
        cost_r = float(dataset.extras.get("cost_r", 0.0) or 0.0)
        effective_tp_r = tp_r if tp_r > 0.0 else 1.0
        min_trades = min(30, max(1, int(test.y.size) // 10))
        best = optimize_threshold(
            test.y,
            probability,
            effective_tp_r,
            cost_r=cost_r,
            min_trades=min_trades,
        )
        if best["n_trades"] == 0 and min_trades > 1:
            min_trades = 1
            best = optimize_threshold(
                test.y,
                probability,
                effective_tp_r,
                cost_r=cost_r,
                min_trades=1,
            )

        result: Dict[str, Any] = {
            "fold": int(fold_index),
            "n_train": int(train.y.size),
            "n_test": int(test.y.size),
            "auc": float(fold_metrics["auc"]),
            "accuracy": float(fold_metrics["accuracy"]),
            "brier": float(fold_metrics["brier"]),
            "logloss": float(fold_metrics["logloss"]),
            "base_rate": float(fold_metrics["base_rate"]),
            "threshold": float(best["threshold"]),
            "n_trades": int(best["n_trades"]),
            "win_rate": float(best["win_rate"]),
            "expectancy_r": float(best["expectancy_r"]),
            "total_r": float(best["total_r"]),
            "best": dict(best),
            "tp_r": float(effective_tp_r),
            "cost_r": float(cost_r),
            "min_trades": int(min_trades),
            "train_threshold": float(model.threshold),
            "y": [int(value) for value in test.y],
            "prob": [float(value) for value in probability],
        }
        results.append(result)
    return results


def walk_forward_summary(
    folds_metrics: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Усредняет walk-forward метрики и выбирает общий OOS-порог.

    AUC/accuracy/Brier усредняются по фолдам (NaN игнорируются). Порог
    выбирается заново по объединённым OOS-предсказаниям (если фолды их содержат)
    через :func:`optimize_threshold`; иначе используется средневзвешенное по
    числу сделок значение. ``total_oos_trades`` — число OOS-сделок на выбранном
    пороге.
    """
    folds = list(folds_metrics)
    if not folds:
        return {
            "auc": float("nan"),
            "accuracy": float("nan"),
            "brier": float("nan"),
            "threshold": 0.5,
            "total_oos_trades": 0,
            "expectancy_r": 0.0,
            "win_rate": 0.0,
            "n_oos": 0,
            "folds": 0,
        }

    auc = _mean_finite(fold.get("auc") for fold in folds)
    accuracy = _mean_finite(fold.get("accuracy") for fold in folds)
    brier = _mean_finite(fold.get("brier") for fold in folds)
    logloss = _mean_finite(fold.get("logloss") for fold in folds)

    pooled_y: List[np.ndarray] = []
    pooled_p: List[np.ndarray] = []
    for fold in folds:
        raw_y = fold.get("y")
        raw_p = fold.get("prob", fold.get("p"))
        if raw_y is None or raw_p is None:
            continue
        y_array = np.asarray(raw_y, dtype=np.float64).reshape(-1)
        p_array = np.asarray(raw_p, dtype=np.float64).reshape(-1)
        if y_array.size and y_array.size == p_array.size:
            pooled_y.append(y_array)
            pooled_p.append(p_array)

    tp_r = float(folds[0].get("tp_r", 1.0) or 1.0)
    cost_r = float(folds[0].get("cost_r", 0.0) or 0.0)
    threshold = 0.5
    n_trades = 0
    win_rate = 0.0
    expectancy = 0.0

    if pooled_y:
        all_y = np.concatenate(pooled_y)
        all_p = np.concatenate(pooled_p)
        min_trades = min(30, max(1, int(all_y.size) // 10))
        best = optimize_threshold(
            all_y,
            all_p,
            tp_r,
            cost_r=cost_r,
            min_trades=min_trades,
        )
        if best["n_trades"] == 0 and min_trades > 1:
            best = optimize_threshold(
                all_y, all_p, tp_r, cost_r=cost_r, min_trades=1
            )
        threshold = float(best["threshold"])
        n_trades = int(best["n_trades"])
        win_rate = float(best["win_rate"])
        expectancy = float(best["expectancy_r"])
    else:
        # Фолды без предсказаний: взвешиваем порог и expectancy по сделкам.
        weights = np.asarray(
            [max(0, int(fold.get("n_trades", 0) or 0)) for fold in folds],
            dtype=np.float64,
        )
        thresholds = np.asarray(
            [float(fold.get("threshold", 0.5) or 0.5) for fold in folds],
            dtype=np.float64,
        )
        expectancies = np.asarray(
            [float(fold.get("expectancy_r", 0.0) or 0.0) for fold in folds],
            dtype=np.float64,
        )
        win_rates = np.asarray(
            [float(fold.get("win_rate", 0.0) or 0.0) for fold in folds],
            dtype=np.float64,
        )
        n_trades = int(np.sum(weights))
        if n_trades > 0:
            threshold = float(np.average(thresholds, weights=weights))
            expectancy = float(np.average(expectancies, weights=weights))
            win_rate = float(np.average(win_rates, weights=weights))
        else:
            threshold = float(np.mean(thresholds)) if thresholds.size else 0.5
        threshold = round(min(0.80, max(0.40, threshold)), 2)

    n_oos = int(sum(len(values) for values in pooled_y)) if pooled_y else 0
    return {
        "auc": float(auc),
        "accuracy": float(accuracy),
        "brier": float(brier),
        "logloss": float(logloss),
        "threshold": float(threshold),
        "total_oos_trades": int(n_trades),
        "expectancy_r": float(expectancy),
        "win_rate": float(win_rate),
        "n_oos": n_oos,
        "folds": len(folds),
    }
