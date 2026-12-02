"""Конфигурация бота.

Все значения можно задать тремя способами (в порядке возрастания приоритета):
1) значения по умолчанию в dataclass;
2) JSON-файл (по умолчанию ``config.json`` в рабочей папке);
3) переменные окружения ``FTMO_<ИМЯ_ПОЛЯ>`` (например ``FTMO_SYMBOL``,
   ``FTMO_DRY_RUN=1``, ``FTMO_TELEGRAM_TOKEN``).

Секреты (токен Telegram, пароль MT5) в JSON хранить не обязательно —
достаточно переменных окружения.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional, Tuple


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on", "да"}


def _as_tuple(value: Any) -> Tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(str(v) for v in value)
    return tuple(part.strip() for part in str(value).split(",") if part.strip())


@dataclass
class BotConfig:
    """Параметры бота. Денежные величины — в валюте депозита."""

    # --- инструмент и исполнение -------------------------------------------
    symbol: str = "EURUSD"
    timeframe_entry: str = "H1"          # таймфрейм входа
    timeframe_trend: str = "H4"          # таймфрейм тренда
    magic: int = 777001                   # метка "своих" позиций
    deviation_points: int = 10            # допустимое проскальзывание

    # --- риск-менеджмент ----------------------------------------------------
    risk_per_trade_pct: float = 0.5       # риск на сделку, % баланса
    max_open_positions: int = 2
    max_positions_per_direction: int = 1
    max_trades_per_day: int = 3
    max_daily_loss_pct: float = 4.5       # FTMO: 5% -> берём буфер
    max_total_loss_pct: float = 9.5       # FTMO: 10% -> берём буфер
    profit_target_pct: float = 10.0
    daily_profit_stop_pct: float = 3.0    # зафиксировать день после +3%
    commission_per_lot_roundtrip: float = 7.0
    max_spread_points: float = 20.0
    max_spread_atr_frac: float = 0.15     # спред не больше 15% ATR
    min_free_margin_pct: float = 30.0     # не открывать при меньшем запасе маржи
    cooldown_bars_after_loss: int = 1

    # --- стратегия ----------------------------------------------------------
    sma_fast: int = 20
    sma_slow: int = 50
    ema_trend: int = 200
    rsi_period: int = 14
    rsi_ob: float = 65.0
    rsi_os: float = 35.0
    adx_period: int = 14
    adx_min: float = 22.0
    atr_period: int = 14

    sl_atr_mult: float = 1.5
    tp_atr_mult: float = 2.5
    be_after_atr: float = 0.8             # перевод в БУ после 0.8 ATR
    be_buffer_atr: float = 0.1            # БУ = вход + 0.1 ATR
    trail_start_atr: float = 1.0          # трейлинг после 1.0 ATR
    trail_dist_atr: float = 1.2

    require_h4_agreement: bool = True
    require_body: bool = True
    min_body_atr: float = 0.10            # тело сигнального бара, в ATR
    min_atr_pct: float = 0.04             # отсечь мёртвый рынок
    max_atr_pct: float = 1.20             # отсечь панику
    max_entry_distance_atr: float = 1.0   # не догонять цену
    allow_long: bool = True
    allow_short: bool = True

    # --- торговые часы (время СЕРВЕРА брокера) -----------------------------
    session_start_hour: int = 8
    session_end_hour: int = 20
    avoid_friday_after_hour: int = 20
    close_before_weekend: bool = True

    # --- новости ------------------------------------------------------------
    news_enabled: bool = True
    news_blackout_minutes: int = 20
    news_currencies: Tuple[str, ...] = ("USD", "EUR")
    news_impacts: Tuple[str, ...] = ("High",)
    news_fail_open: bool = True           # календарь недоступен -> торговать
    news_url: str = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

    # --- вероятностная модель ----------------------------------------------
    use_forecaster: bool = True
    forecast_fallback_rules: bool = True  # модель не обучилась -> торговать по правилам
    min_probability: float = 0.55
    min_expectancy_r: float = 0.02
    forecast_horizon_bars: int = 12
    model_path: str = "models/forecast_model.json"
    model_min_samples: int = 150
    model_retrain_hours: int = 24
    walk_forward_folds: int = 4
    history_bars: int = 5000              # сколько H1-баров грузить для обучения

    # --- служебное ----------------------------------------------------------
    state_file: str = "ftmo_bot_state.json"
    log_dir: str = "logs"
    sleep_seconds: int = 30
    dry_run: bool = False
    close_on_exit: bool = False
    heartbeat_minutes: int = 60
    telegram_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None
    mt5_path: Optional[str] = None
    mt5_login: Optional[int] = None
    mt5_password: Optional[str] = None
    mt5_server: Optional[str] = None

    # ------------------------------------------------------------------ utils
    @property
    def tp_r(self) -> float:
        """Отношение TP/SL в R-множителях."""
        return self.tp_atr_mult / self.sl_atr_mult if self.sl_atr_mult else 0.0

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_token and self.telegram_chat_id)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        for key, value in list(data.items()):
            if isinstance(value, tuple):
                data[key] = list(value)
        return data

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------ load
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BotConfig":
        cfg = cls()
        known = {f.name for f in fields(cls)}
        for key, value in data.items():
            if key not in known:
                continue
            try:
                setattr(cfg, key, cfg._coerce(key, value))
            except (TypeError, ValueError):
                continue
        return cfg

    def _coerce(self, name: str, value: Any) -> Any:
        """Приводит значение из JSON/окружения к типу текущего поля."""
        current = getattr(self, name)
        if value is None:
            return None
        if isinstance(current, bool):
            return _as_bool(value)
        if isinstance(current, int):
            return int(float(value))
        if isinstance(current, float):
            return float(value)
        if isinstance(current, tuple):
            return _as_tuple(value)
        if isinstance(current, str):
            return str(value)
        # Поле по умолчанию None (Optional[...]) — угадываем по содержимому.
        text = str(value).strip()
        if text.lstrip("-").isdigit():
            return int(text)
        return text

    @classmethod
    def load(cls, path: Optional[str] = None, apply_env: bool = True) -> "BotConfig":
        data: Dict[str, Any] = {}
        path = path or ("config.json" if os.path.exists("config.json") else None)
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                data.update(json.load(fh))

        cfg = cls.from_dict(data)
        if apply_env:
            cfg._apply_env()
        cfg.validate()
        return cfg

    def _apply_env(self) -> None:
        for f in fields(self):
            env_key = f"FTMO_{f.name.upper()}"
            if env_key not in os.environ:
                continue
            raw = os.environ[env_key]
            try:
                setattr(self, f.name, self._coerce(f.name, raw))
            except (TypeError, ValueError):
                continue

    # -------------------------------------------------------------- validation
    def validate(self) -> None:
        problems = []
        if not self.symbol:
            problems.append("symbol не задан")
        if not 0.01 <= self.risk_per_trade_pct <= 2.0:
            problems.append("risk_per_trade_pct должен быть в диапазоне 0.01..2.0")
        if self.max_open_positions < 1:
            problems.append("max_open_positions должен быть >= 1")
        if self.max_trades_per_day < 1:
            problems.append("max_trades_per_day должен быть >= 1")
        if not 0 < self.max_daily_loss_pct < 5.0:
            problems.append("max_daily_loss_pct должен быть в (0, 5) — иначе сработает лимит FTMO")
        if not 0 < self.max_total_loss_pct < 10.0:
            problems.append("max_total_loss_pct должен быть в (0, 10)")
        if self.sl_atr_mult <= 0 or self.tp_atr_mult <= 0:
            problems.append("SL/TP множители ATR должны быть > 0")
        if self.tp_atr_mult <= self.sl_atr_mult:
            problems.append("tp_atr_mult должен быть больше sl_atr_mult")
        if not 0 <= self.session_start_hour < self.session_end_hour <= 24:
            problems.append("торговые часы заданы неверно")
        if not 0 < self.min_probability < 1:
            problems.append("min_probability должен быть в (0, 1)")
        if self.forecast_horizon_bars < 1:
            problems.append("forecast_horizon_bars должен быть >= 1")
        if problems:
            raise ValueError("Некорректная конфигурация: " + "; ".join(problems))
