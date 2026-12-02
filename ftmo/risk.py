"""Риск-менеджмент и защитные лимиты.

* :class:`LotSizer` — размер позиции от риска с учётом стоимости пункта,
  комиссии и доступной маржи (знак инструмента не важен: используется
  ``trade_tick_value``/``trade_tick_size`` брокера).
* :class:`FTMOGuard` — дневные/общие лимиты FTMO, лимит числа сделок, фиксация
  прибыли дня. Считается по equity, как это делает FTMO.
* :func:`session_status` — торговые часы по времени СЕРВЕРА и правило пятницы.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Dict, Optional, Tuple

from .broker import SymbolSpec
from .config import BotConfig


# ---------------------------------------------------------------------------
# Размер позиции
# ---------------------------------------------------------------------------
@dataclass
class LotPlan:
    ok: bool
    lot: float
    risk_money: float
    loss_per_lot: float
    commission_per_lot: float
    reason: str = ""


class LotSizer:
    def __init__(self, cfg: BotConfig):
        self.cfg = cfg

    def plan(self, balance: float, spec: SymbolSpec, stop_distance: float,
             free_margin: Optional[float] = None,
             max_margin_lot: Optional[float] = None) -> LotPlan:
        """Подбирает лот так, чтобы убыток по SL + комиссия ≈ заданному риску."""
        if stop_distance <= 0:
            return LotPlan(False, 0.0, 0.0, 0.0, 0.0, "нулевая дистанция до стопа")
        if spec.tick_size <= 0 or spec.tick_value <= 0:
            return LotPlan(False, 0.0, 0.0, 0.0, 0.0, "брокер не отдал tick_value/tick_size")

        risk_money = balance * (self.cfg.risk_per_trade_pct / 100.0)
        loss_per_lot = (stop_distance / spec.tick_size) * spec.tick_value
        commission = self.cfg.commission_per_lot_roundtrip
        denominator = loss_per_lot + commission
        if denominator <= 0:
            return LotPlan(False, 0.0, risk_money, loss_per_lot, commission,
                           "некорректная стоимость пункта")
        lot = risk_money / denominator

        # Округляем ВНИЗ до шага объёма: лучше риск чуть меньше, чем больше.
        if spec.volume_step > 0:
            steps = int(lot / spec.volume_step + 1e-9)
            lot = steps * spec.volume_step
        lot = round(lot, 8)

        if max_margin_lot is not None and max_margin_lot > 0:
            lot = min(lot, max_margin_lot)
            lot = spec.round_lot(lot)

        if lot < spec.volume_min:
            return LotPlan(False, spec.volume_min, risk_money, loss_per_lot, commission,
                           f"расчётный лот {lot:.4f} меньше минимального {spec.volume_min}")

        lot = min(lot, spec.volume_max)
        return LotPlan(True, lot, risk_money, loss_per_lot, commission, "ok")


# ---------------------------------------------------------------------------
# Лимиты FTMO
# ---------------------------------------------------------------------------
@dataclass
class GuardStatus:
    allowed: bool
    reason: str
    daily_pnl_pct: float
    total_pnl_pct: float
    balance: float
    equity: float
    trades_today: int

    @property
    def halted(self) -> bool:
        return not self.allowed


@dataclass
class GuardState:
    day: Optional[str] = None
    day_start_balance: Optional[float] = None
    initial_balance: Optional[float] = None
    trades_today: int = 0
    day_halt_reason: Optional[str] = None
    halted_reason: Optional[str] = None
    wins: int = 0
    losses: int = 0
    total_trades: int = 0
    commission_paid: float = 0.0
    best_equity: float = 0.0
    last_closed_profit: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GuardState":
        known = {f for f in cls().__dict__}
        return cls(**{k: v for k, v in (data or {}).items() if k in known})


class FTMOGuard:
    def __init__(self, cfg: BotConfig, state: Optional[GuardState] = None):
        self.cfg = cfg
        self.state = state or GuardState()

    # ------------------------------------------------------------- состояние
    def to_dict(self) -> Dict[str, Any]:
        return self.state.to_dict()

    @property
    def initial_balance(self) -> Optional[float]:
        return self.state.initial_balance

    def roll_day(self, server_day: date, balance: float) -> bool:
        """Переключает торговый день. Возвращает True, если день новый."""
        key = server_day.isoformat()
        if self.state.day == key:
            return False
        self.state.day = key
        self.state.day_start_balance = float(balance)
        self.state.trades_today = 0
        self.state.day_halt_reason = None
        return True

    # -------------------------------------------------------------- проверки
    def evaluate(self, balance: float, equity: float) -> GuardStatus:
        cfg = self.cfg
        if self.state.initial_balance is None:
            self.state.initial_balance = float(balance)
        if self.state.day_start_balance is None or self.state.day_start_balance <= 0:
            self.state.day_start_balance = float(balance)

        day_start = float(self.state.day_start_balance)
        initial = float(self.state.initial_balance)
        worst = min(balance, equity)

        daily_pct = ((equity - day_start) / day_start * 100.0) if day_start else 0.0
        total_pct = ((worst - initial) / initial * 100.0) if initial else 0.0
        daily_floor_pct = ((worst - day_start) / day_start * 100.0) if day_start else 0.0

        self.state.best_equity = max(self.state.best_equity or 0.0, equity)
        reason = "ok"
        allowed = True

        if daily_floor_pct <= -cfg.max_daily_loss_pct:
            reason = f"дневной лимит убытка ({daily_floor_pct:.2f}% <= -{cfg.max_daily_loss_pct}%)"
            allowed = False
            self.state.day_halt_reason = reason
        elif total_pct <= -cfg.max_total_loss_pct:
            reason = f"общий лимит убытка ({total_pct:.2f}% <= -{cfg.max_total_loss_pct}%)"
            allowed = False
            self.state.halted_reason = reason
        elif total_pct >= cfg.profit_target_pct:
            reason = f"цель прибыли достигнута ({total_pct:.2f}%)"
            allowed = False
            self.state.halted_reason = reason
        elif daily_pct >= cfg.daily_profit_stop_pct:
            reason = f"дневная цель достигнута ({daily_pct:.2f}%) — фиксируем день"
            allowed = False
            self.state.day_halt_reason = reason
        elif self.state.day_halt_reason:
            reason = self.state.day_halt_reason
            allowed = False
        elif self.state.halted_reason:
            reason = self.state.halted_reason
            allowed = False
        elif self.state.trades_today >= self.cfg.max_trades_per_day:
            reason = f"лимит сделок на день ({self.state.trades_today})"
            allowed = False

        return GuardStatus(allowed, reason, daily_pct, total_pct, balance, equity,
                           self.state.trades_today)

    def register_open(self) -> None:
        self.state.trades_today += 1
        self.state.total_trades += 1

    def register_close(self, profit: float) -> None:
        self.state.last_closed_profit = float(profit)
        if profit > 0:
            self.state.wins += 1
        else:
            self.state.losses += 1

    def register_commission(self, commission: float) -> None:
        self.state.commission_paid += abs(float(commission))

    @property
    def win_rate(self) -> float:
        total = self.state.wins + self.state.losses
        return self.state.wins / total * 100.0 if total else 0.0


# ---------------------------------------------------------------------------
# Торговые часы
# ---------------------------------------------------------------------------
def session_status(now_server: datetime, cfg: BotConfig) -> Tuple[bool, str]:
    """Разрешена ли торговля в этот момент времени сервера."""
    weekday = now_server.weekday()
    if weekday >= 5:
        return False, "выходной"
    if cfg.close_before_weekend and weekday == 4 and now_server.hour >= cfg.avoid_friday_after_hour:
        return False, "пятница после закрытия сессии"
    if not (cfg.session_start_hour <= now_server.hour < cfg.session_end_hour):
        return False, (f"вне торговых часов ({cfg.session_start_hour:02d}:00-"
                       f"{cfg.session_end_hour:02d}:00 сервера)")
    return True, "ok"


def should_flatten_for_weekend(now_server: datetime, cfg: BotConfig) -> bool:
    """Пора закрывать всё перед выходными."""
    if not cfg.close_before_weekend:
        return False
    weekday = now_server.weekday()
    return weekday == 4 and now_server.hour >= cfg.avoid_friday_after_hour
