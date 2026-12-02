"""Бэктест на исторических данных с той же логикой, что и в торговле.

Что учтено (в отличие от исходной версии):
* вход по open следующего бара после закрытия сигнального;
* спред, комиссия и проскальзывание;
* расчёт лота от риска с округлением вниз (как в live);
* перевод в безубыток и трейлинг по тем же правилам, что в live;
* дневные/общие лимиты FTMO, лимит числа сделок, запрет торговли в пятницу
  вечером и вне сессии;
* вероятностный фильтр (если передана модель) и порог ожидания;
* walk-forward прогон: модель обучается только на прошлом и проверяется на
  будущем, без подглядывания.

Не учтено: проскальзывание на новостях, частичное исполнение, свопы и
изменение спреда внутри бара — для оценки устойчивости стратегии этого
достаточно, но абсолютные цифры могут отличаться от live.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import BotConfig
from .strategy import Signal, Strategy


@dataclass
class SymbolModel:
    """Параметры инструмента, нужные бэктесту (аналог symbol_info)."""
    point: float = 1e-5
    tick_size: float = 1e-5
    tick_value: float = 1.0
    volume_min: float = 0.01
    volume_step: float = 0.01
    volume_max: float = 100.0
    contract_size: float = 100000.0
    digits: int = 5

    @property
    def value_per_price_unit(self) -> float:
        """Стоимость движения цены на 1.0 (в валюте депозита) для 1 лота."""
        if self.tick_size <= 0:
            return 0.0
        return self.tick_value / self.tick_size

    def round_lot_down(self, lot: float) -> float:
        if self.volume_step <= 0:
            return max(self.volume_min, min(lot, self.volume_max))
        steps = int(max(lot, 0.0) / self.volume_step + 1e-9)
        return round(max(self.volume_min, min(steps * self.volume_step,
                                              self.volume_max)), 8)


@dataclass
class BTTrade:
    direction: int
    entry_time: pd.Timestamp
    exit_time: Optional[pd.Timestamp]
    entry_price: float
    exit_price: float
    lot: float
    risk_money: float
    pnl: float = 0.0
    r_multiple: float = 0.0
    reason: str = ""
    bars_held: int = 0
    probability: Optional[float] = None
    expectancy_r: Optional[float] = None

    @property
    def side(self) -> str:
        return "BUY" if self.direction > 0 else "SELL"


@dataclass
class BTResult:
    trades: List[BTTrade]
    equity_curve: pd.Series
    initial_balance: float
    daily_stops: int = 0
    total_stop: bool = False
    target_reached: bool = False
    sessions_blocked: int = 0

    @property
    def final_balance(self) -> float:
        return float(self.equity_curve.iloc[-1]) if len(self.equity_curve) else self.initial_balance

    def metrics(self) -> Dict[str, Any]:
        trades = self.trades
        n = len(trades)
        pnls = np.array([t.pnl for t in trades], dtype=float)
        rs = np.array([t.r_multiple for t in trades], dtype=float)
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        gross_win = float(wins.sum()) if wins.size else 0.0
        gross_loss = float(-losses.sum()) if losses.size else 0.0

        equity = self.equity_curve.astype(float)
        peak = equity.cummax()
        drawdown = (equity - peak) / peak.replace(0.0, np.nan) * 100.0
        max_dd = float(drawdown.min()) if len(drawdown) else 0.0

        result: Dict[str, Any] = {
            "trades": n,
            "win_rate_pct": float((pnls > 0).mean() * 100.0) if n else 0.0,
            "net_profit": float(pnls.sum()) if n else 0.0,
            "return_pct": (self.final_balance / self.initial_balance - 1.0) * 100.0,
            "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else float("inf"),
            "expectancy_r": float(rs.mean()) if n else 0.0,
            "avg_win_r": float(rs[rs > 0].mean()) if (rs > 0).any() else 0.0,
            "avg_loss_r": float(rs[rs < 0].mean()) if (rs < 0).any() else 0.0,
            "max_drawdown_pct": max_dd,
            "sharpe_per_trade": (float(rs.mean() / rs.std(ddof=0)) if n > 1 and rs.std(ddof=0) > 0 else 0.0),
            "best_trade_r": float(rs.max()) if n else 0.0,
            "worst_trade_r": float(rs.min()) if n else 0.0,
            "max_loss_streak": _max_streak(pnls, losing=True),
            "max_win_streak": _max_streak(pnls, losing=False),
            "daily_stops": self.daily_stops,
            "total_stop": self.total_stop,
            "target_reached": self.target_reached,
            "avg_bars_held": float(np.mean([t.bars_held for t in trades])) if n else 0.0,
            "with_probability": sum(1 for t in trades if t.probability is not None),
        }
        result["monthly_returns_pct"] = _monthly_returns(trades, self.initial_balance)
        return result

    def format_report(self, title: str = "РЕЗУЛЬТАТЫ БЭКТЕСТА") -> str:
        m = self.metrics()
        lines = [
            "=" * 64,
            title,
            "=" * 64,
            f"Сделок: {m['trades']} | Win rate: {m['win_rate_pct']:.1f}% | "
            f"Profit factor: {m['profit_factor']:.2f}",
            f"Доходность: {m['return_pct']:+.2f}% | Net: {m['net_profit']:+,.2f} | "
            f"Макс. просадка: {m['max_drawdown_pct']:.2f}%",
            f"Мат. ожидание: {m['expectancy_r']:+.3f}R | "
            f"Средний выигрыш: {m['avg_win_r']:+.2f}R | "
            f"Средний проигрыш: {m['avg_loss_r']:+.2f}R",
            f"Sharpe (на сделку): {m['sharpe_per_trade']:+.2f} | "
            f"Серии: +{m['max_win_streak']} / -{m['max_loss_streak']}",
            f"Дневных стопов: {m['daily_stops']} | "
            f"Цель достигнута: {'да' if m['target_reached'] else 'нет'} | "
            f"Общий стоп: {'да' if m['total_stop'] else 'нет'}",
        ]
        monthly = m.get("monthly_returns_pct") or {}
        if monthly:
            lines.append("По месяцам: " + ", ".join(f"{k}: {v:+.1f}%" for k, v in monthly.items()))
        lines.append("=" * 64)
        return "\n".join(lines)


def _max_streak(pnls: np.ndarray, losing: bool) -> int:
    best = current = 0
    for value in pnls:
        hit = value < 0 if losing else value > 0
        current = current + 1 if hit else 0
        best = max(best, current)
    return best


def _monthly_returns(trades: Sequence[BTTrade], initial: float) -> Dict[str, float]:
    if not trades:
        return {}
    by_month: Dict[str, float] = {}
    for trade in trades:
        if trade.exit_time is None:
            continue
        key = pd.Timestamp(trade.exit_time).strftime("%Y-%m")
        by_month[key] = by_month.get(key, 0.0) + trade.pnl
    result: Dict[str, float] = {}
    start_equity = initial
    for key in sorted(by_month):
        pnl = by_month[key]
        result[key] = (pnl / start_equity * 100.0) if start_equity else 0.0
        start_equity += pnl
    return result


@dataclass
class _OpenPosition:
    direction: int
    entry_price: float
    entry_time: pd.Timestamp
    entry_index: int
    sl: float
    tp: float
    lot: float
    risk_money: float
    atr: float
    probability: Optional[float] = None
    expectancy_r: Optional[float] = None
    tag: str = ""


class Backtester:
    def __init__(self, cfg: BotConfig, strategy: Optional[Strategy] = None,
                 logger: Optional[logging.Logger] = None,
                 symbol: Optional[SymbolModel] = None):
        self.cfg = cfg
        self.strategy = strategy or Strategy(cfg)
        self.log = logger or logging.getLogger(__name__)
        self.symbol = symbol or SymbolModel()

    # ------------------------------------------------------------------ запуск
    def run(self, df: pd.DataFrame, initial_balance: float = 10_000.0,
            model: Any = None, spread_points: Optional[float] = None,
            slippage_points: float = 0.0,
            start_index: Optional[int] = None,
            end_index: Optional[int] = None) -> BTResult:
        cfg = self.cfg
        if df is None or len(df) < self.strategy.warmup() + 10:
            raise ValueError("Недостаточно данных для бэктеста")

        start = max(self.strategy.warmup(), start_index or 0)
        end = min(len(df) - 1, end_index or len(df))
        point = self.symbol.point
        commission = cfg.commission_per_lot_roundtrip

        balance = float(initial_balance)
        positions: List[_OpenPosition] = []
        trades: List[BTTrade] = []
        curve_times: List[pd.Timestamp] = []
        curve_values: List[float] = []

        day: Optional[date] = None
        day_start_balance = balance
        day_blocked = False
        trades_today = 0
        daily_stops = 0
        total_stop = False
        target_reached = False
        last_loss_index = -10_000
        last_entry_bar = -1

        for i in range(start, end):
            row = df.iloc[i]
            bar_time = pd.Timestamp(row["time"])
            atr_now = float(row["atr"]) if np.isfinite(row["atr"]) else 0.0
            spread_cost = float(spread_points if spread_points is not None
                                else row.get("spread_points", 0.0) or 0.0) * point
            slip = slippage_points * point

            # --- новый день -------------------------------------------------
            if day != bar_time.date():
                day = bar_time.date()
                day_start_balance = balance
                day_blocked = False
                trades_today = 0

            # --- выходы по SL/TP -------------------------------------------
            still_open: List[_OpenPosition] = []
            for pos in positions:
                high = float(row["high"])
                low = float(row["low"])
                exit_price: Optional[float] = None
                reason = ""
                if pos.direction > 0:
                    if low <= pos.sl:
                        exit_price, reason = pos.sl, "SL"
                    elif high >= pos.tp:
                        exit_price, reason = pos.tp, "TP"
                else:
                    if high >= pos.sl:
                        exit_price, reason = pos.sl, "SL"
                    elif low <= pos.tp:
                        exit_price, reason = pos.tp, "TP"
                if exit_price is None:
                    still_open.append(pos)
                    continue

                pnl = ((exit_price - pos.entry_price) * pos.direction
                       * self.symbol.value_per_price_unit * pos.lot)
                pnl -= spread_cost * self.symbol.value_per_price_unit * pos.lot
                pnl -= commission * pos.lot
                pnl -= slip * self.symbol.value_per_price_unit * pos.lot
                balance += pnl
                trade = BTTrade(
                    direction=pos.direction,
                    entry_time=pos.entry_time,
                    exit_time=bar_time,
                    entry_price=pos.entry_price,
                    exit_price=exit_price,
                    lot=pos.lot,
                    risk_money=pos.risk_money,
                    pnl=pnl,
                    r_multiple=pnl / pos.risk_money if pos.risk_money else 0.0,
                    reason=reason,
                    bars_held=i - pos.entry_index,
                    probability=pos.probability,
                    expectancy_r=pos.expectancy_r,
                )
                trades.append(trade)
                if pnl < 0:
                    last_loss_index = i
            positions = still_open

            # --- сопровождение: БУ и трейлинг по закрытию ------------------
            for pos in positions:
                if atr_now <= 0:
                    continue
                profit_atr = (float(row["close"]) - pos.entry_price) * pos.direction / atr_now
                if profit_atr >= cfg.be_after_atr:
                    candidate = pos.entry_price + pos.direction * cfg.be_buffer_atr * atr_now
                    if pos.direction > 0 and candidate > pos.sl:
                        pos.sl = candidate
                    elif pos.direction < 0 and candidate < pos.sl:
                        pos.sl = candidate
                if profit_atr >= cfg.trail_start_atr:
                    candidate = float(row["close"]) - pos.direction * cfg.trail_dist_atr * atr_now
                    if pos.direction > 0 and candidate > pos.sl:
                        pos.sl = candidate
                    elif pos.direction < 0 and candidate < pos.sl:
                        pos.sl = candidate

            # --- эквити и лимиты -------------------------------------------
            floating = 0.0
            for pos in positions:
                floating += ((float(row["close"]) - pos.entry_price) * pos.direction
                             * self.symbol.value_per_price_unit * pos.lot)
            equity = balance + floating
            curve_times.append(bar_time)
            curve_values.append(equity)

            if day_start_balance > 0:
                daily_pct = (equity - day_start_balance) / day_start_balance * 100.0
            else:
                daily_pct = 0.0
            total_pct = (equity - initial_balance) / initial_balance * 100.0

            if total_pct <= -cfg.max_total_loss_pct:
                total_stop = True
            if daily_pct <= -cfg.max_daily_loss_pct and not day_blocked:
                day_blocked = True
                daily_stops += 1
            if daily_pct >= cfg.daily_profit_stop_pct:
                day_blocked = True
            if total_pct >= cfg.profit_target_pct:
                target_reached = True

            if (day_blocked or total_stop or target_reached) and positions:
                for pos in positions:
                    exit_price = float(row["close"])
                    pnl = ((exit_price - pos.entry_price) * pos.direction
                           * self.symbol.value_per_price_unit * pos.lot)
                    pnl -= (spread_cost + slip) * self.symbol.value_per_price_unit * pos.lot
                    pnl -= commission * pos.lot
                    balance += pnl
                    trades.append(BTTrade(
                        direction=pos.direction, entry_time=pos.entry_time,
                        exit_time=bar_time, entry_price=pos.entry_price,
                        exit_price=exit_price, lot=pos.lot, risk_money=pos.risk_money,
                        pnl=pnl, r_multiple=pnl / pos.risk_money if pos.risk_money else 0.0,
                        reason="FLAT", bars_held=i - pos.entry_index,
                        probability=pos.probability, expectancy_r=pos.expectancy_r))
                    if pnl < 0:
                        last_loss_index = i
                positions = []
                curve_values[-1] = balance

            if total_stop or target_reached:
                break
            if day_blocked:
                continue
            if i >= end - 1:
                break

            # --- сессия ----------------------------------------------------
            hour = bar_time.hour
            if not (cfg.session_start_hour <= hour < cfg.session_end_hour):
                continue
            if bar_time.weekday() == 4 and hour >= cfg.avoid_friday_after_hour:
                continue

            # --- входы ------------------------------------------------------
            if len(positions) >= cfg.max_open_positions:
                continue
            if trades_today >= cfg.max_trades_per_day:
                continue
            if i - last_loss_index < cfg.cooldown_bars_after_loss:
                continue
            if i == last_entry_bar:
                continue

            signal: Optional[Signal] = self.strategy.evaluate_at(df, i)
            if signal is None:
                continue

            probability = expectancy = None
            if model is not None and cfg.use_forecaster:
                from .forecast import features_from_row, expected_r  # локально, чтобы не тянуть зависимость
                features = features_from_row(row)
                if features is None:
                    continue
                probability = float(model.predict_row(features))
                cost_r = (spread_cost / (signal.atr * cfg.sl_atr_mult)) if signal.atr > 0 else 0.0
                expectancy = expected_r(probability, cfg.tp_r, cost_r=cost_r)
                if probability < cfg.min_probability or expectancy < cfg.min_expectancy_r:
                    continue

            next_row = df.iloc[i + 1]
            entry_price = float(next_row["open"])
            stop_distance = signal.atr * cfg.sl_atr_mult
            if stop_distance <= 0:
                continue
            risk_money = equity * cfg.risk_per_trade_pct / 100.0
            loss_per_lot = (stop_distance / self.symbol.tick_size) * self.symbol.tick_value
            lot = risk_money / (loss_per_lot + commission) if (loss_per_lot + commission) > 0 else 0.0
            lot = self.symbol.round_lot_down(lot)
            if lot < self.symbol.volume_min:
                continue

            direction = signal.direction
            positions.append(_OpenPosition(
                direction=direction,
                entry_price=entry_price,
                entry_time=pd.Timestamp(next_row["time"]),
                entry_index=i + 1,
                sl=entry_price - direction * stop_distance,
                tp=entry_price + direction * cfg.tp_atr_mult * signal.atr,
                lot=lot,
                risk_money=risk_money,
                atr=signal.atr,
                probability=probability,
                expectancy_r=expectancy,
            ))
            trades_today += 1
            last_entry_bar = i

        # Закрываем «зависшие» позиции по последней цене.
        if positions:
            last_row = df.iloc[end - 1]
            for pos in positions:
                exit_price = float(last_row["close"])
                pnl = ((exit_price - pos.entry_price) * pos.direction
                       * self.symbol.value_per_price_unit * pos.lot)
                pnl -= commission * pos.lot
                balance += pnl
                trades.append(BTTrade(
                    direction=pos.direction, entry_time=pos.entry_time,
                    exit_time=pd.Timestamp(last_row["time"]), entry_price=pos.entry_price,
                    exit_price=exit_price, lot=pos.lot, risk_money=pos.risk_money,
                    pnl=pnl, r_multiple=pnl / pos.risk_money if pos.risk_money else 0.0,
                    reason="EOD", bars_held=end - 1 - pos.entry_index,
                    probability=pos.probability, expectancy_r=pos.expectancy_r))

        curve = pd.Series(curve_values, index=pd.DatetimeIndex(curve_times), name="equity")
        return BTResult(trades=trades, equity_curve=curve, initial_balance=initial_balance,
                        daily_stops=daily_stops, total_stop=total_stop,
                        target_reached=target_reached)

    # ---------------------------------------------------------------- walk-forward
    def walk_forward(self, df: pd.DataFrame, initial_balance: float = 10_000.0,
                     folds: int = 4, **kwargs: Any) -> List[Tuple[int, BTResult]]:
        """Обучает модель на прошлом и тестирует на следующем отрезке.

        Возвращает список (номер фолда, результат) — только out-of-sample части.
        """
        from .forecast import ForecastModel, build_dataset  # noqa: WPS433

        cfg = self.cfg
        n = len(df)
        fold_size = n // (folds + 1)
        if fold_size < 200:
            raise ValueError("Слишком мало данных для walk-forward")
        results: List[Tuple[int, BTResult]] = []

        for fold in range(1, folds + 1):
            train_end = fold_size * fold
            test_end = min(n, fold_size * (fold + 1))
            if test_end - train_end < 100:
                continue
            train_df = df.iloc[:train_end].reset_index(drop=True)
            candidates = self.strategy.candidates(train_df)
            if len(candidates) < cfg.model_min_samples:
                self.log.info("Фолд %d: мало кандидатов (%d) — пропуск обучения",
                              fold, len(candidates))
                model = None
            else:
                dataset = build_dataset(train_df, candidates, cfg)
                if len(dataset.y) < cfg.model_min_samples:
                    model = None
                else:
                    model = ForecastModel().fit(dataset)
                    self.log.info("Фолд %d: обучено на %d сетапах", fold, len(dataset.y))

            result = self.run(df, initial_balance=initial_balance, model=model,
                              start_index=train_end, end_index=test_end, **kwargs)
            results.append((fold, result))
        return results


def aggregate_results(results: Sequence[Tuple[int, BTResult]],
                      initial_balance: float) -> Dict[str, Any]:
    """Сводные метрики по всем out-of-sample фолдам."""
    trades = [t for _, r in results for t in r.trades]
    if not trades:
        return {"trades": 0}
    total_pnl = sum(t.pnl for t in trades)
    rs = np.array([t.r_multiple for t in trades], dtype=float)
    wins = [t.pnl for t in trades if t.pnl > 0]
    losses = [t.pnl for t in trades if t.pnl < 0]
    return {
        "folds": len(results),
        "trades": len(trades),
        "net_profit": total_pnl,
        "return_pct": total_pnl / initial_balance * 100.0,
        "win_rate_pct": len(wins) / len(trades) * 100.0,
        "profit_factor": (sum(wins) / -sum(losses)) if losses else float("inf"),
        "expectancy_r": float(rs.mean()),
        "max_drawdown_pct": min((r.metrics()["max_drawdown_pct"] for _, r in results),
                                default=0.0),
    }
