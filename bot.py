#!/usr/bin/env python3
"""FTMO Trading Bot v3 — точка входа.

Что изменилось относительно v2 (см. legacy/bot_v2_original.py):
* время считается по серверу брокера, а не по локальным часам;
* календарь новостей сравнивается в UTC с учётом смещения события;
* SL/TP и H4-тренд считаются только по закрытым барам (нет подглядывания);
* исполнение учитывает реальный режим FOK/IOC/RETURN и повторяет запрос
  при реквоте, частичном исполнении и неверных стопах;
* появился вероятностный фильтр входов (логистическая регрессия с
  walk-forward валидацией) — он не «предсказывает будущее», а оценивает
  вероятность того, что TP будет достигнут раньше SL;
* лимиты FTMO, число сделок и состояние переживают перезапуск;
* есть режим --dry-run (решения и расчёты без реальных ордеров),
  --backtest и --train.

Запуск:
    python bot.py                 # торговля по config.json
    python bot.py --dry-run       # тот же цикл, но без отправки ордеров
    python bot.py --once          # один шаг цикла (удобно для проверки)
    python bot.py --backtest      # бэктест + walk-forward по истории MT5
    python bot.py --train         # переобучить модель и показать метрики
    python bot.py --status        # состояние счёта и лимитов
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ftmo import __version__, forecast as fc
from ftmo.backtest import Backtester, SymbolModel, aggregate_results
from ftmo.broker import Broker
from ftmo.config import BotConfig
from ftmo.indicators import closed_bars, prepare_frame, tf_minutes
from ftmo.news import NewsFilter
from ftmo.risk import FTMOGuard, GuardState, LotSizer, session_status, should_flatten_for_weekend
from ftmo.strategy import Signal, Strategy
from ftmo.support import StateStore, Telegram, build_logger


class FTMOBot:
    STATE_VERSION = 3

    def __init__(self, cfg: BotConfig, logger: Optional[logging.Logger] = None,
                 broker: Optional[Broker] = None):
        self.cfg = cfg
        self.log = logger or build_logger(cfg.log_dir)
        self.state_store = StateStore(cfg.state_file)
        self.state: Dict[str, Any] = self.state_store.load()
        self.broker = broker or Broker(cfg, self.log)
        self.strategy = Strategy(cfg)
        self.sizer = LotSizer(cfg)
        self.news = NewsFilter(cfg, self.log)
        self.tg = Telegram(cfg.telegram_token, cfg.telegram_chat_id, self.log)
        self.guard = FTMOGuard(cfg, self._restore_guard())
        self.model: Optional[fc.ForecastModel] = None
        self.model_info: Dict[str, Any] = {}
        self.gate_probability = float(cfg.min_probability)
        self._shutdown = False
        self._last_bar_time: Optional[pd.Timestamp] = None
        self._last_history_check: Optional[datetime] = None
        self._seen_deals: List[int] = list(self.state.get("seen_deals") or [])[-200:]
        self._last_heartbeat: Optional[datetime] = None
        self.current_atr: float = 0.0

    # =====================================================================
    # Инициализация
    # =====================================================================
    def _restore_guard(self) -> GuardState:
        saved = self.state.get("guard")
        if isinstance(saved, dict):
            return GuardState.from_dict(saved)
        # Миграция из формата v2.
        legacy = GuardState(
            initial_balance=self.state.get("initial_balance"),
            day_start_balance=self.state.get("daily_start_balance"),
            wins=int(self.state.get("win_count") or 0),
            losses=int(self.state.get("loss_count") or 0),
            total_trades=int(self.state.get("total_trades") or 0),
            commission_paid=float(self.state.get("total_commission_paid") or 0.0),
        )
        last_date = self.state.get("last_trade_date")
        if last_date:
            legacy.day = str(last_date)
        return legacy

    def prepare(self) -> bool:
        self.log.info("=" * 70)
        self.log.info("FTMO Trading Bot v%s | %s %s | dry_run=%s", __version__,
                      self.cfg.symbol, self.cfg.timeframe_entry, self.cfg.dry_run)
        self.log.info("Риск: %.2f%% | Дневной лимит: %.1f%% | Общий: %.1f%% | Цель: %.1f%%",
                      self.cfg.risk_per_trade_pct, self.cfg.max_daily_loss_pct,
                      self.cfg.max_total_loss_pct, self.cfg.profit_target_pct)
        self.log.info("=" * 70)

        if not self.broker.connect():
            self.log.error("Нет связи с MetaTrader5. Проверь, что терминал запущен и "
                           "выполнен вход в торговый счёт (File → Login).")
            return False

        account = self.broker.account()
        if account is None:
            self.log.error("Терминал подключён, но account_info() недоступен: "
                           "скорее всего, счёт не залогинен или нет связи с сервером.")
            return False

        self.log.info("Счёт %s (%s), баланс %.2f %s, плечо 1:%s",
                      account.login, account.server, account.balance,
                      account.currency, account.leverage)
        if account.equity <= 0 or account.balance <= 0:
            self.log.error("Некорректный баланс/эквити: %.2f/%.2f",
                           account.balance, account.equity)
            return False

        self.guard.roll_day(self.broker.server_now().date(), account.balance)
        if self.guard.initial_balance is None:
            self.guard.state.initial_balance = account.balance

        if self.cfg.use_forecaster:
            self._load_or_train_model()
        else:
            self.log.info("Вероятностный фильтр отключён в конфиге")

        self.log.info("Время сервера: %s (UTC%+d мин), локальное: %s",
                      self.broker.server_now().strftime("%Y-%m-%d %H:%M"),
                      self.broker.utc_offset_minutes(),
                      datetime.now().strftime("%Y-%m-%d %H:%M"))
        self.log.info("Стратегия: SMA%d/%d + EMA%d, ADX>%.0f, RR 1:%.2f",
                      self.cfg.sma_fast, self.cfg.sma_slow, self.cfg.ema_trend,
                      self.cfg.adx_min, self.cfg.tp_r)
        self._save_state()
        return True

    # =====================================================================
    # Модель
    # =====================================================================
    def _model_is_fresh(self) -> bool:
        meta = self.state.get("model") or {}
        trained_at = meta.get("trained_at")
        if not trained_at:
            return False
        try:
            moment = datetime.fromisoformat(trained_at)
        except ValueError:
            return False
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        age = datetime.now(timezone.utc) - moment
        return age < timedelta(hours=self.cfg.model_retrain_hours)

    def _load_or_train_model(self) -> None:
        path = self.cfg.model_path
        if os.path.exists(path) and self._model_is_fresh():
            try:
                model = fc.ForecastModel.load(path)
                if model.is_compatible(fc.FEATURES):
                    self.model = model
                    self.gate_probability = max(float(self.cfg.min_probability),
                                                float(model.threshold or 0.0))
                    self.model_info = dict(self.state.get("model") or {})
                    self.log.info("Модель загружена: %s (AUC %.3f, порог %.2f, сетапов %s)",
                                  path, float(self.model_info.get("auc") or float("nan")),
                                  self.gate_probability, self.model_info.get("samples"))
                    return
                self.log.warning("Модель в %s несовместима по признакам — переобучаю", path)
            except Exception as exc:  # noqa: BLE001
                self.log.warning("Не удалось загрузить модель (%s) — переобучаю", exc)

        try:
            self._train_model()
        except Exception as exc:  # noqa: BLE001
            self.log.exception("Не удалось обучить модель: %s", exc)
            if self.cfg.forecast_fallback_rules:
                self.log.warning("Работаю по правилам без вероятностного фильтра")
                self.model = None
                self.gate_probability = 0.0
            else:
                raise

    def _history_frame(self, bars: Optional[int] = None) -> pd.DataFrame:
        bars = int(bars or self.cfg.history_bars)
        h1 = self.broker.rates(self.cfg.timeframe_entry, bars)
        h4 = self.broker.rates(self.cfg.timeframe_trend, max(300, bars // 4 + 400))
        if h1 is None or h4 is None:
            raise RuntimeError("MT5 не отдал историю (проверь символ и загрузку баров)")
        now = pd.Timestamp(self.broker.server_now())
        h1 = closed_bars(h1, tf_minutes(self.cfg.timeframe_entry), now)
        h4 = closed_bars(h4, tf_minutes(self.cfg.timeframe_trend), now)
        frame = prepare_frame(h1, h4, self.cfg)
        return frame

    def _train_model(self) -> None:
        self.log.info("Готовлю обучающую выборку (до %d баров H1)...", self.cfg.history_bars)
        frame = self._history_frame()
        candidates = self.strategy.candidates(frame)
        self.log.info("Кандидатов-сетапов на истории: %d", len(candidates))
        dataset = fc.build_dataset(frame, candidates, self.cfg)
        if len(dataset.y) < self.cfg.model_min_samples:
            raise RuntimeError(f"Мало примеров для обучения: {len(dataset.y)} "
                               f"(нужно >= {self.cfg.model_min_samples})")
        folds = fc.walk_forward(dataset, self.cfg, folds=self.cfg.walk_forward_folds)
        summary = fc.walk_forward_summary(folds)
        model = fc.ForecastModel().fit(dataset)
        model.threshold = float(summary.get("threshold") or self.cfg.min_probability)
        model.save(self.cfg.model_path)

        self.model = model
        self.gate_probability = max(float(self.cfg.min_probability), float(model.threshold))
        self.model_info = {
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "samples": int(len(dataset.y)),
            "auc": float(summary.get("auc") or float("nan")),
            "accuracy": float(summary.get("accuracy") or float("nan")),
            "brier": float(summary.get("brier") or float("nan")),
            "threshold": float(self.gate_probability),
            "base_rate": float(dataset.y.mean()) if len(dataset.y) else 0.0,
        }
        self.state["model"] = self.model_info
        self._save_state()
        self.log.info("Модель обучена: AUC %.3f, accuracy %.3f, Brier %.3f, "
                      "базовая доля TP %.1f%%, порог входа %.2f",
                      self.model_info["auc"], self.model_info["accuracy"],
                      self.model_info["brier"], self.model_info["base_rate"] * 100,
                      self.gate_probability)
        self._notify(
            f"🧠 <b>Модель обучена</b>\n"
            f"Сетапов: {len(dataset.y)}\n"
            f"AUC (walk-forward): {self.model_info['auc']:.3f}\n"
            f"Точность: {self.model_info['accuracy']:.1%}\n"
            f"Порог входа: {self.gate_probability:.2f}"
        )

    # =====================================================================
    # Основной шаг
    # =====================================================================
    def _get_frames(self) -> Optional[Tuple[pd.DataFrame, pd.Timestamp]]:
        h1 = self.broker.rates(self.cfg.timeframe_entry, 400)
        h4 = self.broker.rates(self.cfg.timeframe_trend, 400)
        if h1 is None or h4 is None:
            return None
        now = pd.Timestamp(self.broker.server_now())
        h1 = closed_bars(h1, tf_minutes(self.cfg.timeframe_entry), now)
        h4 = closed_bars(h4, tf_minutes(self.cfg.timeframe_trend), now)
        if len(h1) < self.strategy.warmup() + 5 or len(h4) < 10:
            self.log.warning("Мало баров для расчёта (H1=%d, H4=%d)", len(h1), len(h4))
            return None
        frame = prepare_frame(h1, h4, self.cfg)
        return frame, pd.Timestamp(frame.iloc[-1]["time"])

    def step(self) -> None:
        account = self.broker.account()
        if account is None:
            self.log.warning("Нет данных счёта — проверяю соединение")
            self.broker.ensure_connection()
            return

        now_server = self.broker.server_now()
        self.guard.roll_day(now_server.date(), account.balance)
        status = self.guard.evaluate(account.balance, account.equity)

        if not status.allowed:
            if self.broker.positions():
                self.log.warning("Торговля заблокирована: %s — закрываю позиции", status.reason)
                self._flatten_all(status.reason)
            elif self._last_heartbeat is None or (datetime.now() - self._last_heartbeat) > timedelta(hours=1):
                self.log.info("Ожидание: %s", status.reason)
                self._last_heartbeat = datetime.now()
            return

        session_ok, session_reason = session_status(now_server, self.cfg)
        if not session_ok:
            if should_flatten_for_weekend(now_server, self.cfg) and self.broker.positions():
                self.log.info("Перед выходными закрываю позиции")
                self._flatten_all("weekend")
            self._maybe_heartbeat(account, status)
            return

        news_ok, event = self.news.check()
        if not news_ok:
            if event is not None:
                self.log.info("Пауза из-за новости: %s (%s)", event.title, event.country)
            self._maybe_heartbeat(account, status)
            return

        self._reconcile_closed_deals()

        frames = self._get_frames()
        if frames is None:
            return
        frame, bar_time = frames
        self.current_atr = float(frame.iloc[-1]["atr"]) if np.isfinite(frame.iloc[-1]["atr"]) else 0.0

        self._manage_positions(frame)

        if self._last_bar_time is not None and bar_time <= self._last_bar_time:
            return
        if self._last_bar_time is None and self.state.get("last_bar_time"):
            try:
                self._last_bar_time = pd.Timestamp(self.state["last_bar_time"])
            except (ValueError, TypeError):
                self._last_bar_time = None
        if self._last_bar_time is not None and bar_time <= self._last_bar_time:
            return

        self._last_bar_time = bar_time
        self.state["last_bar_time"] = bar_time.isoformat()
        self._save_state()

        open_positions = self.broker.positions()
        if len(open_positions) >= self.cfg.max_open_positions:
            return

        signal = self.strategy.evaluate_last(frame)
        if signal is None:
            return

        last_row = frame.iloc[-1]
        tick = self.broker.tick()
        spec = self.broker.spec()
        if tick is None or spec is None:
            return

        spread_points = (tick.ask - tick.bid) / spec.point if spec.point else 0.0
        if spread_points > self.cfg.max_spread_points:
            self.log.info("Пропуск %s: спред %.1f пунктов > %.1f", signal.side,
                          spread_points, self.cfg.max_spread_points)
            return
        spread_price = tick.ask - tick.bid
        if self.current_atr > 0 and spread_price > self.cfg.max_spread_atr_frac * self.current_atr:
            self.log.info("Пропуск %s: спред %.1f%% ATR", signal.side,
                          spread_price / self.current_atr * 100)
            return

        same_direction = sum(1 for p in open_positions
                             if (p.type == self._mt5_buy()) == (signal.direction > 0))
        if same_direction >= self.cfg.max_positions_per_direction:
            self.log.info("Пропуск %s: уже есть позиция в эту сторону", signal.side)
            return

        allowed, probability, expectancy, gate_reason = self._gate(last_row, signal, spread_price)
        if not allowed:
            self.log.info("Пропуск %s: %s (p=%s, E=%s)", signal.side, gate_reason,
                          f"{probability:.3f}" if probability is not None else "-",
                          f"{expectancy:+.2f}R" if expectancy is not None else "-")
            return

        self._open(signal, probability, expectancy, spread_points)
        self._maybe_heartbeat(account, status)

    def _mt5_buy(self) -> int:
        return int(getattr(self.broker.mt5, "POSITION_TYPE_BUY", 0))

    def _gate(self, row: pd.Series, signal: Signal,
              spread_price: float) -> Tuple[bool, Optional[float], Optional[float], str]:
        if not self.cfg.use_forecaster or self.model is None:
            if not self.cfg.use_forecaster:
                return True, None, None, "фильтр отключён"
            if self.cfg.forecast_fallback_rules:
                return True, None, None, "модель недоступна — работаю по правилам"
            return False, None, None, "модель недоступна"

        features = fc.features_from_row(row)
        if features is None:
            return False, None, None, "неполные признаки"
        probability = float(self.model.predict_row(features))
        risk_price = signal.atr * self.cfg.sl_atr_mult
        cost_r = (spread_price / risk_price) if risk_price > 0 else 0.0
        expectancy = fc.expected_r(probability, self.cfg.tp_r, cost_r=cost_r)
        if probability < self.gate_probability:
            return False, probability, expectancy, f"вероятность ниже порога {self.gate_probability:.2f}"
        if expectancy < self.cfg.min_expectancy_r:
            return False, probability, expectancy, "отрицательное мат. ожидание"
        return True, probability, expectancy, "ok"

    def _open(self, signal: Signal, probability: Optional[float],
              expectancy: Optional[float], spread_points: float) -> None:
        account = self.broker.account()
        tick = self.broker.tick()
        spec = self.broker.spec()
        if account is None or tick is None or spec is None:
            return

        risk_price = signal.atr * self.cfg.sl_atr_mult
        if risk_price <= 0:
            self.log.warning("ATR=0 — вход невозможен")
            return

        price = tick.ask if signal.direction > 0 else tick.bid
        margin_lot = self.broker.max_lot_by_margin(price, account.margin_free,
                                                   self.cfg.min_free_margin_pct)
        plan = self.sizer.plan(account.balance, spec, risk_price,
                               free_margin=account.margin_free, max_margin_lot=margin_lot)
        if not plan.ok:
            self.log.warning("Лот не рассчитан: %s", plan.reason)
            return

        sl = price - signal.direction * risk_price
        tp = price + signal.direction * self.cfg.tp_atr_mult * signal.atr
        entry_note = (
            f"{signal.side} {spec.name} lot={plan.lot:.2f} "
            f"risk={plan.risk_money:.2f} p={probability if probability is not None else '-'} "
            f"E={f'{expectancy:+.2f}R' if expectancy is not None else '-'} "
            f"spread={spread_points:.0f}pts"
        )

        if self.cfg.dry_run:
            self.log.info("[DRY-RUN] %s | SL=%.5f TP=%.5f | %s",
                          entry_note, sl, tp, signal.reason)
            self._notify(f"🧪 <b>DRY-RUN</b> {signal.side}\n{signal.reason}")
            return

        result = self.broker.open_market(signal.direction, plan.lot, sl, tp,
                                         comment=f"FTMOv3 {signal.side}")
        if not result.ok:
            self.log.error("Ордер не исполнен: %s (retcode=%s)", result.comment, result.retcode)
            return

        self.guard.register_open()
        self._save_state()
        self.log.info("Открыта позиция: %s | цена %.5f | SL %.5f | TP %.5f | %s",
                      entry_note, result.price, sl, tp, signal.reason)
        self._notify(
            f"🔔 <b>{signal.side} {spec.name}</b>\n"
            f"Лот: {result.volume:.2f}\n"
            f"Цена: {result.price:.5f}\n"
            f"SL: {sl:.5f} / TP: {tp:.5f}\n"
            f"Вероятность TP: {probability:.0%}\n" if probability is not None else
            f"🔔 <b>{signal.side} {spec.name}</b>\nЛот: {result.volume:.2f}\nЦена: {result.price:.5f}"
        )

    # =====================================================================
    # Сопровождение и закрытие
    # =====================================================================
    def _manage_positions(self, frame: pd.DataFrame) -> None:
        positions = self.broker.positions()
        if not positions:
            return
        tick = self.broker.tick()
        spec = self.broker.spec()
        if tick is None or spec is None:
            return
        atr = self.current_atr
        if atr <= 0:
            return
        min_step = max(spec.point, spec.stops_level_points * spec.point)

        for pos in positions:
            is_buy = pos.type == self._mt5_buy()
            direction = 1 if is_buy else -1
            current = tick.bid if is_buy else tick.ask
            profit_atr = (current - pos.price_open) * direction / atr
            candidates = []
            if profit_atr >= self.cfg.be_after_atr:
                candidates.append(pos.price_open + direction * self.cfg.be_buffer_atr * atr)
            if profit_atr >= self.cfg.trail_start_atr:
                candidates.append(current - direction * self.cfg.trail_dist_atr * atr)
            if not candidates:
                continue
            new_sl = max(candidates) if is_buy else min(candidates)
            improved = (new_sl - pos.sl) if is_buy else (pos.sl - new_sl)
            if pos.sl > 0 and improved < min_step:
                continue
            if abs(current - new_sl) < min_step:
                continue
            if pos.tp > 0 and abs(new_sl - pos.tp) < min_step:
                continue
            if pos.sl > 0 and new_sl == pos.sl:
                continue
            result = self.broker.modify_sl(pos.ticket, new_sl, pos.tp)
            if result.ok:
                self.log.info("SL обновлён: #%s -> %.5f (%s)",
                              pos.ticket, new_sl,
                              "безубыток" if profit_atr < self.cfg.trail_start_atr else "трейлинг")
            else:
                self.log.debug("SL #%s не изменён: %s", pos.ticket, result.comment)

    def _flatten_all(self, reason: str) -> None:
        positions = self.broker.positions()
        if not positions:
            return
        for pos in positions:
            result = self.broker.close_position(pos, comment=f"FTMOv3 {reason}"[:31])
            if result.ok:
                self.log.info("Закрыта позиция #%s (%s), P/L %.2f",
                              pos.ticket, reason, pos.profit)
            else:
                self.log.error("Не удалось закрыть #%s: %s", pos.ticket, result.comment)
        self._reconcile_closed_deals()

    def _reconcile_closed_deals(self) -> None:
        now = datetime.now(timezone.utc)
        since = self._last_history_check or (now - timedelta(hours=12))
        try:
            deals = self.broker.closed_deals(since)
        except Exception as exc:  # noqa: BLE001
            self.log.debug("history_deals_get недоступен: %s", exc)
            return
        out_entry = int(getattr(self.broker.mt5, "DEAL_ENTRY_OUT", 1))
        closed = 0
        for deal in deals:
            if deal.ticket in self._seen_deals:
                continue
            self._seen_deals.append(deal.ticket)
            if deal.entry != out_entry:
                continue
            net = deal.profit + deal.commission + deal.swap
            self.guard.register_close(net)
            self.guard.register_commission(deal.commission)
            closed += 1
            self.log.info("Сделка закрыта: #%s P/L %.2f (комиссия %.2f, своп %.2f)",
                          deal.position_id, deal.profit, deal.commission, deal.swap)
            self._notify(
                f"{'✅' if net > 0 else '❌'} <b>Закрыто</b> #{deal.position_id}\n"
                f"P/L: {net:+.2f}\n"
                f"Win rate: {self.guard.win_rate:.0f}% "
                f"({self.guard.state.wins}/{self.guard.state.wins + self.guard.state.losses})"
            )
        self._seen_deals = self._seen_deals[-200:]
        self._last_history_check = now
        if closed:
            self.state["seen_deals"] = self._seen_deals
            self._save_state()

    # =====================================================================
    # Цикл
    # =====================================================================
    def run_forever(self) -> None:
        self.log.info("Основной цикл запущен (шаг %s с)", self.cfg.sleep_seconds)
        while not self._shutdown:
            started = datetime.now()
            try:
                self.step()
            except Exception:  # noqa: BLE001
                self.log.exception("Ошибка в торговом цикле")
            elapsed = (datetime.now() - started).total_seconds()
            remaining = max(1.0, self.cfg.sleep_seconds - elapsed)
            try:
                import time
                time.sleep(remaining)
            except KeyboardInterrupt:
                break
        self.shutdown()

    def request_shutdown(self, signum: int, frame: Any) -> None:
        self.log.info("Получен сигнал %s — завершаю работу", signum)
        self._shutdown = True

    def shutdown(self) -> None:
        self.log.info("Завершение работы бота")
        if self.cfg.close_on_exit and self.broker.connected:
            self._flatten_all("shutdown")
        self.broker.shutdown()
        self._save_state()
        self.log.info("Бот остановлен. Итог: сделок %s, win rate %.0f%%, комиссий %.2f",
                      self.guard.state.total_trades, self.guard.win_rate,
                      self.guard.state.commission_paid)

    # =====================================================================
    # Служебное
    # =====================================================================
    def _maybe_heartbeat(self, account: Any, status: Any) -> None:
        if not self.tg.enabled:
            return
        now = datetime.now()
        if self._last_heartbeat and (now - self._last_heartbeat) < timedelta(minutes=self.cfg.heartbeat_minutes):
            return
        self._last_heartbeat = now
        self._notify(
            f"❤️ Бот жив\n"
            f"Баланс: {account.balance:.2f} | Экв.: {account.equity:.2f}\n"
            f"День: {status.daily_pnl_pct:+.2f}% | Всего: {status.total_pnl_pct:+.2f}%"
        )

    def _notify(self, text: str, silent: bool = False) -> None:
        if self.tg.enabled:
            self.tg.send(text, silent=silent)

    def _save_state(self) -> None:
        self.state.update({
            "version": self.STATE_VERSION,
            "guard": self.guard.to_dict(),
            "symbol": self.cfg.symbol,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "model": self.model_info or self.state.get("model"),
        })
        self.state_store.save(self.state)

    def status_report(self) -> str:
        account = self.broker.account()
        if account is None:
            return "Нет данных счёта (терминал/логин?)"
        status = self.guard.evaluate(account.balance, account.equity)
        positions = self.broker.positions()
        lines = [
            f"Счёт {account.login} @ {account.server}",
            f"Баланс {account.balance:.2f} {account.currency} | "
            f"Эквити {account.equity:.2f} | Свободная маржа {account.margin_free:.2f}",
            f"День {status.daily_pnl_pct:+.2f}% | Всего {status.total_pnl_pct:+.2f}% | "
            f"Сделок сегодня {status.trades_today}",
            f"Статус: {'можно торговать' if status.allowed else 'заблокировано — ' + status.reason}",
            f"Открытых позиций: {len(positions)}",
        ]
        for pos in positions:
            lines.append(f"  #{pos.ticket} {'BUY' if pos.type == self._mt5_buy() else 'SELL'} "
                         f"{pos.volume:.2f} @ {pos.price_open:.5f} "
                         f"SL {pos.sl:.5f} TP {pos.tp:.5f} P/L {pos.profit:+.2f}")
        if self.model_info:
            lines.append(f"Модель: AUC {self.model_info.get('auc', float('nan')):.3f}, "
                         f"порог {self.gate_probability:.2f}, "
                         f"сетапов {self.model_info.get('samples')}")
        return "\n".join(lines)


# =====================================================================
# CLI
# =====================================================================
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FTMO trading bot v3")
    parser.add_argument("--config", default=None, help="путь к JSON-конфигу")
    parser.add_argument("--dry-run", action="store_true", help="без реальных ордеров")
    parser.add_argument("--once", action="store_true", help="один шаг цикла и выход")
    parser.add_argument("--status", action="store_true", help="показать состояние и выйти")
    parser.add_argument("--train", action="store_true", help="переобучить модель")
    parser.add_argument("--backtest", action="store_true", help="бэктест по истории MT5")
    parser.add_argument("--months", type=int, default=12, help="глубина бэктеста, мес.")
    parser.add_argument("--balance", type=float, default=100000.0, help="стартовый баланс бэктеста")
    parser.add_argument("--no-model", action="store_true", help="бэктест без вероятностного фильтра")
    parser.add_argument("--walk-forward", action="store_true", help="бэктест по фолдам")
    parser.add_argument("--spread", type=float, default=None, help="спред в пунктах для бэктеста")
    return parser


def _run_backtest(bot: FTMOBot, args: argparse.Namespace) -> None:
    cfg = bot.cfg
    bars = max(600, int(args.months * 30 * 24))
    bot.log.info("Загружаю историю: %s баров H1 (~%s мес.)", bars, args.months)
    frame = bot._history_frame(bars)
    bot.log.info("Баров: %d | период %s — %s", len(frame), frame["time"].iloc[0], frame["time"].iloc[-1])

    model = None
    if cfg.use_forecaster and not args.no_model:
        pos = frame.reset_index(drop=True)
        candidates = bot.strategy.candidates(pos)
        dataset = fc.build_dataset(pos, candidates, cfg)
        if len(dataset.y) >= cfg.model_min_samples:
            model = fc.ForecastModel().fit(dataset)
            bot.log.info("Модель для бэктеста обучена на %d сетапах", len(dataset.y))
            folds = fc.walk_forward(dataset, cfg, folds=cfg.walk_forward_folds)
            summary = fc.walk_forward_summary(folds)
            bot.log.info("Walk-forward модели: AUC %.3f, accuracy %.3f, порог %.2f",
                         summary.get("auc", float("nan")),
                         summary.get("accuracy", float("nan")),
                         summary.get("threshold", cfg.min_probability))
        else:
            bot.log.warning("Мало сетапов для модели (%d) — бэктест без фильтра", len(dataset.y))

    symbol = SymbolModel()
    spec = bot.broker.spec()
    if spec is not None:
        symbol = SymbolModel(point=spec.point, tick_size=spec.tick_size,
                             tick_value=spec.tick_value, volume_min=spec.volume_min,
                             volume_step=spec.volume_step, volume_max=spec.volume_max,
                             contract_size=spec.contract_size, digits=spec.digits)
    tester = Backtester(cfg, bot.strategy, bot.log, symbol)

    result = tester.run(frame, initial_balance=args.balance, model=model,
                        spread_points=args.spread)
    print(result.format_report("БЭКТЕСТ (in-sample)"))
    if args.walk_forward:
        folds = tester.walk_forward(frame, initial_balance=args.balance,
                                    folds=4, model=None, spread_points=args.spread)
        aggregate = aggregate_results(folds, args.balance)
        for fold, fold_result in folds:
            metrics = fold_result.metrics()
            print(f"Фолд {fold}: сделок {metrics['trades']}, "
                  f"win rate {metrics['win_rate_pct']:.1f}%, "
                  f"доходность {metrics['return_pct']:+.2f}%, "
                  f"ожидание {metrics['expectancy_r']:+.2f}R")
        print("=" * 64)
        print(f"WALK-FORWARD ИТОГО: сделок {aggregate.get('trades', 0)}, "
              f"win rate {aggregate.get('win_rate_pct', 0):.1f}%, "
              f"доходность {aggregate.get('return_pct', 0):+.2f}%, "
              f"ожидание {aggregate.get('expectancy_r', 0):+.2f}R, "
              f"PF {aggregate.get('profit_factor', 0):.2f}")
        print("=" * 64)


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = BotConfig.load(args.config)
    if args.dry_run:
        cfg.dry_run = True

    bot = FTMOBot(cfg)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, bot.request_shutdown)
        except (ValueError, OSError):
            pass

    if not bot.prepare():
        return 2

    if args.status:
        print(bot.status_report())
        bot.shutdown()
        return 0

    if args.train:
        bot._train_model()
        folded = bot.state.get("model") or {}
        print(f"Модель сохранена: {cfg.model_path}")
        print(f"AUC (walk-forward): {folded.get('auc')}")
        print(f"Порог входа: {bot.gate_probability:.2f}")
        bot.shutdown()
        return 0

    if args.backtest:
        _run_backtest(bot, args)
        bot.shutdown()
        return 0

    if args.once:
        bot.step()
        print(bot.status_report())
        bot.shutdown()
        return 0

    try:
        bot.run_forever()
    except Exception as exc:  # noqa: BLE001
        bot.log.exception("Фатальная ошибка: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
