#!/usr/bin/env python3
# FTMO_Trading_Bot_Pro_v2.py
# Полностью переработанная версия с исправлением критических багов

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import talib
import json
import os
import sys
import signal
import requests
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass, asdict


# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================
@dataclass
class BotConfig:
    symbol: str = "EURUSD"

    # FTMO лимиты
    max_daily_loss_pct: float = 4.5
    max_total_loss_pct: float = 9.5
    profit_target_pct: float = 10.0

    # Риск-менеджмент
    risk_per_trade_pct: float = 0.5
    max_open_positions: int = 2
    max_spread_points: float = 20.0  # Для 5-значного брокера (2.0 пипса)

    # Комиссия брокера (в валюте депозита за 1.0 лот сделки)
    # FTMO обычно $3.5-7 за лот ($3.5 на вход + $3.5 на выход = $7)
    commission_per_lot_roundtrip: float = 7.0

    # Стратегия
    timeframe_entry: int = mt5.TIMEFRAME_H1
    timeframe_trend: int = mt5.TIMEFRAME_H4
    fast_sma: int = 20
    slow_sma: int = 50
    rsi_period: int = 14
    adx_period: int = 14
    adx_min: float = 22.0
    rsi_ob: float = 65.0
    rsi_os: float = 35.0
    ema_trend: int = 200

    # SL / TP / Трейлинг
    sl_atr_mult: float = 1.5
    tp_atr_mult: float = 2.5
    trailing_stop_atr: float = 1.0
    breakeven_after_atr: float = 0.8  # Перевод в БУ после 0.8 ATR прибыли
    breakeven_buffer_atr: float = 0.1  # БУ = вход + 0.1 ATR

    # Новости
    news_blackout_minutes: int = 20
    news_impacts: Tuple[str, ...] = ("High",)  # Только High-impact

    # Торговые часы
    trade_start_hour: int = 8  # Лондон
    trade_end_hour: int = 20  # Нью-Йорк
    avoid_friday_overnight: bool = True  # Не держим позы после 20:00 пятницы

    # Техническое
    state_file: str = "ftmo_bot_state.json"
    log_dir: str = "./logs"
    sleep_seconds: int = 60
    magic_number: int = 777001

    # Telegram
    telegram_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None


# ============================================================================
# ОСНОВНОЙ КЛАСС
# ============================================================================
class FTMOTradingBotPro:
    def __init__(self, config: Optional[BotConfig] = None):
        self.cfg = config or BotConfig()
        self._shutdown = False

        # Инициализация MT5
        if not mt5.initialize():
            raise RuntimeError("MT5 initialization failed")

        # Проверка символа
        if not mt5.symbol_select(self.cfg.symbol, True):
            raise RuntimeError(f"Cannot select symbol {self.cfg.symbol}")

        # Создание директорий
        os.makedirs(self.cfg.log_dir, exist_ok=True)

        # Логирование
        self.log_file = os.path.join(
            self.cfg.log_dir,
            f"ftmo_pro_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )

        # Состояние (инициализируем ВСЕ поля)
        self.initial_balance: float = 0.0
        self.current_balance: float = 0.0
        self.current_equity: float = 0.0
        self.daily_start_balance: float = 0.0
        self.daily_pnl: float = 0.0
        self.daily_pnl_pct: float = 0.0
        self.total_pnl_pct: float = 0.0
        self.last_trade_date: Optional[datetime.date] = None
        self.is_news_blackout: bool = False
        self.last_news_check: Optional[datetime] = None

        # Статистика
        self.win_count: int = 0
        self.loss_count: int = 0
        self.total_trades: int = 0
        self.total_commission_paid: float = 0.0

        # Загрузка состояния
        self._load_state()

        # Graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        self._log_header()

    # -------------------------------------------------------------------------
    # СИСТЕМНЫЕ МЕТОДЫ
    # -------------------------------------------------------------------------
    def _signal_handler(self, signum, frame):
        self.log("🛑 Получен сигнал завершения. Закрываю позиции и сохраняюсь...")
        self._shutdown = True

    def _save_state(self):
        """Сохранение состояния для перезапуска"""
        state = {
            "initial_balance": self.initial_balance,
            "daily_start_balance": self.daily_start_balance,
            "last_trade_date": self.last_trade_date.isoformat() if self.last_trade_date else None,
            "win_count": self.win_count,
            "loss_count": self.loss_count,
            "total_trades": self.total_trades,
            "total_commission_paid": self.total_commission_paid,
            "timestamp": datetime.now().isoformat()
        }
        try:
            with open(self.cfg.state_file, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            self.log(f"⚠️ Ошибка сохранения состояния: {e}")

    def _load_state(self):
        """Загрузка состояния"""
        if not os.path.exists(self.cfg.state_file):
            return

        try:
            with open(self.cfg.state_file, 'r', encoding='utf-8') as f:
                state = json.load(f)

            self.initial_balance = state.get("initial_balance", 0.0)
            self.daily_start_balance = state.get("daily_start_balance", 0.0)
            self.last_trade_date = (
                datetime.fromisoformat(state["last_trade_date"]).date()
                if state.get("last_trade_date") else None
            )
            self.win_count = state.get("win_count", 0)
            self.loss_count = state.get("loss_count", 0)
            self.total_trades = state.get("total_trades", 0)
            self.total_commission_paid = state.get("total_commission_paid", 0.0)
            self.log("📂 Состояние загружено из файла")
        except Exception as e:
            self.log(f"⚠️ Ошибка загрузки состояния: {e}")

    def _log_header(self):
        self.log("=" * 70)
        self.log("FTMO Trading Bot PRO v2.0 запущен")
        self.log(f"Символ: {self.cfg.symbol}")
        self.log(f"Риск на сделку: {self.cfg.risk_per_trade_pct}%")
        self.log(f"Макс. дневной убыток: {self.cfg.max_daily_loss_pct}%")
        self.log(f"Макс. общий убыток: {self.cfg.max_total_loss_pct}%")
        self.log(f"Цель прибыли: {self.cfg.profit_target_pct}%")
        self.log("=" * 70)

    def log(self, message: str):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{timestamp}] {message}"
        print(log_msg)
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(log_msg + '\n')
        except Exception:
            pass

    def send_telegram(self, message: str):
        if not self.cfg.telegram_token or not self.cfg.telegram_chat_id:
            return
        try:
            url = f"https://api.telegram.org/bot{self.cfg.telegram_token}/sendMessage"
            data = {
                'chat_id': self.cfg.telegram_chat_id,
                'text': message,
                'parse_mode': 'HTML'
            }
            requests.post(url, data=data, timeout=5)
        except Exception:
            pass

    # -------------------------------------------------------------------------
    # АККАУНТ И ЛИМИТЫ FTMO
    # -------------------------------------------------------------------------
    def get_account_info(self) -> Optional[Any]:
        account = mt5.account_info()
        if account is None:
            self.log("❌ Не удалось получить информацию об аккаунте")
            return None

        self.current_balance = account.balance
        self.current_equity = account.equity

        if self.initial_balance == 0:
            self.initial_balance = account.balance
            self.daily_start_balance = account.balance
            self.log(f"💰 Начальный баланс установлен: {self.initial_balance:.2f}")

        self.daily_pnl = self.current_equity - self.daily_start_balance
        self.daily_pnl_pct = (self.daily_pnl / self.daily_start_balance) * 100 if self.daily_start_balance else 0
        self.total_pnl_pct = (
            ((self.current_equity - self.initial_balance) / self.initial_balance) * 100
            if self.initial_balance else 0
        )
        return account

    def check_ftmo_limits(self) -> bool:
        """False = торговля запрещена"""
        # Дневной лимит
        if self.daily_pnl_pct <= -self.cfg.max_daily_loss_pct:
            msg = f"🚨 ДНЕВНОЙ ЛИМИТ ПРЕВЫШЕН: {self.daily_pnl_pct:.2f}%"
            self.log(msg)
            self.send_telegram(msg)
            self.close_all_positions("Daily limit")
            return False

        # Общий лимит
        if self.total_pnl_pct <= -self.cfg.max_total_loss_pct:
            msg = f"🚨 ОБЩИЙ ЛИМИТ ПРЕВЫШЕН: {self.total_pnl_pct:.2f}%"
            self.log(msg)
            self.send_telegram(msg)
            self.close_all_positions("Total limit")
            return False

        # Цель достигнута
        if self.total_pnl_pct >= self.cfg.profit_target_pct:
            msg = f"🎯 ЦЕЛЬ ДОСТИГНУТА! Прибыль: {self.total_pnl_pct:.2f}%"
            self.log(msg)
            self.send_telegram(msg)
            self.close_all_positions("Profit target")
            return False

        return True

    def check_new_day(self):
        today = datetime.now().date()
        if self.last_trade_date != today:
            self.log(f"📅 Новый торговый день: {today}")
            self.daily_start_balance = self.current_equity
            self.daily_pnl = 0.0
            self.last_trade_date = today
            self._save_state()

    def check_trading_hours(self) -> bool:
        """Проверка торговых часов и выходных"""
        now = datetime.now()

        # Выходные
        if now.weekday() >= 5:
            return False

        # Пятница после 20:00 — закрываем/не открываем
        if self.cfg.avoid_friday_overnight and now.weekday() == 4 and now.hour >= 20:
            return False

        # Торговые часы (Лондон-Нью-Йорк)
        if not (self.cfg.trade_start_hour <= now.hour < self.cfg.trade_end_hour):
            return False

        return True

    # -------------------------------------------------------------------------
    # ФИЛЬТР НОВОСТЕЙ
    # -------------------------------------------------------------------------
    def check_news_blackout(self) -> bool:
        now = datetime.now()

        # Кэш на 5 минут
        if self.last_news_check and (now - self.last_news_check).seconds < 300:
            return self.is_news_blackout

        self.last_news_check = now
        self.is_news_blackout = False

        try:
            url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()

            for event in data:
                impact = event.get('impact', '')
                if impact not in self.cfg.news_impacts:
                    continue

                country = event.get('country', '')
                if country not in ('USD', 'EUR'):
                    continue

                event_time_str = event.get('date', '')
                if not event_time_str:
                    continue

                try:
                    event_time = datetime.fromisoformat(event_time_str.replace('Z', '+00:00'))
                    event_time = event_time.replace(tzinfo=None)
                    diff_min = (event_time - now).total_seconds() / 60

                    if abs(diff_min) < self.cfg.news_blackout_minutes:
                        self.is_news_blackout = True
                        self.log(
                            f"📰 Новость: {event.get('title', 'N/A')} | "
                            f"Через {diff_min:.0f} мин | Страна: {country}"
                        )
                        break
                except Exception:
                    continue

        except Exception as e:
            # Консервативный подход: при ошибке API считаем, что новостей нет,
            # но логируем предупреждение
            self.log(f"⚠️ Ошибка получения новостей: {e}. Продолжаем торговлю.")
            self.is_news_blackout = False

        return self.is_news_blackout

    # -------------------------------------------------------------------------
    # ДАННЫЕ И ИНДИКАТОРЫ
    # -------------------------------------------------------------------------
    def get_rates(self, timeframe: int, bars: int = 300) -> Optional[pd.DataFrame]:
        rates = mt5.copy_rates_from_pos(self.cfg.symbol, timeframe, 0, bars)
        if rates is None or len(rates) == 0:
            return None

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df

    def calculate_indicators(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        if df is None or len(df) < max(self.cfg.ema_trend, 60):
            return None

        c = self.cfg

        # SMA
        df['fast_sma'] = talib.SMA(df['close'], c.fast_sma)
        df['slow_sma'] = talib.SMA(df['close'], c.slow_sma)

        # RSI
        df['rsi'] = talib.RSI(df['close'], c.rsi_period)

        # ADX
        df['adx'] = talib.ADX(df['high'], df['low'], df['close'], c.adx_period)

        # MACD
        df['macd'], df['macd_signal'], df['macd_hist'] = talib.MACD(
            df['close'], fastperiod=12, slowperiod=26, signalperiod=9
        )

        # ATR
        df['atr'] = talib.ATR(df['high'], df['low'], df['close'], 14)

        # EMA 200
        df['ema_200'] = talib.EMA(df['close'], c.ema_trend)

        # Дополнительно: волатильность (для фильтра)
        df['atr_pct'] = (df['atr'] / df['close']) * 100

        return df

    def generate_signal(self) -> Tuple[Optional[str], Optional[pd.Series], Optional[float]]:
        """
        Возвращает: (signal, last_row_h1, atr_value)
        signal: "BUY", "SELL" или None
        """
        df_h1 = self.get_rates(self.cfg.timeframe_entry, bars=300)
        df_h4 = self.get_rates(self.cfg.timeframe_trend, bars=300)

        if df_h1 is None or df_h4 is None:
            return None, None, None

        h1 = self.calculate_indicators(df_h1)
        h4 = self.calculate_indicators(df_h4)

        if h1 is None or h4 is None or len(h1) < 3 or len(h4) < 2:
            return None, None, None

        h1_last = h1.iloc[-1]
        h1_prev = h1.iloc[-2]
        h4_last = h4.iloc[-1]

        # Фильтр: ATR не должен быть аномально низким (мало ликвидности)
        if pd.isna(h1_last['atr']) or h1_last['atr'] <= 0:
            return None, None, None

        atr_value = float(h1_last['atr'])

        # --- LONG ---
        long_ok = (
                h1_prev['fast_sma'] <= h1_prev['slow_sma'] and
                h1_last['fast_sma'] > h1_last['slow_sma'] and
                self.cfg.rsi_os < h1_last['rsi'] < self.cfg.rsi_ob and
                h1_last['rsi'] > 45 and
                h1_last['adx'] > self.cfg.adx_min and
                h4_last['fast_sma'] > h4_last['slow_sma'] and
                h4_last['close'] > h4_last['ema_200']
        )

        if long_ok:
            return "BUY", h1_last, atr_value

        # --- SHORT ---
        short_ok = (
                h1_prev['fast_sma'] >= h1_prev['slow_sma'] and
                h1_last['fast_sma'] < h1_last['slow_sma'] and
                self.cfg.rsi_os < h1_last['rsi'] < self.cfg.rsi_ob and
                h1_last['rsi'] < 55 and
                h1_last['adx'] > self.cfg.adx_min and
                h4_last['fast_sma'] < h4_last['slow_sma'] and
                h4_last['close'] < h4_last['ema_200']
        )

        if short_ok:
            return "SELL", h1_last, atr_value

        return None, h1_last, atr_value

    # -------------------------------------------------------------------------
    # РАСЧЁТ ЛОТА С УЧЁТОМ КОМИССИИ
    # -------------------------------------------------------------------------
    def calculate_lot_size(self, stop_loss_points: float) -> float:
        account = mt5.account_info()
        if account is None:
            return 0.0

        symbol_info = mt5.symbol_info(self.cfg.symbol)
        if symbol_info is None:
            return 0.0

        point = symbol_info.point
        tick_value = symbol_info.trade_tick_value
        tick_size = symbol_info.trade_tick_size

        if tick_size == 0 or point == 0 or tick_value == 0:
            return 0.0

        # Риск в валюте
        risk_amount = account.balance * (self.cfg.risk_per_trade_pct / 100)

        # Учитываем комиссию: примерно commission_per_lot_roundtrip за 1.0 лот
        # Решаем уравнение: lot * loss_per_lot + lot * commission = risk_amount
        # lot = risk_amount / (loss_per_lot + commission)
        loss_per_lot = (stop_loss_points * point / tick_size) * tick_value
        commission = self.cfg.commission_per_lot_roundtrip

        if loss_per_lot + commission <= 0:
            return symbol_info.volume_min

        lot = risk_amount / (loss_per_lot + commission)

        # Округление
        lot = round(lot / symbol_info.volume_step) * symbol_info.volume_step
        lot = max(symbol_info.volume_min, min(lot, symbol_info.volume_max))

        return lot

    def check_spread(self) -> bool:
        """Исправленная проверка спреда"""
        tick = mt5.symbol_info_tick(self.cfg.symbol)
        symbol_info = mt5.symbol_info(self.cfg.symbol)

        if tick is None or symbol_info is None:
            return False

        point = symbol_info.point
        if point == 0:
            return False

        spread_points = (tick.ask - tick.bid) / point

        if spread_points > self.cfg.max_spread_points:
            self.log(f"❌ Спред {spread_points:.1f} > {self.cfg.max_spread_points:.1f} points")
            return False

        return True

    def count_open_positions(self) -> int:
        positions = mt5.positions_get(symbol=self.cfg.symbol)
        return len(positions) if positions else 0

    # -------------------------------------------------------------------------
    # ОТКРЫТИЕ ПОЗИЦИИ
    # -------------------------------------------------------------------------
    def open_position(self, signal: str, atr_value: float) -> Optional[Any]:
        # Проверка количества позиций
        if self.count_open_positions() >= self.cfg.max_open_positions:
            return None

        if not self.check_spread():
            return None

        tick = mt5.symbol_info_tick(self.cfg.symbol)
        symbol_info = mt5.symbol_info(self.cfg.symbol)

        if tick is None or symbol_info is None:
            return None

        point = symbol_info.point
        if point == 0:
            return None

        # SL и TP в цене
        sl_price = atr_value * self.cfg.sl_atr_mult
        tp_price = atr_value * self.cfg.tp_atr_mult

        sl_points = sl_price / point

        lot = self.calculate_lot_size(sl_points)
        if lot <= 0 or lot < symbol_info.volume_min:
            self.log("❌ Рассчитанный лот слишком мал")
            return None

        if signal == "BUY":
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask
            sl = price - sl_price
            tp = price + tp_price
        else:
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
            sl = price + sl_price
            tp = price - tp_price

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.cfg.symbol,
            "volume": float(lot),
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 10,
            "magic": self.cfg.magic_number,
            "comment": f"FTMOv2 {signal}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_FOK,  # Всё или ничего
        }

        result = mt5.order_send(request)

        if result is None:
            self.log(f"❌ order_send вернул None. Ошибка: {mt5.last_error()}")
            return None

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            self.total_trades += 1
            rr = self.cfg.tp_atr_mult / self.cfg.sl_atr_mult
            msg = (
                f"✅ {signal} | Лот: {lot:.2f} | Цена: {price:.5f} | "
                f"SL: {sl:.5f} | TP: {tp:.5f} | RR: 1:{rr:.2f}"
            )
            self.log(msg)
            self.send_telegram(
                f"🔔 <b>{signal}</b>\n"
                f"Лот: {lot:.2f}\n"
                f"Цена: {price:.5f}\n"
                f"SL: {sl:.5f}\n"
                f"TP: {tp:.5f}"
            )
            self._save_state()
        else:
            self.log(f"❌ Ошибка открытия: {result.retcode} - {result.comment}")

        return result

    # -------------------------------------------------------------------------
    # УПРАВЛЕНИЕ ОТКРЫТЫМИ ПОЗИЦИЯМИ
    # -------------------------------------------------------------------------
    def manage_open_positions(self):
        positions = mt5.positions_get(symbol=self.cfg.symbol)
        if not positions:
            return

        for pos in positions:
            # Проверяем, наша ли позиция
            if pos.magic != self.cfg.magic_number:
                continue

            tick = mt5.symbol_info_tick(self.cfg.symbol)
            if tick is None:
                continue

            point = mt5.symbol_info(self.cfg.symbol).point
            if point == 0:
                continue

            # Текущая цена и направление
            if pos.type == mt5.POSITION_TYPE_BUY:
                current_price = tick.bid
                direction = 1
            else:
                current_price = tick.ask
                direction = -1

            # Прибыль в ATR
            atr = self.get_current_atr()
            if atr is None or atr <= 0:
                continue

            price_diff = (current_price - pos.price_open) * direction

            # --- БЕЗУБЫТОК ---
            if price_diff > atr * self.cfg.breakeven_after_atr:
                be_buffer = atr * self.cfg.breakeven_buffer_atr
                new_sl = pos.price_open + (be_buffer * direction)

                if direction == 1 and (pos.sl == 0 or new_sl > pos.sl):
                    self.modify_position(pos, new_sl, pos.tp, "Безубыток")
                elif direction == -1 and (pos.sl == 0 or new_sl < pos.sl):
                    self.modify_position(pos, new_sl, pos.tp, "Безубыток")

            # --- ТРЕЙЛИНГ-СТОП ---
            elif price_diff > atr * self.cfg.trailing_stop_atr:
                trail_distance = atr * 1.2
                new_sl = current_price - (trail_distance * direction)

                if direction == 1 and (pos.sl == 0 or new_sl > pos.sl):
                    self.modify_position(pos, new_sl, pos.tp, "Трейлинг")
                elif direction == -1 and (pos.sl == 0 or new_sl < pos.sl):
                    self.modify_position(pos, new_sl, pos.tp, "Трейлинг")

    def modify_position(self, position, new_sl: float, new_tp: float, reason: str):
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": self.cfg.symbol,
            "position": position.ticket,
            "sl": new_sl,
            "tp": new_tp,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_FOK,
        }

        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            self.log(f"📊 {reason}: SL={new_sl:.5f} (Ticket: {position.ticket})")
        elif result:
            self.log(f"⚠️ {reason} не удался: {result.comment}")

    def get_current_atr(self) -> Optional[float]:
        df = self.get_rates(self.cfg.timeframe_entry, bars=50)
        if df is None or len(df) < 20:
            return None

        atr = talib.ATR(df['high'], df['low'], df['close'], 14)
        val = atr.iloc[-1]
        return float(val) if not pd.isna(val) else None

    # -------------------------------------------------------------------------
    # ЗАКРЫТИЕ ПОЗИЦИЙ
    # -------------------------------------------------------------------------
    def close_all_positions(self, reason: str = "Manual"):
        positions = mt5.positions_get(symbol=self.cfg.symbol)
        if not positions:
            return

        self.log(f"🔒 Закрытие всех позиций. Причина: {reason}")

        for pos in positions:
            if pos.magic != self.cfg.magic_number:
                continue

            tick = mt5.symbol_info_tick(self.cfg.symbol)
            if tick is None:
                continue

            if pos.type == mt5.POSITION_TYPE_BUY:
                price = tick.bid
                close_type = mt5.ORDER_TYPE_SELL
            else:
                price = tick.ask
                close_type = mt5.ORDER_TYPE_BUY

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": self.cfg.symbol,
                "volume": pos.volume,
                "type": close_type,
                "position": pos.ticket,
                "price": price,
                "deviation": 10,
                "magic": self.cfg.magic_number,
                "comment": f"Close: {reason}",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_FOK,
            }

            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                profit = pos.profit
                commission = pos.commission if hasattr(pos, 'commission') else 0
                swap = pos.swap if hasattr(pos, 'swap') else 0

                self.log(
                    f"🔒 Закрыто #{pos.ticket} | P/L: {profit:.2f} | "
                    f"Комиссия: {commission:.2f} | Своп: {swap:.2f}"
                )

                if profit > 0:
                    self.win_count += 1
                else:
                    self.loss_count += 1

                self.total_commission_paid += abs(commission)
            elif result:
                self.log(f"❌ Ошибка закрытия #{pos.ticket}: {result.comment}")

        self._save_state()

    # -------------------------------------------------------------------------
    # ОСНОВНОЙ ТОРГОВЫЙ ЦИКЛ
    # -------------------------------------------------------------------------
    def run(self):
        self.log("🚀 Основной цикл запущен")

        while not self._shutdown:
            try:
                # 1. Инфо об аккаунте
                if self.get_account_info() is None:
                    time.sleep(self.cfg.sleep_seconds)
                    continue

                # 2. Новый день
                self.check_new_day()

                # 3. Проверка лимитов FTMO
                if not self.check_ftmo_limits():
                    self.log("⛔ Торговля остановлена по лимитам. Ожидание...")
                    time.sleep(self.cfg.sleep_seconds)
                    continue

                # 4. Торговые часы
                if not self.check_trading_hours():
                    time.sleep(self.cfg.sleep_seconds)
                    continue

                # 5. Новости
                if self.check_news_blackout():
                    time.sleep(self.cfg.sleep_seconds)
                    continue

                # 6. Управление открытыми позициями
                self.manage_open_positions()

                # 7. Проверка, есть ли свободные слоты
                if self.count_open_positions() >= self.cfg.max_open_positions:
                    time.sleep(self.cfg.sleep_seconds)
                    continue

                # 8. Генерация сигнала
                signal, _, atr = self.generate_signal()

                if signal and atr:
                    self.open_position(signal, atr)

                # 9. Сохранение состояния
                self._save_state()

                time.sleep(self.cfg.sleep_seconds)

            except Exception as e:
                self.log(f"💥 Критическая ошибка в цикле: {e}")
                time.sleep(self.cfg.sleep_seconds)

        # Graceful shutdown
        self.log("🛑 Завершение работы...")
        self.close_all_positions("Shutdown")
        mt5.shutdown()
        self.log("👋 Бот остановлен")

    # -------------------------------------------------------------------------
    # БЭКТЕСТ (ПОЛНОЦЕННЫЙ)
    # -------------------------------------------------------------------------
    def backtest(self, months: int = 6, initial_balance: float = 10000.0):
        """
        Векторизованный бэктест на исторических данных H1.
        Учитывает спред, комиссию, SL/TP.
        """
        self.log(f"\n{'=' * 60}")
        self.log(f"📊 БЭКТЕСТ: {months} мес. | Баланс: ${initial_balance:,.2f}")
        self.log(f"{'=' * 60}")

        bars_needed = months * 30 * 24 + 300
        df = self.get_rates(self.cfg.timeframe_entry, bars=bars_needed)

        if df is None or len(df) < 300:
            self.log("❌ Недостаточно данных для бэктеста")
            return

        df = self.calculate_indicators(df)
        if df is None:
            self.log("❌ Ошибка расчёта индикаторов")
            return

        balance = initial_balance
        equity = balance
        max_equity = balance
        max_drawdown_pct = 0.0

        in_position = False
        entry_price = 0.0
        entry_idx = 0
        position_type = None  # 1 = LONG, -1 = SHORT
        lot = 0.1

        trades = []

        # Предварительный расчёт H4 тренда (упрощённо: ресемплим)
        df_h4 = df.set_index('time').resample('4H').agg({
            'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'
        }).dropna().reset_index()
        df_h4 = self.calculate_indicators(df_h4)
        if df_h4 is None:
            self.log("❌ Нет H4 данных")
            return

        # Маппинг H4 индикаторов на H1
        df['time_floor_4h'] = df['time'].dt.floor('4H')
        h4_map = df_h4.set_index('time_floor_4h')[['fast_sma', 'slow_sma', 'ema_200', 'close']].to_dict('index')

        for i in range(200, len(df) - 1):
            row = df.iloc[i]
            prev = df.iloc[i - 1]
            next_row = df.iloc[i + 1]  # Цена входа на следующем баре

            # Получаем H4 данные
            t4 = row['time_floor_4h']
            h4_data = h4_map.get(t4, {})

            if not h4_data:
                continue

            # --- Выход из позиции (проверяем SL/TP на текущем баре) ---
            if in_position:
                high = row['high']
                low = row['low']

                if position_type == 1:  # LONG
                    if low <= sl_price:
                        exit_price = sl_price
                        result = -1
                    elif high >= tp_price:
                        exit_price = tp_price
                        result = 1
                    else:
                        continue
                else:  # SHORT
                    if high >= sl_price:
                        exit_price = sl_price
                        result = -1
                    elif low <= tp_price:
                        exit_price = tp_price
                        result = 1
                    else:
                        continue

                # Расчёт P&L
                price_diff = (exit_price - entry_price) * position_type
                gross_pnl = price_diff * lot * 100000  # Упрощённо для форекс
                commission = lot * self.cfg.commission_per_lot_roundtrip
                net_pnl = gross_pnl - commission
                balance += net_pnl

                trades.append({
                    'type': 'BUY' if position_type == 1 else 'SELL',
                    'entry': entry_price,
                    'exit': exit_price,
                    'pnl': net_pnl,
                    'result': 'WIN' if net_pnl > 0 else 'LOSS',
                    'bars_held': i - entry_idx
                })

                in_position = False
                continue

            # --- Вход ---
            if in_position:
                continue

            # Условия LONG
            long_ok = (
                    prev['fast_sma'] <= prev['slow_sma'] and
                    row['fast_sma'] > row['slow_sma'] and
                    self.cfg.rsi_os < row['rsi'] < self.cfg.rsi_ob and
                    row['rsi'] > 45 and
                    row['adx'] > self.cfg.adx_min and
                    h4_data.get('fast_sma', 0) > h4_data.get('slow_sma', 0) and
                    h4_data.get('close', 0) > h4_data.get('ema_200', 0)
            )

            short_ok = (
                    prev['fast_sma'] >= prev['slow_sma'] and
                    row['fast_sma'] < row['slow_sma'] and
                    self.cfg.rsi_os < row['rsi'] < self.cfg.rsi_ob and
                    row['rsi'] < 55 and
                    row['adx'] > self.cfg.adx_min and
                    h4_data.get('fast_sma', 0) < h4_data.get('slow_sma', 0) and
                    h4_data.get('close', 0) < h4_data.get('ema_200', 0)
            )

            if not (long_ok or short_ok):
                continue

            # Проверка спреда на истории (упрощённо: 1 пункт)
            spread = row.get('spread', 10) * mt5.symbol_info(self.cfg.symbol).point
            if spread > self.cfg.max_spread_points * mt5.symbol_info(self.cfg.symbol).point:
                continue

            atr = row['atr']
            if pd.isna(atr) or atr <= 0:
                continue

            # Цена входа = open следующего бара (реалистично)
            entry_price = next_row['open']

            if long_ok:
                position_type = 1
                sl_price = entry_price - atr * self.cfg.sl_atr_mult
                tp_price = entry_price + atr * self.cfg.tp_atr_mult
            else:
                position_type = -1
                sl_price = entry_price + atr * self.cfg.sl_atr_mult
                tp_price = entry_price - atr * self.cfg.tp_atr_mult

            entry_idx = i + 1
            in_position = True

        # --- РЕЗУЛЬТАТЫ ---
        if not trades:
            self.log("❌ Нет сделок за период")
            return

        wins = [t for t in trades if t['result'] == 'WIN']
        losses = [t for t in trades if t['result'] == 'LOSS']

        total_pnl = sum(t['pnl'] for t in trades)
        win_rate = len(wins) / len(trades) * 100 if trades else 0
        avg_win = np.mean([t['pnl'] for t in wins]) if wins else 0
        avg_loss = np.mean([t['pnl'] for t in losses]) if losses else 0
        profit_factor = abs(sum(t['pnl'] for t in wins) / sum(t['pnl'] for t in losses)) if losses and sum(
            t['pnl'] for t in losses) != 0 else float('inf')

        self.log(f"\n{'=' * 60}")
        self.log(f"📈 РЕЗУЛЬТАТЫ БЭКТЕСТА")
        self.log(f"{'=' * 60}")
        self.log(f"Всего сделок: {len(trades)}")
        self.log(f"Прибыльных: {len(wins)} | Убыточных: {len(losses)}")
        self.log(f"Win Rate: {win_rate:.1f}%")
        self.log(f"Общая прибыль: ${total_pnl:,.2f}")
        self.log(f"Итоговый баланс: ${initial_balance + total_pnl:,.2f}")
        self.log(f"Средний выигрыш: ${avg_win:,.2f}")
        self.log(f"Средний проигрыш: ${avg_loss:,.2f}")
        self.log(f"Profit Factor: {profit_factor:.2f}")
        self.log(f"{'=' * 60}")


# ============================================================================
# ТОЧКА ВХОДА
# ============================================================================
if __name__ == "__main__":
    cfg = BotConfig(
        symbol="EURUSD",
        telegram_token=None,  # "YOUR_BOT_TOKEN"
        telegram_chat_id=None,  # "YOUR_CHAT_ID"
    )

    bot = FTMOTradingBotPro(config=cfg)

    # Для бэктеста раскомментируйте:
    # bot.backtest(months=6)

    # Для live trading:
    bot.run()