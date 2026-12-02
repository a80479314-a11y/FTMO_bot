"""Тонкая, но надёжная обёртка над MetaTrader5.

Задачи слоя:
* подключение/переподключение к терминалу, выбор символа;
* единое представление счёта, символа и тика;
* определение времени сервера брокера (а не локального времени — это была
  одна из главных ошибок исходного бота);
* исполнение ордеров с учётом реального режима исполнения (FOK/IOC/RETURN),
  минимального уровня стопов и повторными попытками при реквотах;
* чтение баров и закрытых сделок.

Класс не торгует и не принимает решений — только транспорт.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from .config import BotConfig

#: Соответствие логических таймфреймов константам MT5 (заполняется из модуля).
_TF_ATTRS = {
    "M1": "TIMEFRAME_M1",
    "M5": "TIMEFRAME_M5",
    "M15": "TIMEFRAME_M15",
    "M30": "TIMEFRAME_M30",
    "H1": "TIMEFRAME_H1",
    "H4": "TIMEFRAME_H4",
    "D1": "TIMEFRAME_D1",
}

#: Коды, при которых имеет смысл повторить запрос.
_RETRY_RETCODES = ("REQUOTE", "PRICE_CHANGED", "PRICE_OFF", "TIMEOUT", "CONNECTION",
                   "TOO_MANY_REQUESTS")


@dataclass
class AccountSnapshot:
    login: int
    balance: float
    equity: float
    margin: float
    margin_free: float
    margin_level: float
    profit: float
    currency: str
    server: str
    leverage: int


@dataclass
class SymbolSpec:
    name: str
    digits: int
    point: float
    tick_size: float
    tick_value: float
    contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    stops_level_points: int
    freeze_level_points: int
    filling_flags: int

    def round_lot(self, lot: float) -> float:
        if self.volume_step <= 0:
            return max(self.volume_min, min(lot, self.volume_max))
        steps = round(lot / self.volume_step)
        value = steps * self.volume_step
        value = max(self.volume_min, min(value, self.volume_max))
        return round(value, 8)

    def normalize_price(self, price: float) -> float:
        return round(float(price), int(self.digits))


@dataclass
class Tick:
    bid: float
    ask: float
    time: datetime


@dataclass
class PositionView:
    ticket: int
    symbol: str
    type: int
    volume: float
    price_open: float
    price_current: float
    sl: float
    tp: float
    profit: float
    swap: float
    commission: float
    magic: int
    comment: str
    time: datetime


@dataclass
class DealView:
    ticket: int
    position_id: int
    time: datetime
    volume: float
    price: float
    profit: float
    commission: float
    swap: float
    comment: str
    magic: int
    entry: int


@dataclass
class ExecResult:
    ok: bool
    retcode: int
    comment: str
    price: float = 0.0
    volume: float = 0.0
    order: int = 0
    attempts: int = 1
    dry_run: bool = False


class Broker:
    """Обёртка MetaTrader5. Модуль можно подменить (например, тестовой заглушкой)."""

    MAX_ATTEMPTS = 3

    def __init__(self, cfg: BotConfig, logger: Optional[logging.Logger] = None,
                 mt5_module: Any = None):
        self.cfg = cfg
        self.log = logger or logging.getLogger(__name__)
        self.mt5 = mt5_module if mt5_module is not None else self._import_mt5()
        self._spec: Optional[SymbolSpec] = None
        self._utc_offset_minutes: Optional[int] = None
        self._offset_checked: Optional[datetime] = None
        self._preferred_filling: Optional[int] = None
        self.connected = False

    # ------------------------------------------------------------- соединение
    @staticmethod
    def _import_mt5() -> Any:
        import MetaTrader5 as mt5  # noqa: WPS433 (ленивый импорт ради тестов)
        return mt5

    def connect(self) -> bool:
        kwargs: Dict[str, Any] = {}
        if self.cfg.mt5_path:
            kwargs["path"] = self.cfg.mt5_path
        if self.cfg.mt5_login:
            kwargs["login"] = int(self.cfg.mt5_login)
            kwargs["password"] = self.cfg.mt5_password or ""
            kwargs["server"] = self.cfg.mt5_server or ""
        try:
            ok = self.mt5.initialize(**kwargs)
        except Exception as exc:  # noqa: BLE001
            self.log.error("Ошибка инициализации MT5: %s", exc)
            ok = False
        if not ok:
            self.log.error("Не удалось инициализировать MT5: %s", self.mt5.last_error())
            self.connected = False
            return False

        info = self.mt5.terminal_info()
        if info is None:
            self.log.error("terminal_info() вернул None: %s", self.mt5.last_error())
            self.connected = False
            return False
        if not getattr(info, "connected", False):
            self.log.warning("Терминал запущен, но нет соединения с сервером брокера")
        self.connected = True

        if not self.mt5.symbol_select(self.cfg.symbol, True):
            self.log.error("Не удалось выбрать символ %s", self.cfg.symbol)
            return False
        self._spec = self._read_spec()
        self._refresh_offset(force=True)
        self.log.info("MT5 подключён: сервер=%s, время сервера=%s (смещение UTC%+d мин)",
                      getattr(info, "company", "?"), self.server_now(), self.utc_offset_minutes())
        return True

    def ensure_connection(self) -> bool:
        """Проверяет связь и при необходимости переподключается."""
        try:
            info = self.mt5.terminal_info()
        except Exception:  # noqa: BLE001
            info = None
        if info is not None and getattr(info, "connected", True):
            self.connected = True
            return True
        self.log.warning("Соединение с MT5 потеряно — переподключаюсь")
        return self.connect()

    def shutdown(self) -> None:
        try:
            self.mt5.shutdown()
        except Exception:  # noqa: BLE001
            pass
        self.connected = False

    # ------------------------------------------------------------------ счёт
    def account(self) -> Optional[AccountSnapshot]:
        info = self.mt5.account_info()
        if info is None:
            return None
        return AccountSnapshot(
            login=int(getattr(info, "login", 0)),
            balance=float(info.balance),
            equity=float(info.equity),
            margin=float(getattr(info, "margin", 0.0)),
            margin_free=float(getattr(info, "margin_free", 0.0)),
            margin_level=float(getattr(info, "margin_level", 0.0)),
            profit=float(getattr(info, "profit", 0.0)),
            currency=str(getattr(info, "currency", "")),
            server=str(getattr(info, "server", "")),
            leverage=int(getattr(info, "leverage", 0)),
        )

    # ---------------------------------------------------------------- символ
    def _read_spec(self) -> Optional[SymbolSpec]:
        info = self.mt5.symbol_info(self.cfg.symbol)
        if info is None:
            self.log.error("symbol_info(%s) вернул None", self.cfg.symbol)
            return None
        return SymbolSpec(
            name=self.cfg.symbol,
            digits=int(info.digits),
            point=float(info.point),
            tick_size=float(getattr(info, "trade_tick_size", info.point)) or float(info.point),
            tick_value=float(getattr(info, "trade_tick_value", 0.0)),
            contract_size=float(getattr(info, "trade_contract_size", 0.0)),
            volume_min=float(info.volume_min),
            volume_max=float(info.volume_max),
            volume_step=float(info.volume_step),
            stops_level_points=int(getattr(info, "trade_stops_level", 0)),
            freeze_level_points=int(getattr(info, "trade_freeze_level", 0)),
            filling_flags=int(getattr(info, "filling_mode", 0)),
        )

    def spec(self, refresh: bool = False) -> Optional[SymbolSpec]:
        if self._spec is None or refresh:
            self._spec = self._read_spec()
        return self._spec

    def tick(self) -> Optional[Tick]:
        tick = self.mt5.symbol_info_tick(self.cfg.symbol)
        if tick is None or tick.bid <= 0 or tick.ask <= 0:
            return None
        return Tick(bid=float(tick.bid), ask=float(tick.ask),
                    time=datetime.fromtimestamp(int(tick.time), tz=timezone.utc))

    def refresh_rates_ready(self) -> None:
        """Заставляет терминал догрузить историю символа (не критично)."""
        try:
            self.mt5.symbol_select(self.cfg.symbol, True)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ время
    def _refresh_offset(self, force: bool = False) -> None:
        now_utc = datetime.now(timezone.utc)
        if not force and self._offset_checked and now_utc - self._offset_checked < timedelta(hours=12):
            return
        tick = self.tick()
        offset: Optional[int] = None
        if tick is not None:
            # Отбрасываем «протухший» тик выходного дня: он старше 2 часов.
            age = now_utc - tick.time
            if age < timedelta(hours=2):
                seconds = (tick.time - now_utc).total_seconds()
                offset = int(round(seconds / 900.0) * 15)  # кратно 15 минутам
        if offset is None and self._utc_offset_minutes is not None:
            return
        self._utc_offset_minutes = offset if offset is not None else 0
        self._offset_checked = now_utc

    def utc_offset_minutes(self) -> int:
        self._refresh_offset()
        return int(self._utc_offset_minutes or 0)

    def server_now(self) -> datetime:
        """Текущее время сервера брокера (naive, как в барах MT5)."""
        utc_now = datetime.now(timezone.utc)
        return (utc_now + timedelta(minutes=self.utc_offset_minutes())).replace(tzinfo=None)

    # ------------------------------------------------------------------ бары
    def _tf_id(self, timeframe: str) -> int:
        attr = _TF_ATTRS.get(timeframe.upper())
        if attr is None:
            raise ValueError(f"Неподдерживаемый таймфрейм: {timeframe}")
        return int(getattr(self.mt5, attr))

    def rates(self, timeframe: str, bars: int) -> Optional[pd.DataFrame]:
        raw = self.mt5.copy_rates_from_pos(self.cfg.symbol, self._tf_id(timeframe), 0, int(bars))
        if raw is None or len(raw) == 0:
            self.log.warning("Нет данных %s %s (%s баров): %s",
                             self.cfg.symbol, timeframe, bars, self.mt5.last_error())
            return None
        df = pd.DataFrame(raw)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        if "spread" in df.columns:
            df["spread_points"] = df["spread"].astype(float)
        else:
            df["spread_points"] = 0.0
        for column in ("open", "high", "low", "close"):
            df[column] = df[column].astype(float)
        if "tick_volume" not in df.columns:
            df["tick_volume"] = 0.0
        df["tick_volume"] = df["tick_volume"].astype(float)
        return df.sort_values("time").reset_index(drop=True)

    # -------------------------------------------------------------- позиции
    @staticmethod
    def _to_position_view(pos: Any) -> PositionView:
        return PositionView(
            ticket=int(pos.ticket),
            symbol=str(pos.symbol),
            type=int(pos.type),
            volume=float(pos.volume),
            price_open=float(pos.price_open),
            price_current=float(getattr(pos, "price_current", 0.0)),
            sl=float(pos.sl),
            tp=float(pos.tp),
            profit=float(pos.profit),
            swap=float(getattr(pos, "swap", 0.0)),
            commission=float(getattr(pos, "commission", 0.0)),
            magic=int(getattr(pos, "magic", 0)),
            comment=str(getattr(pos, "comment", "")),
            time=datetime.fromtimestamp(int(getattr(pos, "time", 0)), tz=timezone.utc),
        )

    def positions(self, magic_only: bool = True) -> List[PositionView]:
        raw = self.mt5.positions_get(symbol=self.cfg.symbol)
        if not raw:
            return []
        views = [self._to_position_view(p) for p in raw]
        if magic_only:
            views = [p for p in views if p.magic == self.cfg.magic]
        return views

    def closed_deals(self, since: datetime) -> List[DealView]:
        date_from = since.astimezone(timezone.utc) if since.tzinfo else since.replace(tzinfo=timezone.utc)
        date_to = datetime.now(timezone.utc) + timedelta(days=1)
        raw = self.mt5.history_deals_get(date_from, date_to)
        if not raw:
            return []
        deals: List[DealView] = []
        for deal in raw:
            if int(getattr(deal, "magic", 0)) != self.cfg.magic:
                continue
            deals.append(DealView(
                ticket=int(deal.ticket),
                position_id=int(getattr(deal, "position_id", 0)),
                time=datetime.fromtimestamp(int(deal.time), tz=timezone.utc),
                volume=float(getattr(deal, "volume", 0.0)),
                price=float(getattr(deal, "price", 0.0)),
                profit=float(getattr(deal, "profit", 0.0)),
                commission=float(getattr(deal, "commission", 0.0)),
                swap=float(getattr(deal, "swap", 0.0)),
                comment=str(getattr(deal, "comment", "")),
                magic=int(getattr(deal, "magic", 0)),
                entry=int(getattr(deal, "entry", -1)),
            ))
        return deals

    # ------------------------------------------------------------ исполнение
    def _filling_candidates(self) -> List[int]:
        spec = self.spec()
        flags = spec.filling_flags if spec else 0
        fok = int(getattr(self.mt5, "ORDER_FILLING_FOK", 0))
        ioc = int(getattr(self.mt5, "ORDER_FILLING_IOC", 1))
        ret = int(getattr(self.mt5, "ORDER_FILLING_RETURN", 2))
        options: List[int] = []
        if flags & 1:
            options.append(fok)
        if flags & 2:
            options.append(ioc)
        if not options:
            options = [ioc, fok]
        for candidate in (ioc, fok, ret):
            if candidate not in options:
                options.append(candidate)
        return options

    def _ordered_fillings(self) -> List[int]:
        """Режимы исполнения, начиная с того, который сработал в прошлый раз."""
        options = self._filling_candidates()
        preferred = self._preferred_filling
        if preferred in options:
            index = options.index(preferred)
            return options[index:] + options[:index]
        return options

    def _retry_codes(self) -> set:
        values = set()
        for suffix in _RETRY_RETCODES:
            code = getattr(self.mt5, f"TRADE_RETCODE_{suffix}", None)
            if code is not None:
                values.add(int(code))
        return values

    def _check_stops(self, price: float, sl: float, tp: float) -> tuple:
        """Приводит SL/TP к минимально допустимому уровню стопов брокера."""
        spec = self.spec()
        if spec is None:
            return spec, sl, tp
        min_distance = spec.stops_level_points * spec.point
        if min_distance <= 0:
            return spec, sl, tp
        if sl > 0:
            if abs(price - sl) < min_distance:
                sl = price - min_distance if sl < price else price + min_distance
        if tp > 0:
            if abs(tp - price) < min_distance:
                tp = price + min_distance if tp > price else price - min_distance
        return spec, spec.normalize_price(sl), spec.normalize_price(tp)

    def open_market(self, direction: int, lot: float, sl: float, tp: float,
                    comment: str = "") -> ExecResult:
        """Открывает рыночную позицию. direction: +1 покупка, -1 продажа."""
        spec = self.spec(refresh=True)
        tick = self.tick()
        if spec is None or tick is None:
            return ExecResult(False, -1, "нет данных символа/тика")
        if lot <= 0:
            return ExecResult(False, -1, "объём <= 0")

        volume = spec.round_lot(lot)
        is_buy = direction > 0
        order_type = int(getattr(self.mt5, "ORDER_TYPE_BUY" if is_buy else "ORDER_TYPE_SELL"))
        fillings = self._ordered_fillings()
        last_error = "нет попыток"
        last_retcode = -1

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            tick = self.tick()
            if tick is None:
                return ExecResult(False, -1, "нет тика")
            price = tick.ask if is_buy else tick.bid
            _, sl_adj, tp_adj = self._check_stops(price, sl, tp)
            filling = fillings[min(attempt - 1, len(fillings) - 1)]
            request = {
                "action": int(getattr(self.mt5, "TRADE_ACTION_DEAL")),
                "symbol": self.cfg.symbol,
                "volume": float(volume),
                "type": order_type,
                "price": float(spec.normalize_price(price)),
                "sl": float(sl_adj),
                "tp": float(tp_adj),
                "deviation": int(self.cfg.deviation_points),
                "magic": int(self.cfg.magic),
                "comment": comment[:31],
                "type_time": int(getattr(self.mt5, "ORDER_TIME_GTC", 0)),
                "type_filling": int(filling),
            }
            result = self.mt5.order_send(request)
            if result is None:
                last_error = f"order_send=None, {self.mt5.last_error()}"
                continue

            retcode = int(result.retcode)
            last_retcode = retcode
            done = int(getattr(self.mt5, "TRADE_RETCODE_DONE", 10009))
            partial = int(getattr(self.mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010))
            if retcode in (done, partial):
                self._preferred_filling = filling
                filled = float(getattr(result, "volume", volume) or volume)
                return ExecResult(True, retcode, str(getattr(result, "comment", "")),
                                  price=float(getattr(result, "price", price) or price),
                                  volume=filled,
                                  order=int(getattr(result, "order", 0) or 0),
                                  attempts=attempt)
            last_error = f"{retcode}: {getattr(result, 'comment', '')}"
            invalid_fill = int(getattr(self.mt5, "TRADE_RETCODE_INVALID_FILL", 10030))
            invalid_stops = int(getattr(self.mt5, "TRADE_RETCODE_INVALID_STOPS", 10016))
            if retcode == invalid_fill:
                self.log.debug("FOK/IOC не подошёл, меняю режим исполнения")
                continue
            if retcode == invalid_stops:
                _, sl, tp = self._check_stops(price, sl, tp)
                continue
            if retcode in self._retry_codes():
                continue
            break

        return ExecResult(False, last_retcode, last_error)

    def modify_sl(self, ticket: int, sl: float, tp: float) -> ExecResult:
        spec = self.spec()
        if spec is None:
            return ExecResult(False, -1, "нет данных символа")
        request = {
            "action": int(getattr(self.mt5, "TRADE_ACTION_SLTP")),
            "symbol": self.cfg.symbol,
            "position": int(ticket),
            "sl": float(spec.normalize_price(sl)),
            "tp": float(spec.normalize_price(tp)),
            "magic": int(self.cfg.magic),
        }
        result = self.mt5.order_send(request)
        if result is None:
            return ExecResult(False, -1, f"order_send=None, {self.mt5.last_error()}")
        done = int(getattr(self.mt5, "TRADE_RETCODE_DONE", 10009))
        ok = int(result.retcode) == done
        return ExecResult(ok, int(result.retcode), str(getattr(result, "comment", "")))

    def close_position(self, position: PositionView, volume: Optional[float] = None,
                       comment: str = "close") -> ExecResult:
        spec = self.spec()
        if spec is None:
            return ExecResult(False, -1, "нет данных символа")
        volume = float(volume or position.volume)
        is_buy = position.type == int(getattr(self.mt5, "POSITION_TYPE_BUY", 0))
        close_type = int(getattr(self.mt5, "ORDER_TYPE_SELL" if is_buy else "ORDER_TYPE_BUY"))
        last_error = "нет попыток"
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            tick = self.tick()
            if tick is None:
                return ExecResult(False, -1, "нет тика")
            price = tick.bid if is_buy else tick.ask
            filling = self._ordered_fillings()[min(attempt - 1, 1)]
            request = {
                "action": int(getattr(self.mt5, "TRADE_ACTION_DEAL")),
                "symbol": self.cfg.symbol,
                "volume": float(volume),
                "type": close_type,
                "position": int(position.ticket),
                "price": float(spec.normalize_price(price)),
                "deviation": int(self.cfg.deviation_points),
                "magic": int(self.cfg.magic),
                "comment": comment[:31],
                "type_time": int(getattr(self.mt5, "ORDER_TIME_GTC", 0)),
                "type_filling": int(filling),
            }
            result = self.mt5.order_send(request)
            if result is None:
                last_error = f"order_send=None, {self.mt5.last_error()}"
                continue
            retcode = int(result.retcode)
            done = int(getattr(self.mt5, "TRADE_RETCODE_DONE", 10009))
            partial = int(getattr(self.mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010))
            if retcode in (done, partial):
                return ExecResult(True, retcode, str(getattr(result, "comment", "")),
                                  price=float(getattr(result, "price", price) or price),
                                  volume=float(getattr(result, "volume", volume) or volume),
                                  order=int(getattr(result, "order", 0) or 0),
                                  attempts=attempt)
            last_error = f"{retcode}: {getattr(result, 'comment', '')}"
            if retcode in self._retry_codes():
                continue
            break
        return ExecResult(False, -1, last_error)

    def order_margin(self, lot: float, price: float) -> Optional[float]:
        try:
            value = self.mt5.order_calc_margin(
                int(getattr(self.mt5, "ORDER_TYPE_BUY")), self.cfg.symbol, float(lot), float(price))
        except Exception:  # noqa: BLE001
            return None
        return float(value) if value is not None else None

    def max_lot_by_margin(self, price: float, free_margin: float,
                          buffer_pct: float = 30.0) -> float:
        """Оценка максимального объёма по свободной марже (с запасом)."""
        spec = self.spec()
        if spec is None or price <= 0:
            return 0.0
        margin_one = self.order_margin(1.0, price)
        if not margin_one or margin_one <= 0:
            return spec.volume_max
        usable = free_margin * max(0.0, 1.0 - buffer_pct / 100.0)
        lot = usable / margin_one
        return spec.round_lot(lot)
