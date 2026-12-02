"""Экономический календарь (ForexFactory через faireconomy.media).

Ключевое исправление исходного бота: время события приводится к UTC с учётом
смещения, которое приходит в JSON (например ``-05:00``), и сравнивается с UTC,
а не с локальным временем машины. Иначе «чёрное окно» съезжает на часы.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, List, Optional, Tuple

from .config import BotConfig


@dataclass
class CalendarEvent:
    title: str
    country: str
    impact: str
    time_utc: datetime

    def minutes_from(self, moment: datetime) -> float:
        return (self.time_utc - moment).total_seconds() / 60.0


class NewsFilter:
    CACHE_MINUTES = 5

    def __init__(self, cfg: BotConfig, logger: Optional[logging.Logger] = None,
                 http_get: Optional[Callable[..., object]] = None,
                 now_utc: Optional[Callable[[], datetime]] = None):
        self.cfg = cfg
        self.log = logger or logging.getLogger(__name__)
        self._http_get = http_get
        self._now = now_utc or (lambda: datetime.now(timezone.utc))
        self._events: List[CalendarEvent] = []
        self._loaded_at: Optional[datetime] = None
        self._failed_at: Optional[datetime] = None
        self.last_error: Optional[str] = None
        self.blackout_event: Optional[CalendarEvent] = None

    # ------------------------------------------------------------------ загрузка
    def _get_json(self) -> Optional[List[dict]]:
        if self._http_get is None:
            import requests  # локальный импорт: тестам сеть не нужна
            def _get(url: str, timeout: float = 10.0):
                return requests.get(url, timeout=timeout)
            self._http_get = _get
        try:
            response = self._http_get(self.cfg.news_url, timeout=10)
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, list) else None
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None

    def refresh(self, force: bool = False) -> bool:
        """Обновляет кэш событий. True — данные актуальны."""
        now = self._now()
        if not force:
            if self._loaded_at and (now - self._loaded_at) < timedelta(minutes=self.CACHE_MINUTES):
                return True
            if self._failed_at and (now - self._failed_at) < timedelta(minutes=self.CACHE_MINUTES):
                return False

        raw = self._get_json()
        if raw is None:
            self._failed_at = now
            self.log.warning("Календарь недоступен (%s). %s", self.last_error,
                             "Торгуем без фильтра новостей." if self.cfg.news_fail_open
                             else "Торговля будет приостановлена.")
            return False

        events: List[CalendarEvent] = []
        for item in raw:
            try:
                impact = str(item.get("impact", ""))
                country = str(item.get("country", ""))
                if impact not in self.cfg.news_impacts:
                    continue
                if country not in self.cfg.news_currencies:
                    continue
                raw_time = str(item.get("date", ""))
                if not raw_time:
                    continue
                moment = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
                if moment.tzinfo is None:
                    moment = moment.replace(tzinfo=timezone.utc)
                events.append(CalendarEvent(
                    title=str(item.get("title", "N/A")).strip(),
                    country=country,
                    impact=impact,
                    time_utc=moment.astimezone(timezone.utc),
                ))
            except (ValueError, TypeError):
                continue

        self._events = sorted(events, key=lambda e: e.time_utc)
        self._loaded_at = now
        self.last_error = None
        self.log.info("Календарь: %d значимых событий на неделю", len(self._events))
        return True

    # ------------------------------------------------------------------ запросы
    def is_blackout(self, now_utc: Optional[datetime] = None) -> bool:
        allowed, _ = self.check(now_utc)
        return not allowed

    def check(self, now_utc: Optional[datetime] = None) -> Tuple[bool, Optional[CalendarEvent]]:
        """(можно_торговать, ближайшее_событие_в_окне)."""
        if not self.cfg.news_enabled:
            return True, None
        moment = now_utc or self._now()
        loaded = self.refresh()
        if not loaded:
            self.blackout_event = None
            return bool(self.cfg.news_fail_open), None

        window = self.cfg.news_blackout_minutes
        for event in self._events:
            diff = event.minutes_from(moment)
            if abs(diff) <= window:
                self.blackout_event = event
                self.log.info("Новости: %s (%s, %s) через %+.0f мин",
                              event.title, event.country, event.impact, diff)
                return False, event
        self.blackout_event = None
        return True, None

    def upcoming(self, limit: int = 3, now_utc: Optional[datetime] = None) -> List[CalendarEvent]:
        moment = now_utc or self._now()
        self.refresh()
        return [e for e in self._events if e.time_utc >= moment][:limit]
