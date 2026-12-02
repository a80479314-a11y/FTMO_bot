"""Служебные вещи: логирование, атомарное состояние, Telegram."""

from __future__ import annotations

import html
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, Optional

LOG_FORMAT = "[%(asctime)s] %(levelname)s %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def build_logger(log_dir: str, run_id: Optional[str] = None,
                 level: int = logging.INFO, console: bool = True) -> logging.Logger:
    """Логгер с записью в файл и (опционально) в консоль."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("ftmo.bot")
    logger.setLevel(level)
    logger.propagate = False
    if logger.handlers:
        return logger

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f"ftmo_{run_id}.log"), encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if console:
        try:
            stream = sys.stdout
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
            console_handler = logging.StreamHandler(stream)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
        except Exception:  # noqa: BLE001
            pass
    return logger


class StateStore:
    """JSON-файл состояния с атомарной записью (через временный файл)."""

    def __init__(self, path: str):
        self.path = path

    def load(self) -> Dict[str, Any]:
        if not os.path.exists(self.path):
            return {}
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def save(self, data: Dict[str, Any]) -> bool:
        payload = dict(data)
        payload.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
        tmp_path = f"{self.path}.tmp"
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.path)
            return True
        except OSError:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            return False


class Telegram:
    """Простые уведомления. Молча отключается, если токен не задан."""

    API = "https://api.telegram.org/bot{token}/sendMessage"
    LIMIT = 3900

    def __init__(self, token: Optional[str], chat_id: Optional[str],
                 logger: Optional[logging.Logger] = None):
        self.token = token
        self.chat_id = chat_id
        self.log = logger or logging.getLogger(__name__)

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, text: str, silent: bool = False) -> bool:
        if not self.enabled:
            return False
        try:
            import requests
            payload = {
                "chat_id": self.chat_id,
                "text": text[: self.LIMIT],
                "parse_mode": "HTML",
                "disable_notification": silent,
            }
            response = requests.post(self.API.format(token=self.token),
                                     data=payload, timeout=8)
            if response.status_code != 200:
                self.log.warning("Telegram ответил %s: %s",
                                 response.status_code, response.text[:200])
                return False
            return True
        except Exception as exc:  # noqa: BLE001
            self.log.warning("Не удалось отправить сообщение в Telegram: %s", exc)
            return False

    def send_plain(self, text: str) -> bool:
        if not self.enabled:
            return False
        try:
            import requests
            response = requests.post(self.API.format(token=self.token),
                                     data={"chat_id": self.chat_id,
                                           "text": html.unescape(text)[: self.LIMIT]},
                                     timeout=8)
            return response.status_code == 200
        except Exception:  # noqa: BLE001
            return False
