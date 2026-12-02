"""FTMO trading bot — пакет с логикой бота.

Модули:
* ``config`` — настройки;
* ``indicators`` — индикаторы и подготовка H1/H4;
* ``broker`` — обёртка MetaTrader5 (время сервера, исполнение, позиции);
* ``strategy`` — правила сетапа;
* ``forecast`` — вероятностная модель (логистическая регрессия + walk-forward);
* ``risk`` — размер лота и лимиты FTMO;
* ``news`` — экономический календарь;
* ``backtest`` — бэктест и walk-forward прогон;
* ``support`` — логи, состояние, Telegram.

Запуск: ``python bot.py`` (см. ``--help``).
"""

__version__ = "3.0.0"
