"""Быстрые проверки ядра без MetaTrader5: индикаторы, стратегия, риск, бэктест.

Запуск: .venv\\Scripts\\python.exe tests\\test_core.py
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ftmo.backtest import Backtester, SymbolModel  # noqa: E402
from ftmo.config import BotConfig  # noqa: E402
from ftmo.indicators import merge_trend, prepare_frame  # noqa: E402
from ftmo.news import NewsFilter  # noqa: E402
from ftmo.risk import FTMOGuard, LotSizer, session_status  # noqa: E402
from ftmo.strategy import Strategy  # noqa: E402


def make_h1(n: int = 3000, seed: int = 7, start: str = "2025-01-06") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    regimes = rng.choice([-1, 0, 1], size=n // 150 + 2)
    drift = np.repeat(regimes, 150)[:n] * 0.00006
    noise = rng.normal(0.0, 0.00055, n)
    close = 1.08 * np.exp(np.cumsum(drift + noise))
    open_ = np.roll(close, 1) * (1.0 + rng.normal(0.0, 0.00008, n))
    open_[0] = close[0]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.00025, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.00025, n)))
    times = pd.date_range(start, periods=n, freq="h")
    return pd.DataFrame({
        "time": times,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "tick_volume": rng.integers(50, 500, n),
        "spread_points": rng.integers(8, 20, n),
    })


def make_h4(h1: pd.DataFrame) -> pd.DataFrame:
    h4 = (h1.set_index("time")
          .resample("4h")
          .agg({"open": "first", "high": "max", "low": "min", "close": "last",
                "tick_volume": "sum", "spread_points": "mean"})
          .dropna()
          .reset_index())
    return h4


def test_indicators() -> None:
    cfg = BotConfig(adx_min=15.0)
    h1, h4 = make_h1(), make_h4(make_h1())
    frame = prepare_frame(h1, h4, cfg)
    for column in ("fast_sma", "slow_sma", "ema_trend", "rsi", "adx", "atr",
                   "atr_pct", "bb_width", "stoch_k", "h4_trend"):
        assert column in frame.columns, column
    tail = frame.tail(500)
    assert tail["atr"].gt(0).all()
    assert tail["rsi"].between(0, 100).all()
    assert tail["adx"].between(0, 100).all()
    assert set(tail["h4_trend"].unique()).issubset({-1, 0, 1})
    print(f"indicators OK: bars={len(frame)}, ATR_med={tail['atr'].median():.5f}, "
          f"H4 rows={frame['h4_trend'].notna().sum()}")


def test_no_lookahead() -> None:
    """H4-признак на баре t не должен меняться от будущих H4-баров."""
    cfg = BotConfig()
    h1 = make_h1(1200)
    h4 = make_h4(h1)
    full = prepare_frame(h1, h4, cfg)
    cut = len(h4) - 6
    partial = prepare_frame(h1, h4.iloc[:cut].reset_index(drop=True), cfg)
    window = min(200, len(partial))
    a = full.iloc[-window:][["h4_trend", "h4_slow_sma"]].to_numpy(dtype=float)
    b = partial.iloc[-window:][["h4_trend", "h4_slow_sma"]].to_numpy(dtype=float)
    equal = np.allclose(a[:-1], b[:-1], equal_nan=True)
    assert equal, "признаки H4 зависят от будущих баров"
    print(f"no-lookahead OK: сравнено {window - 1} баров")


def test_strategy() -> None:
    cfg = BotConfig(adx_min=12.0, require_body=False, max_entry_distance_atr=1.5)
    frame = prepare_frame(make_h1(), make_h4(make_h1()), cfg)
    strategy = Strategy(cfg)
    candidates = strategy.candidates(frame)
    assert len(candidates) > 5, f"слишком мало сетапов: {len(candidates)}"
    directions = {d for _, d in candidates}
    assert 1 in directions and -1 in directions, f"нет двусторонних сигналов: {directions}"
    print(f"strategy OK: кандидатов {len(candidates)} (long/short {sum(1 for _, d in candidates if d > 0)}"
          f"/{sum(1 for _, d in candidates if d < 0)})")


def test_risk() -> None:
    cfg = BotConfig(risk_per_trade_pct=0.5, commission_per_lot_roundtrip=7.0)
    sizer = LotSizer(cfg)
    symbol = SymbolModel()
    plan = sizer.plan(balance=10_000.0, spec=_spec_stub(), stop_distance=0.0015)
    assert plan.ok, plan.reason
    # 50$ риска / (150$ за пункт*лот + 7$ комиссии) = 0.318 -> вниз до 0.31
    assert abs(plan.lot - 0.31) < 1e-9, plan.lot

    guard = FTMOGuard(cfg)
    guard.roll_day(datetime(2025, 1, 6).date(), 100_000.0)
    status = guard.evaluate(100_000.0, 95_400.0)
    assert not status.allowed, "дневной лимит 4.5% должен блокировать"
    guard.roll_day(datetime(2025, 1, 7).date(), 95_400.0)
    status = guard.evaluate(95_400.0, 95_400.0)
    assert status.allowed, status.reason
    guard.state.trades_today = cfg.max_trades_per_day
    assert not guard.evaluate(95_400.0, 95_400.0).allowed

    ok, reason = session_status(datetime(2025, 1, 6, 12), cfg)
    assert ok, reason
    assert not session_status(datetime(2025, 1, 6, 22), cfg)[0]
    print("risk OK: лот, дневной лимит, лимит сделок, торговые часы")


def test_news() -> None:
    cfg = BotConfig(news_blackout_minutes=20)
    payload = [
        {"title": "NFP", "country": "USD", "impact": "High",
         "date": "2026-01-09T08:30:00-05:00"},          # 13:30 UTC
        {"title": "Low impact", "country": "USD", "impact": "Low",
         "date": "2026-01-09T08:30:00-05:00"},
        {"title": "German CPI", "country": "EUR", "impact": "High",
         "date": "2026-01-09T10:00:00-05:00"},
    ]

    class Response:
        status_code = 200

        def json(self):
            return payload

        def raise_for_status(self):
            return None

    now = datetime(2026, 1, 9, 13, 20, tzinfo=timezone.utc)
    news = NewsFilter(cfg, http_get=lambda url, timeout=10: Response(),
                      now_utc=lambda: now)
    allowed, event = news.check(now)
    assert not allowed and event is not None, "окно новостей не сработало"
    assert event.title == "NFP"
    later = datetime(2026, 1, 9, 15, 0, tzinfo=timezone.utc)
    allowed, _ = news.check(later)
    assert allowed, "после новости торговля должна быть разрешена"
    print("news OK: UTC-сравнение и влияние 'High' учитываются")


def test_backtest() -> None:
    cfg = BotConfig(adx_min=12.0, require_body=False, max_entry_distance_atr=1.5,
                    risk_per_trade_pct=0.5, history_bars=3000)
    h1 = make_h1(3000)
    frame = prepare_frame(h1, make_h4(h1), cfg)
    tester = Backtester(cfg, Strategy(cfg))
    result = tester.run(frame, initial_balance=100_000.0, spread_points=10)
    metrics = result.metrics()
    assert metrics["trades"] > 3, f"бэктест не открыл сделок: {metrics}"
    assert len(result.equity_curve) > 100
    assert np.isfinite(metrics["return_pct"])
    print(result.format_report("SMOKE-БЭКТЕСТ"))
    print("backtest OK: метрики посчитаны")


def _spec_stub():
    from ftmo.broker import SymbolSpec
    return SymbolSpec(name="EURUSD", digits=5, point=1e-5, tick_size=1e-5,
                      tick_value=1.0, contract_size=100000.0, volume_min=0.01,
                      volume_max=100.0, volume_step=0.01, stops_level_points=10,
                      freeze_level_points=0, filling_flags=3)


def main() -> int:
    test_indicators()
    test_no_lookahead()
    test_strategy()
    test_risk()
    test_news()
    test_backtest()
    print("ВСЕ ПРОВЕРКИ ЯДРА ПРОЙДЕНЫ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
