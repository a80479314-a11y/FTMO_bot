import pathlib
p = pathlib.Path(r"F:\FTMO_Bot\ftmo\backtest.py")
s = p.read_text(encoding="utf-8")
s = s.replace("from typing import Any, Dict, List, Optional, Sequence",
              "from typing import Any, Dict, List, Optional, Sequence, Tuple")
s = s.replace("""        from .forecast import ForecastModel, build_dataset, walk_forward_summary  # noqa: WPS433""",
              """        from .forecast import ForecastModel, build_dataset  # noqa: WPS433""")
s = s.replace("""            start = max(0, train_end - self.strategy.warmup())
            result = self.run(df, initial_balance=initial_balance, model=model,
                              start_index=start, end_index=test_end, **kwargs)""",
              """            result = self.run(df, initial_balance=initial_balance, model=model,
                              start_index=train_end, end_index=test_end, **kwargs)""")
s = s.replace("""    equity = initial
    by_month: Dict[str, float] = {}""", """    by_month: Dict[str, float] = {}""")
s = s.replace("""        result[key] = (pnl / start_equity * 100.0) if start_equity else 0.0
        start_equity += pnl
        equity += 0.0""", """        result[key] = (pnl / start_equity * 100.0) if start_equity else 0.0
        start_equity += pnl""")
p.write_text(s, encoding="utf-8")
print("ok")
