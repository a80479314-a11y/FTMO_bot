import sys, time
try:
    import MetaTrader5 as mt5
    print("mt5 pkg", mt5.__version__)
    ok = mt5.initialize()
    print("initialize:", ok, "last_error:", mt5.last_error())
    if ok:
        ai = mt5.account_info(); print("account:", None if ai is None else (ai.login, ai.balance, ai.currency, ai.server))
        ti = mt5.terminal_info(); print("terminal:", None if ti is None else (ti.path, ti.connected, ti.build))
        mt5.shutdown()
except Exception as e:
    print("mt5 FAIL", type(e).__name__, e)
try:
    import requests
    r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=8)
    print("news http", r.status_code, len(r.text))
except Exception as e:
    print("news FAIL", type(e).__name__, e)
