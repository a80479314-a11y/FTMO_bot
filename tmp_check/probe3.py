import requests, json, collections
d = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=10).json()
print("type", type(d).__name__, "len", len(d))
print(json.dumps(d[0], indent=1, ensure_ascii=False))
print("keys", sorted({k for e in d for k in e}))
print("impacts", collections.Counter(e.get("impact") for e in d))
print("sample dates", [e.get("date") for e in d[:5]])
print("sample title", d[0].get("title"), "|", d[0].get("country"), "|", d[0].get("impact"))
