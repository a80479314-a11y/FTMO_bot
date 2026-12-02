import re, pathlib
p = pathlib.Path(r"F:\FTMO_Bot\ftmo\broker.py")
s = p.read_text(encoding="utf-8")
s = s.replace("        self._filling_index = 0\n", "        self._preferred_filling: Optional[int] = None\n")
s = s.replace('        df["tick_volume"] = df.get("tick_volume", 0).astype(float)\n',
               '        if "tick_volume" not in df.columns:\n            df["tick_volume"] = 0.0\n        df["tick_volume"] = df["tick_volume"].astype(float)\n')
s = s.replace("            filling = self._filling_candidates()[min(attempt - 1, 1)]\n",
              "            filling = self._ordered_fillings()[min(attempt - 1, 1)]\n")
s = s.replace('            if retcode in self._retcodes("REQUOTE"):\n', "            if retcode in self._retry_codes():\n")
p.write_text(s, encoding="utf-8")
print("patched")
