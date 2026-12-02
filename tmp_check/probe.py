import sys, numpy as np, pandas as pd
print("py", sys.version.split()[0], "np", np.__version__, "pd", pd.__version__)
try:
    import talib; print("talib OK", talib.__version__)
except Exception as e:
    print("talib FAIL", type(e).__name__, e)
