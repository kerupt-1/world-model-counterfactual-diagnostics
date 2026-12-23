# -*- coding: utf-8 -*-
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "runs", "full.json"), encoding="utf-8"))
rows = d["rows"]

print("== per training stage (mean over 3 seeds) ==")
for v in ("aware", "agnostic", "noisy"):
    print(v)
    for ep in (25, 50, 100):
        sel = [r for r in rows if r["variant"] == v and r["epoch"] == ep]
        e = np.mean([r["epred"] for r in sel])
        c = np.mean([r["cd_lda"] for r in sel])
        t = np.mean([r["cra"]["5"][0] for r in sel])
        print("   ep%3d  E=%.5f  CD=%+.4f  tau5=%.3f" % (ep, e, c, t))
