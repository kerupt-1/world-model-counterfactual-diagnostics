# -*- coding: utf-8 -*-
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "runs", "full.json"), encoding="utf-8"))

print("== rollout err (mean over 9 runs, k=1..10) ==")
for v in ("aware", "agnostic", "noisy"):
    e = np.asarray([x["err"] for x in d["rollout"] if x["variant"] == v], float)
    m = e.mean(0)
    print("%-9s " % v, " ".join("%.4f" % x for x in m))
    print("          k1=%.4f k10=%.4f  (%+.1f%%)" % (m[0], m[-1], 100 * (m[-1] / m[0] - 1)))

print("== train loss (mean over 3 seeds) at epochs 1,25,50,100 ==")
for v in ("aware", "agnostic", "noisy"):
    L = np.asarray([c["loss"] for c in d["curves"] if c["variant"] == v], float)
    print("%-9s " % v, " ".join("%.4f" % L[:, i].mean() for i in (0, 24, 49, 99)))
