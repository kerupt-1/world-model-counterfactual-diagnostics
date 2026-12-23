# -*- coding: utf-8 -*-
"""Does probe capacity close the gap? Rerun aware/agnostic with lda + rff."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import testbed as tb
from cfwm.core import build_pairs, build_pool, cd_indep

env = tb.VisualPointMass(size=16, seed=0)
O, A, NO = tb.collect(env, 3000, seed=1)
enc = tb.PCAEncoder(8).fit(O)

print("%-9s %-4s %-6s %-8s %-8s %-8s" % ("variant", "probe", "AUC_c", "AUC_n", "CD", "CI"))
for variant in ("aware", "agnostic"):
    snaps = tb.train(enc, O, A, NO, variant, seed=0)
    params = snaps[100]
    port = tb.TestbedPort(enc, params, variant)
    pool = build_pool(env, port, 120, seed=100)
    pairs = build_pairs(port, pool, 300, k=1, seed=0)
    res = cd_indep(pairs, probes=("lda", "rff"), seed=0, n_boot=120)
    for probe in ("lda", "rff"):
        r = res[probe]
        print("%-9s %-5s %-7.3f %-8.3f %+.3f   [%+.3f, %+.3f]"
              % (variant, probe, r["auc_c"], r["auc_n"], r["cd"], r["ci"][0], r["ci"][1]))
