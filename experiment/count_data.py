# -*- coding: utf-8 -*-
"""Exact dataset sizes used by final_run.py (the run that produced runs/full.json)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import final_run as fr
import testbed as tb

env = tb.VisualPointMass(size=16, seed=0)
eps_tr = fr.collect_seq(env, 40, 120, seed=11)
eps_te = fr.collect_seq(tb.VisualPointMass(size=16, seed=7), 12, 120, seed=77)

tr = sum(len(e[1]) for e in eps_tr)
te = sum(len(e[1]) for e in eps_te)
lens_tr = [len(e[1]) for e in eps_tr]
lens_te = [len(e[1]) for e in eps_te]

print("train episodes", len(eps_tr), "transitions", tr, "len min/max", min(lens_tr), max(lens_tr))
print("test  episodes", len(eps_te), "transitions", te, "len min/max", min(lens_te), max(lens_te))
print("eval frames (test minus last per episode)", te - len(eps_te))

O = np.concatenate([e[0] for e in eps_tr])
print("obs tensor", O.shape)
