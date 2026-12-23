# -*- coding: utf-8 -*-
"""Re-run final_run.py into a scratch folder, time it, and diff against runs/full.json.

Purpose: prove that runs/full.json is reproducible from the shipped code, and
obtain a real wall-clock figure for the manuscript's cost statement.
"""
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import final_run as fr

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "runs", "full.json")


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = prefix + str(k)
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                out.update(flat({str(i): x}, key + "."))
        else:
            out[key] = v
    return out


def main():
    tmp = os.path.join(HERE, "_verify")
    os.makedirs(tmp, exist_ok=True)
    fr.OUT = tmp
    t0 = time.time()
    fr.main()
    dt = time.time() - t0
    print("\nelapsed_final_run %.1f s" % dt, flush=True)

    a = json.load(open(REF, encoding="utf-8"))
    b = json.load(open(os.path.join(tmp, "full.json"), encoding="utf-8"))
    for part in ("rows", "curves", "rollout"):
        fa = [flat(r) for r in a[part]]
        fb = [flat(r) for r in b[part]]
        assert len(fa) == len(fb), (part, len(fa), len(fb))
        worst, where = 0.0, ""
        for ra, rb in zip(fa, fb):
            for k in ra:
                va, vb = ra[k], rb.get(k)
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    d = abs(float(va) - float(vb))
                    if d > worst:
                        worst, where = d, "%s|%s|%s" % (part, ra.get("variant"), k)
                elif va != vb:
                    print("MISMATCH", part, ra, rb)
        print("%-8s rows=%d max_abs_diff=%.3e at %s" % (part, len(fa), worst, where),
              flush=True)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
