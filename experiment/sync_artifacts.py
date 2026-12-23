# -*- coding: utf-8 -*-
"""Rebuild the derived files in runs/ from runs/full.json (single source of truth).

Regenerates:
  runs/cd_results.csv   per-run table, same fields as full.json
  runs/cd_results.json  same content as rows of full.json
  runs/REPORT.md        human-readable summary + per-run table

Run this after final_run.py so that every file in runs/ agrees with the
manuscript (Table 3, Table A1, Figures 5-7).
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
SRC = os.path.join(RUNS, "full.json")

data = json.load(open(SRC, encoding="utf-8"))
rows = data["rows"]

rows.sort(key=lambda r: (("aware", "agnostic", "noisy").index(r["variant"]),
                         r["seed"], r["epoch"]))

FIELDS = ["variant", "seed", "epoch", "epred",
          "auc_c_lda", "auc_n_lda", "cd_lda", "ci_lda_lo", "ci_lda_hi",
          "auc_c_rff", "auc_n_rff", "cd_rff", "ci_rff_lo", "ci_rff_hi",
          "cd_pooled", "complement", "tau_k1", "tau_k3", "tau_k5", "tau_k10",
          "acc_k5"]


def flat(r):
    d = {
        "variant": r["variant"], "seed": r["seed"], "epoch": r["epoch"],
        "epred": round(r["epred"], 6),
        "auc_c_lda": round(r["auc_c_lda"], 4), "auc_n_lda": round(r["auc_n_lda"], 4),
        "cd_lda": round(r["cd_lda"], 4),
        "ci_lda_lo": round(r["ci_lda"][0], 4), "ci_lda_hi": round(r["ci_lda"][1], 4),
        "auc_c_rff": round(r["auc_c_rff"], 4), "auc_n_rff": round(r["auc_n_rff"], 4),
        "cd_rff": round(r["cd_rff"], 4),
        "ci_rff_lo": round(r["ci_rff"][0], 4), "ci_rff_hi": round(r["ci_rff"][1], 4),
        "cd_pooled": round(r["cd_pooled"], 4), "complement": round(r["complement"], 4),
    }
    for k in ("1", "3", "5", "10"):
        tau, acc, tie, n = r["cra"][k]
        d["tau_k" + k] = round(tau, 4)
        if k == "5":
            d["acc_k5"] = round(acc, 4)
    return d


flat_rows = [flat(r) for r in rows]

with open(os.path.join(RUNS, "cd_results.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    w.writerows(flat_rows)

with open(os.path.join(RUNS, "cd_results.json"), "w", encoding="utf-8") as f:
    json.dump(flat_rows, f, indent=1)


def ms(key):
    return np.asarray([r[key] for r in rows], float)


def agg(sel, key):
    v = np.asarray([r[key] for r in sel], float)
    return v.mean(), v.std(ddof=1)


lines = []
lines.append("# 受控视觉试验台：27 个模型的逐运行记录")
lines.append("")
lines.append("本文件由 `sync_artifacts.py` 从 `runs/full.json` 重建，"
             "与稿件表 3、表 A1、图 5–图 7 完全同源。**请勿手工编辑。**")
lines.append("")
lines.append("3 类输入接口 × 3 随机种子 × 3 训练阶段 = 27 个模型；"
             "训练集 40 个 episode（1600 个转移），测试集 12 个 episode（480 个转移）。")
lines.append("")
lines.append("## 族均值 ± 跨 9 次运行标准差")
lines.append("")
lines.append("| 变体 | E_pred | CD (lda) | CD (rff) | CD_pooled | CRA tau(k=5) |")
lines.append("|---|---|---|---|---|---|")
for v in ("aware", "agnostic", "noisy"):
    sel = [r for r in rows if r["variant"] == v]
    cells = []
    for key in ("epred", "cd_lda", "cd_rff", "cd_pooled"):
        m, s = agg(sel, key)
        cells.append("%.5f ± %.5f" % (m, s))
    t = np.asarray([r["cra"]["5"][0] for r in sel], float)
    lines.append("| %s | %s | %.3f ± %.3f |" % (v, " | ".join(cells), t.mean(), t.std(ddof=1)))
lines.append("")
lines.append("## CRA：Kendall tau 随时域（族均值）")
lines.append("")
lines.append("| 变体 | k=1 | k=3 | k=5 | k=10 |")
lines.append("|---|---|---|---|---|")
for v in ("aware", "agnostic", "noisy"):
    sel = [r for r in rows if r["variant"] == v]
    cells = ["%.3f" % np.mean([r["cra"][k][0] for r in sel]) for k in ("1", "3", "5", "10")]
    lines.append("| %s | %s |" % (v, " | ".join(cells)))
lines.append("")
lines.append("## 逐运行")
lines.append("")
lines.append("| 变体 | seed | epoch | E_pred | AUC_c | AUC_n | CD | CD_pooled | tau(k=1) | tau(k=5) | tau(k=10) |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    lines.append("| %s | %d | %d | %.5f | %.3f | %.3f | %+.3f | %+.3f | %+.3f | %+.3f | %+.3f |"
                 % (r["variant"], r["seed"], r["epoch"], r["epred"],
                    r["auc_c_lda"], r["auc_n_lda"], r["cd_lda"], r["cd_pooled"],
                    r["cra"]["1"][0], r["cra"]["5"][0], r["cra"]["10"][0]))
lines.append("")
lines.append("## rollout 误差（图 7 依据，族均值）")
lines.append("")
lines.append("| 变体 | k=1 | k=10 | 相对变化 |")
lines.append("|---|---|---|---|")
for v in ("aware", "agnostic", "noisy"):
    sel = [x for x in data["rollout"] if x["variant"] == v]
    e = np.asarray([x["err"] for x in sel], float)
    lines.append("| %s | %.4f | %.4f | %+.1f%% |"
                 % (v, e.mean(0)[0], e.mean(0)[-1],
                    100 * (e.mean(0)[-1] / e.mean(0)[0] - 1)))
lines.append("")

open(os.path.join(RUNS, "REPORT.md"), "w", encoding="utf-8").write("\n".join(lines))
print("wrote cd_results.csv, cd_results.json, REPORT.md from full.json (%d rows)" % len(rows))
