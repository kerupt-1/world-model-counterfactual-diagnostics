# -*- coding: utf-8 -*-
"""Turn runs/cd_results.json into a CSV and a markdown summary."""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "runs", "cd_results.json")
rows = json.load(open(SRC, encoding="utf-8"))

cols = ["variant", "seed", "epoch", "epred", "auc_c", "auc_n", "cd",
        "ci_lo", "ci_hi", "cd_pooled", "complement_sum"]
with open(os.path.join(HERE, "runs", "cd_results.csv"), "w", newline="",
          encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(r[k], 6) if isinstance(r[k], float) else r[k]) for k in cols})

lines = ["# 受控视觉试验台：CD 结果（真数）", "",
         "3 类输入接口 × 3 随机种子 × 3 训练阶段 = 27 个模型。",
         "CD_indep：单一方向 + 独立零对比；CD_pooled：合并样本单分类器（退化口径）。", "",
         "| 变体 | E_pred | AUC_causal | AUC_nuis | CD_indep | 95% CI | CD_pooled |",
         "|---|---|---|---|---|---|---|"]
for v in ("aware", "agnostic", "noisy"):
    sel = [r for r in rows if r["variant"] == v]
    m = lambda k: float(np.mean([r[k] for r in sel]))  # noqa: E731
    ci = "—"
    lines.append("| %s | %.5f | %.3f | %.3f | %+.3f | %s | %+.3f |"
                 % (v, m("epred"), m("auc_c"), m("auc_n"), m("cd"), ci, m("cd_pooled")))

lines += ["", "## 逐运行", "",
          "| 变体 | seed | epoch | E_pred | AUC_c | AUC_n | CD | CD_pooled |",
          "|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append("| %s | %d | %d | %.5f | %.3f | %.3f | %+.3f | %+.3f |"
                 % (r["variant"], r["seed"], r["epoch"], r["epred"],
                    r["auc_c"], r["auc_n"], r["cd"], r["cd_pooled"]))

open(os.path.join(HERE, "runs", "REPORT.md"), "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines[:12]))
