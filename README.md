# World-Model Counterfactual Intervenability Diagnostics

Code and data accompanying the manuscript **"Counterfactual Intervenability of World Models: Metric Definitions, Validity Boundaries, and a Controlled Validation"** (*世界模型反事实可干预性的潜空间诊断：指标定义、效度边界与受控验证*).

This release contains the controlled 16×16 visual task, the three input-interface variants, the probe/metric implementations, all 27 per-run records, and the figures derived from them. It is a controlled validation of the diagnostic pipeline, not a release of real pretrained world-model checkpoints.

## Repository layout

| Path | Description |
|---|---|
| `experiment/testbed.py` | Controlled 2-D point-mass visual task, data collection, PCA encoder, and MLP dynamics training |
| `experiment/cfwm/` | Formal metric implementations: episode splitting, matched pairs, causal/nuisance differences, CD (independent and pooled), and Kendall τ / pairwise accuracy |
| `experiment/final_run.py` | Runs the full 27-model experiment and writes `runs/full.json` (single-process CPU, about 26 s) |
| `experiment/runs/full.json` | Source of truth: per-run rows, training curves, and rollout errors |
| `experiment/runs/cd_results.csv`, `cd_results.json`, `REPORT.md` | Derived files regenerated from `full.json` by `sync_artifacts.py` |
| `experiment/sync_artifacts.py` | Rebuilds the derived files from `full.json` |
| `experiment/verify_full.py` | Re-runs the experiment in a scratch folder and diffs every field against `full.json` |
| `figures/` | Manuscript figures (framework, main results, rollout diagnostic) |

## Requirements

- Python 3.12
- NumPy only; no PyTorch, GPU, or third-party data download is required

## Reproduction

```bash
cd experiment
python final_run.py          # reproduces runs/full.json, ~26 s on a single CPU core
python sync_artifacts.py     # rebuilds cd_results.csv / cd_results.json / REPORT.md
python verify_full.py        # re-runs and reports max absolute difference per section
```

`verify_full.py` reports a max absolute difference of 0 for all three sections (`rows`: 27 entries; `curves`: 9 entries; `rollout`: 27 entries).

## Data description

`experiment/runs/full.json` has three top-level keys:

- `rows`: 27 records (3 input-interface variants × 3 seeds × 3 training epochs). Each record contains `variant`, `seed`, `epoch`, `epred`, `auc_c_lda`, `auc_n_lda`, `cd_lda`, `ci_lda`, `auc_c_rff`, `auc_n_rff`, `cd_rff`, `ci_rff`, `cd_pooled`, `complement`, and `cra` (Kendall τ, pairwise accuracy, and further statistics at horizons k = 1, 3, 5, 10).
- `curves`: 9 training curves (3 variants × 3 seeds).
- `rollout`: 27 open-loop rollout-error series over horizons k.

## Notes

- `experiment/runs/` is the only external artifact used by the manuscript. No private datasets or human-subject data are included.
- Public Atari comparison numbers are *not* redistributed here; they are taken from the official IRIS repository (`https://github.com/eloialonso/iris`) and used only as a qualitative external reference in the manuscript.
- The metrics are diagnostic, not a score. See the manuscript for the validity boundaries (CRA separates the variants; CD has negligible discriminative power and flips ordering under pooled-sample estimation; GCI is not applicable without an explicit goal interface).

## License

- Code: MIT License (see `LICENSE`).
- Data files under `experiment/runs/`: CC BY 4.0.
- Figures: CC BY 4.0, derived from the data above.

## Citation

If you use this code or data, please cite the corresponding manuscript (details will be added upon acceptance/publication).
