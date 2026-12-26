# BW-FRAUD-PRISM

**Strictly Causal Temporal Risk-Drift Encoding, Multi-Family Logit-Prior Stacking, and Mondrian Conformal FCA Fairness on the Official NeurIPS 2022 Feedzai Bank Account Fraud Suite**

- **Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))
- **License:** MIT (code) / CC-BY-4.0 (report and results)
- **Commercial Safety:** 100% commercial-safe weights ONLY (`MLP_PLE`, `CatBoost`, `XGBoost`, `LightGBM`, `LogReg`; **ZERO** `TabPFN v2.5` non-commercial weights)

![BW-FRAUD-PRISM 4-Panel Dashboard](results/bw_fraud_prism_dashboard.png)

## Verified Headline Results (All 5 Official Feedzai BAF Shift Variants, 5,000,000 Applications, 1,098,375 Locked Months 6-7 Test Rows)

| Model Arm (5-Variant Mean) | TPR @ 5% FPR | TPR @ 1% FPR | ROC-AUC | PR-AUC | PE @ 5% FPR | Deployed PE (M5 Cal) |
|---|---:|---:|---:|---:|---:|---:|
| **Unconstrained_PRISM** | **55.57%** | **30.45%** | 0.8772 | **0.2484** | 0.3541 | 0.3519 |
| **BW_FRAUD_PRISM (Mondrian)** | 53.37% | 29.14% | 0.8865 | 0.2325 | **0.8519** | **0.8743** |
| CatBoost | 55.08% | 29.96% | 0.8782 | 0.2430 | 0.3504 | 0.3525 |
| MLP_PLE (ResNet) | 55.04% | 30.04% | 0.8726 | 0.2441 | 0.3588 | 0.3646 |
| XGBoost | 54.85% | 29.79% | **0.8872** | 0.2432 | 0.3552 | 0.3548 |
| Raw_LightGBM (No Drift) | 54.70% | 29.85% | 0.8848 | 0.2420 | 0.3478 | 0.3469 |
| LightGBM | 54.24% | 29.61% | 0.8836 | 0.2417 | 0.3449 | 0.3432 |
| LogReg (Scorecard) | 42.90% | 19.35% | 0.8462 | 0.1329 | 0.2209 | 0.2229 |

- **Variant II (5x Prevalence Disparity):** FCA Predictive Equality Ratio rockets `0.136 -> 0.943` (`6.9x` leap, deployed `0.973`, `p = 0.0025`).
- **Variant V (Severe Combined Temporal + Covariate Shift):** `BW_FRAUD_PRISM` takes **`#1` overall across all 8 arms** (`TPR@5% = 36.16%`, `ROC-AUC = 0.8294` [`+0.0892` vs unconstrained], `PR-AUC = 0.0833`, `PE = 0.773`).

## Zero-Leakage Reproducibility

This repository ships all 5 persisted locked-test prediction archives (`oof/prism_baf_final_*.npz`, `1,098,375` Months `6..7` test rows + `652,961` Month-5 val rows across `8` arms), the 64-hex SHA-256 dataset manifest (`datasets/manifest_baf_sha256.json`), the full summary JSON (`results/baf_prism_summary.json`), the full scientific report (`BW_FRAUD_PRISM_REPORT.md`), and the automated verification suite (`test_baf_op16.py`).

```bash
# 1. Verify code hygiene, replay all 5 locked-test NPZ archives (1,098,375 rows), and check report/dashboard
python -m pytest -v test_baf_op16.py -k "test_1 or test_4 or test_5"

# 2. Download official NeurIPS 2022 Feedzai BAF CSVs (Kaggle sgpjesus/bank-account-fraud-dataset-neurips-2022)
#    into datasets/ and run the full 5-test zero-leakage suite (including live Month 6-7 corruption invariance):
python -m pytest -v test_baf_op16.py
```

See [BW_FRAUD_PRISM_REPORT.md](BW_FRAUD_PRISM_REPORT.md) for complete per-variant tables, paired bootstrap CIs, Fairness-Accuracy Pareto curves, and honest scientific disclosures.
