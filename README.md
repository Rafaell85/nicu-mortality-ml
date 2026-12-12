# Development and internal validation of machine learning models to predict in-hospital mortality at admission to a level III neonatal intensive care unit

**Authors**

1. Max Oliveira Menezes ([ORCID 0000-0001-7660-4458](https://orcid.org/0000-0001-7660-4458))
2. Rafaell Batista Pereira ([ORCID 0000-0003-4358-4029](https://orcid.org/0000-0003-4358-4029))
3. Thialla Andrade Carvalho
4. Carolina Santos Souza Tavares
5. Paulo Ricardo Saquete Martins-Filho ([ORCID 0000-0001-8779-0727](https://orcid.org/0000-0001-8779-0727))

All authors: Health Sciences Graduate Program (Programa de Pós-Graduação em Ciências da Saúde), Universidade Federal de Sergipe, Aracaju, SE, Brazil.

**Status:** manuscript in preparation (2026).

This repository holds the complete analysis pipeline, the aggregate results and the figures of the study, so that every number and figure in the manuscript can be regenerated from the source data. Individual patient data are **not** distributed here (see [Data availability](#data-availability)).

## Study in brief

- **Design and setting.** Retrospective cohort of neonates admitted to a level III neonatal intensive care unit in Sergipe, Brazil.
- **Cohort.** 616 records in the institutional database; 9 duplicate records (the same neonate entered twice) were removed, leaving **607 neonates, 223 deaths (36·7%)**.
- **Outcome.** In-hospital death (binary).
- **Predictors.** 15 variables available at admission: birth weight, gestational age, 5-minute Apgar score, time from birth to admission, maternal age, number of pregnancies, previous miscarriages, prenatal care visits, male sex, twin pregnancy, caesarean delivery, gestational complication, delivery-room resuscitation, origin outside the state capital and out-of-hospital birth. Variables recorded after admission (interventions, haemogram, discharge diagnoses) were deliberately excluded as a source of information leakage and are used only in the sensitivity analyses.
- **Models.** Logistic regression, random forest, XGBoost and LightGBM, each with class weighting for the outcome imbalance.
- **Validation.** Stratified 80/20 split (seed 42): 485 neonates for development, 122 for an independent test set. Hyperparameters were tuned on the development set only (Optuna TPE sampler, 30 trials per tree-based model, objective = mean AUROC over 5-fold × 2-repeat stratified cross-validation; logistic regression: grid over the regularisation parameter C). Decision thresholds were set by the Youden index on out-of-fold development predictions. Test-set performance is reported with 2 000-resample bootstrap 95% CIs; AUROCs were compared with DeLong's test (Sun & Xu midrank implementation, Bonferroni-adjusted). Partition variability was quantified by repeating the 80/20 split over 20 seeds with fixed hyperparameters.
- **Interpretation.** SHAP (TreeExplainer) on the development set; ablation of predictors with null SHAP contribution, with re-tuning and a paired bootstrap (3 000 resamples) for the AUROC difference.
- **Calibration and clinical utility.** Platt scaling (5-fold `CalibratedClassifierCV`), Brier score, expected calibration error, calibration-in-the-large, calibration slope, a flexible LOESS calibration curve (span 0·7, no robustifying iterations) with a 2 000-resample bootstrap band, and decision-curve analysis over threshold probabilities 0·05–0·80.
- **Sensitivity analyses.** (i) Adding post-admission variables (interventions, haemogram) to show the leakage they introduce; (ii) adding the discharge diagnosis of refractory shock; (iii) duplicate-record handling (original 616-record base, corrected base without deduplication, deduplicated base keeping the first or the second record of each pair).

## Repository layout

```
nicu-mortality-ml/
├── scripts/                 analysis pipeline (Python); run in the order below
│   ├── comum.py             shared module: data loading, split, CV scheme, model factory, paths
│   ├── r1_matriz.py         builds the modelling matrix from the source files and removes the 9 duplicates
│   ├── r2_tabelas.py        Table 1 (cohort description) and Table S1 (development vs test set)
│   ├── r3_tune.py           hyperparameter search (LR grid; XGBoost and LightGBM with Optuna)
│   ├── r3b_tune_rf.py       random-forest search with a resumable Optuna SQLite study
│   ├── r4_avaliacao.py      test-set performance, bootstrap CIs, DeLong tests, confusion matrices
│   ├── r5_holdout_repetido.py   20 repeated stratified splits
│   ├── r6_shap_ablacao.py   SHAP values and ablation of null-SHAP predictors
│   ├── r7_calibracao.py     Platt/isotonic calibration, CITL, slope, LOESS curve, decision curve
│   ├── r8_sensibilidade.py  feature-set sensitivity analysis (interventions, haemogram)
│   ├── r9_choque.py         refractory-shock diagnosis as a leakage demonstration
│   ├── r10_sensib_duplicatas.py   duplicate-record sensitivity analysis
│   ├── f1_figuras_principais.py   Figures 1–3 (Portuguese and English)
│   └── f2_figuras_supl.py   Figures S1–S5 (Portuguese and English)
├── results/                 aggregate outputs of every script (JSON/CSV), model predictions and search logs
├── figures/main/            Figures 1–3 in PNG (300 dpi), SVG and PDF, PT and EN versions
├── figures/supplementary/   Figures S1–S5, same formats
├── docs/feature_dictionary.xlsx   variable names, display labels, group and missingness
├── data/                    place the source files here (not distributed; see data/README.md)
├── requirements.txt         pinned Python environment
└── run_all.sh               runs the whole pipeline in order
```

### What is in `results/`

| File | Content |
|---|---|
| `coorte_v2.json` | cohort counts after deduplication; IDs of the removed and retained records |
| `tabelas_1_S1.json` | Table 1 and Table S1 (medians, IQRs, counts, p-values) |
| `best_params_v2.json`, `cv_best_v2.json` | selected hyperparameters and their cross-validated AUROC |
| `optuna_rf.db`, `logs/tune.log` | full record of the hyperparameter searches |
| `desempenho_v2.json` | test-set metrics with 95% CIs, thresholds, confusion matrices, DeLong tests |
| `probs_v2.npz` | out-of-fold (development) and test-set predicted probabilities of each model, with the outcome labels |
| `holdout_repetido_v2.json/.npz` | AUROC of each model over the 20 repeated splits and pairwise differences |
| `importancia_shap_v2.csv`, `shap_ablacao_v2.json` | mean absolute SHAP values and the ablation experiment |
| `calibracao_v2.json`, `calib_probs_v2.npz` | calibration metrics, LOESS curve with bootstrap band, decision-curve net benefits; raw and calibrated test-set probabilities |
| `sensibilidade_v2.json`, `choque_v2.json`, `sensibilidade_duplicatas_v2.json` | sensitivity analyses |
| `numeros_texto_v2.json` | miscellaneous quantities quoted in the text (correlations, missingness, invariant variables) |

`probs_v2.npz` and `calib_probs_v2.npz` contain only predicted probabilities and the binary outcome, with no identifiers and no predictor values. The SHAP matrices (`shap_v2.npz`, `shap_choque_v2.npz`) contain predictor values and are therefore not committed; they are regenerated by `r6` and `r9`.

## Data availability

The individual patient data belong to the study hospital and cannot be shared publicly under the terms of the Research Ethics Committee of the Universidade Federal de Sergipe approval (CEP approval no. 6.878.692). De-identified data may be made available by the corresponding author upon reasonable request and subject to institutional and ethical approval.

To run the pipeline, place the two source files in `data/` (see `data/README.md`). The deduplicated modelling matrix (`data/matriz_v2.xlsx`) is generated by `r1_matriz.py` and stays in `data/`, which is excluded from version control.

## Reproducing the analysis

```bash
git clone https://github.com/Rafaell85/nicu-mortality-ml.git
cd nicu-mortality-ml
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# copy the source files into data/, then:
bash run_all.sh            # full pipeline, including the hyperparameter searches
SKIP_TUNING=1 bash run_all.sh   # reuse the committed hyperparameters (results/best_params_v2.json)
```

The scripts can also be run one at a time from any directory (`python scripts/r4_avaliacao.py`). Paths are resolved relative to the repository; the environment variables `NICU_DATA` and `NICU_RESULTS` override the data and results folders.

Approximate running times on a single CPU core: `r1`, `r2`, `r9`, `r10` a few seconds each; `r4`–`r7` under a minute each; `r8` about three minutes; `f1`/`f2` about half a minute; `r3`/`r3b` (hyperparameter searches) from tens of minutes to a few hours, the random-forest search being the slowest. The search results are committed, so everything downstream can be reproduced without repeating them.

### Determinism

All random processes are seeded (`SEED = 42` in `comum.py`; seeds 1–20 for the repeated splits). Re-running `r1`, `r2` and `r4`–`r10` in the pinned environment regenerated every committed result exactly (the isotonic-calibration sensitivity metrics agree to within 1e-7, owing to floating-point tie handling); the figures are regenerated identically, including the SHAP beeswarm plots, whose drawing order is seeded.

**Note on scikit-learn.** The random-forest results depend on the scikit-learn release: version 1.8.0 reproduces the reported values (test AUROC 0·805), whereas 1.9.x gives a slightly different forest (AUROC 0·798) from the same seed and hyperparameters, because of internal changes in the tree builder. `requirements.txt` therefore pins scikit-learn 1.8.0. Logistic regression, XGBoost and LightGBM are unaffected.

## Software

Python 3.13 with numpy 2.5.3, pandas 3.0.5, scikit-learn 1.8.0, xgboost 3.4.1, lightgbm 4.7.0, optuna 5.0.0, shap 0.54.1, statsmodels 0.15.0, scipy 1.18.1, matplotlib 3.11.2, openpyxl 3.1.5 and pillow 12.3.0 (see `requirements.txt`).

## Figures

| File (EN / PT) | Content |
|---|---|
| `Figure1_Flowchart_EN` / `Figura1_Fluxograma_PT` | study flow: database, deduplication, integrity audit, leakage control, feature engineering, split, tuning, evaluation, interpretation |
| `Figure2_FlexibleCalibration_DCA_EN` / `Figura2_CalibracaoFlexivel_DCA_PT` | (A) flexible calibration curves with bootstrap band; (B) decision curve analysis |
| `Figure3_CombinedPanel_EN` / `Figura3_PainelCombinado_PT` | (A) test-set AUROC with 95% CI; (B) ROC curves of XGBoost and logistic regression with DeLong's test; (C) SHAP beeswarm plot |
| `FigureS1`–`FigureS5` | ROC curves of the four models; confusion matrices; distribution of predicted probabilities by outcome; SHAP with the refractory-shock diagnosis (leakage demonstration); reliability diagram before and after Platt scaling |

Figures carry no embedded titles or captions; captions are given in the manuscript and supplementary material.

## Citation

Until the article is published, please cite this repository (see `CITATION.cff`).

## Licence

Code is released under the MIT Licence (see `LICENSE`). The study data are not covered by this licence.
