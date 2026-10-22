# Source data (not distributed)

Place the two source files here before running the pipeline:

| File | Role |
|---|---|
| `Banco_UTIN_MAX_25_09_2026.xlsx` | revised institutional database (sheet `dados_analise`, 616 records; sheets `dicionario`, `municipios`, `codigos_diagnosticos`) |
| `banco_max_features_final.xlsx` | earlier feature matrix (sheets `MATRIZ_MODELAGEM`, `DICIONARIO_FEATURES`); used only for the haemogram variables, which are absent from the revised database, and for the feature dictionary |

`scripts/r1_matriz.py` builds `matriz_v2.xlsx` in this folder (607 neonates after removal of the 9 duplicate records) and every other script reads from it.

Everything in this folder except this file is excluded from version control (`.gitignore`). Individual patient data are available from the corresponding author upon reasonable request, subject to ethical approval.
