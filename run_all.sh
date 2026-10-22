#!/usr/bin/env bash
# Runs the whole pipeline in order. Set SKIP_TUNING=1 to reuse the committed hyperparameters.
set -euo pipefail
cd "$(dirname "$0")/scripts"
python r1_matriz.py
python r2_tabelas.py
if [ "${SKIP_TUNING:-0}" != "1" ]; then
  python r3_tune.py
  python r3b_tune_rf.py
fi
python r4_avaliacao.py
python r5_holdout_repetido.py
python r6_shap_ablacao.py
python r7_calibracao.py
python r8_sensibilidade.py
python r9_choque.py
python r10_sensib_duplicatas.py
python f1_figuras_principais.py
python f2_figuras_supl.py
echo "Pipeline finished. Results in ../results, figures in ../figures."
