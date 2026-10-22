import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
from sklearn.model_selection import cross_val_score
from r3_tune import espaco
best = load_best(); log = open(f'{LOGS}/sens.log', 'a')
conjuntos = {'Primário': PRIMARIO, 'Primário + intervenções': PRIMARIO + INTERV, 'Primário + hemograma': PRIMARIO + LAB, 'Primário + intervenções e hemograma': PRIMARIO + INTERV + LAB}
linhas = []
for nome, feats in conjuntos.items():
    Xd = M.iloc[i_dev][feats]
    def objective(t): return cross_val_score(make_model('XGB', espaco('XGB', t)), Xd, ydev, cv=cv_tune, scoring='roc_auc', n_jobs=1).mean()
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED)); st.optimize(objective, n_trials=20, show_progress_bar=False)
    auc_xgb = cross_val_score(make_model('XGB', st.best_params), Xd, ydev, cv=cv_tune, scoring='roc_auc', n_jobs=1).mean()
    auc_lr = cross_val_score(make_model('LR', best['LR']), Xd, ydev, cv=cv_tune, scoring='roc_auc', n_jobs=1).mean()
    linhas.append(dict(conjunto=nome, n_features=len(feats), AUROC_XGB=round(float(auc_xgb), 3), AUROC_LR=round(float(auc_lr), 3)))
    log.write(f'{nome}: XGB={auc_xgb:.3f} LR={auc_lr:.3f}\n'); log.flush()
tem = M['hemoglobina'].notna().values
ev = dict(fez_n=int(tem.sum()), fez_obito=float(y[tem].mean()*100), nao_n=int((~tem).sum()), nao_obito=float(y[~tem].mean()*100))
json.dump(dict(tabela3=linhas, hemograma=ev), open(f'{OUT}/sensibilidade_v2.json', 'w'), indent=1, ensure_ascii=False)
log.write(f'hemograma: {ev}\nFIM\n'); log.flush()
