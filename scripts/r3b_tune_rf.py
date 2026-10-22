import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
from sklearn.model_selection import cross_val_score
log = open(f'{LOGS}/tune.log', 'a')
def L(s): log.write(s + '\n'); log.flush()

def auroc_cv(pipe, Xd=Xdev): return cross_val_score(pipe, Xd, ydev, cv=cv_tune, scoring='roc_auc', n_jobs=1).mean()

def espaco(nome, t):
    if nome == 'RF':
        return dict(n_estimators=t.suggest_int('n_estimators', 200, 600, step=100), max_depth=t.suggest_int('max_depth', 3, 12),
                    min_samples_leaf=t.suggest_int('min_samples_leaf', 1, 20), max_features=t.suggest_float('max_features', 0.3, 1.0))
    if nome == 'XGB':
        return dict(n_estimators=t.suggest_int('n_estimators', 200, 600, step=100), max_depth=t.suggest_int('max_depth', 2, 6),
                    learning_rate=t.suggest_float('learning_rate', 0.01, 0.3, log=True), subsample=t.suggest_float('subsample', 0.6, 1.0),
                    colsample_bytree=t.suggest_float('colsample_bytree', 0.5, 1.0), reg_lambda=t.suggest_float('reg_lambda', 1e-3, 10, log=True),
                    min_child_weight=t.suggest_int('min_child_weight', 1, 10))
    return dict(n_estimators=t.suggest_int('n_estimators', 200, 600, step=100), num_leaves=t.suggest_int('num_leaves', 7, 63),
                max_depth=t.suggest_int('max_depth', 2, 7), learning_rate=t.suggest_float('learning_rate', 0.01, 0.3, log=True),
                subsample=t.suggest_float('subsample', 0.6, 1.0), colsample_bytree=t.suggest_float('colsample_bytree', 0.5, 1.0),
                reg_lambda=t.suggest_float('reg_lambda', 1e-3, 10, log=True), min_child_samples=t.suggest_int('min_child_samples', 5, 40))

def tune(nome, n_trials=30, Xd=Xdev):
    def objective(t): return auroc_cv(make_model(nome, espaco(nome, t)), Xd)
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False,
                   callbacks=[lambda s, tr: L(f'  {nome} trial {tr.number+1}/{n_trials} auroc={tr.value:.4f} best={s.best_value:.4f}')])
    return study.best_params, study.best_value

if __name__ == '__main__' and False:
    t0 = time.time(); best = {}; cv_best = {}
    melhor_C, melhor = 1.0, 0.0
    for C in [0.01, 0.03, 0.1, 0.3, 1, 3, 10]:
        s = auroc_cv(make_model('LR', {'C': C})); L(f'  LR C={C} auroc={s:.4f}')
        if s > melhor: melhor, melhor_C = s, C
    best['LR'] = {'C': melhor_C}; cv_best['LR'] = melhor; L(f'LR ok C={melhor_C} ({time.time()-t0:.0f}s)')
    for nm in ['XGB', 'LGBM', 'RF']:
        best[nm], cv_best[nm] = tune(nm); L(f'{nm} ok {best[nm]} cv={cv_best[nm]:.4f} ({time.time()-t0:.0f}s)')
        json.dump(best, open(f'{OUT}/best_params_v2.json', 'w'), indent=2, default=str)
        json.dump(cv_best, open(f'{OUT}/cv_best_v2.json', 'w'), indent=2)
    L('FIM')

if __name__ == '__main__':
    import optuna, time
    storage = f'sqlite:///{OUT}/optuna_rf.db'
    study = optuna.create_study(study_name='RF', direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED), storage=storage, load_if_exists=True)
    feitos = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    L(f'RF retomando: {feitos} trials completos')
    def objective(t): return auroc_cv(make_model('RF', espaco('RF', t)))
    t0 = time.time()
    while feitos < 30:
        study.optimize(objective, n_trials=1, show_progress_bar=False)
        feitos += 1; L(f'  RF trial {feitos}/30 best={study.best_value:.4f} ({time.time()-t0:.0f}s)')
    best = json.load(open(f'{OUT}/best_params_v2.json')); best['RF'] = study.best_params
    json.dump(best, open(f'{OUT}/best_params_v2.json', 'w'), indent=2, default=str)
    cvb = json.load(open(f'{OUT}/cv_best_v2.json')); cvb['RF'] = study.best_value
    json.dump(cvb, open(f'{OUT}/cv_best_v2.json', 'w'), indent=2)
    L(f'RF ok {study.best_params} cv={study.best_value:.4f}'); L('FIM')
