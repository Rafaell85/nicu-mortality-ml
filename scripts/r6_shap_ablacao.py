import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
import shap, optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
from sklearn.metrics import roc_auc_score
from r3_tune import tune, espaco, auroc_cv
best = load_best()

xgb = make_model('XGB', best['XGB']).fit(Xdev, ydev)
sv = shap.TreeExplainer(xgb.named_steps['m']).shap_values(Xdev)
imp = pd.DataFrame({'feature': PRIMARIO, 'rotulo': [ROTULOS[f] for f in PRIMARIO], 'shap_abs_medio': np.abs(sv).mean(0)}).sort_values('shap_abs_medio', ascending=False)
imp.to_csv(f'{OUT}/importancia_shap_v2.csv', index=False)
np.savez(f'{OUT}/shap_v2.npz', sv=sv, Xdev=Xdev.values, cols=np.array(PRIMARIO))
print(imp.to_string(index=False))
nulos = imp.loc[imp.shap_abs_medio == 0, 'feature'].tolist(); print('\nSHAP nulo:', nulos)

# Ablacao: remover preditores com SHAP nulo, reajustar (30 tentativas), comparar AUROC hold-out com bootstrap pareado (3000)
res = dict(nulos=nulos)
if nulos:
    feats_red = [f for f in PRIMARIO if f not in nulos]
    Xd_red, Xh_red = Xdev[feats_red], Xho[feats_red]
    bp_red, cv_red = tune('XGB', n_trials=30, Xd=Xd_red)
    p_full = xgb.predict_proba(Xho)[:, 1]
    p_red = make_model('XGB', bp_red).fit(Xd_red, ydev).predict_proba(Xh_red)[:, 1]
    rng = np.random.RandomState(SEED); d = []; ix = np.arange(len(yho))
    for _ in range(3000):
        b = rng.choice(ix, len(ix), replace=True)
        if len(np.unique(yho[b])) < 2: continue
        d.append(roc_auc_score(yho[b], p_red[b]) - roc_auc_score(yho[b], p_full[b]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    res.update(auc_full=roc_auc_score(yho, p_full), auc_red=roc_auc_score(yho, p_red), delta_ci=[lo, hi], bp_red=bp_red, cv_red=cv_red, n_red=len(feats_red))
    print(f"\nAblacao: AUROC 15 preds={res['auc_full']:.3f} | {len(feats_red)} preds (retunado)={res['auc_red']:.3f} | delta (reduzido - completo) IC95% [{lo:+.3f}, {hi:+.3f}]")
json.dump(res, open(f'{OUT}/shap_ablacao_v2.json', 'w'), indent=1, default=float)
