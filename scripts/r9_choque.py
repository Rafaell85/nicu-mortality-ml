import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
import shap
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score
best = load_best()
M['diag_choque'] = (M['diag1'] == 13).astype(int)
F16 = PRIMARIO + ['diag_choque']; X16 = M[F16]
m15 = make_model('XGB', best['XGB']); m16 = make_model('XGB', best['XGB'])
cv15 = cross_val_score(m15, X16.iloc[i_dev][PRIMARIO], ydev, cv=cv_tune, scoring='roc_auc').mean()
cv16 = cross_val_score(m16, X16.iloc[i_dev], ydev, cv=cv_tune, scoring='roc_auc').mean()
m16.fit(X16.iloc[i_dev], ydev); ho16 = roc_auc_score(yho, m16.predict_proba(X16.iloc[i_ho])[:, 1])
sv = shap.TreeExplainer(m16.named_steps['m']).shap_values(X16.iloc[i_dev])
imp = pd.Series(np.abs(sv).mean(0), index=F16).sort_values(ascending=False)
out = dict(n_choque=int(M.diag_choque.sum()), obito_choque=float(M.loc[M.diag_choque==1,'obito'].mean()*100), cv15=cv15, cv16=cv16, ho16=ho16,
           shap_choque=float(imp['diag_choque']), segundo=imp.index[1], shap_segundo=float(imp.iloc[1]))
json.dump(out, open(f'{OUT}/choque_v2.json','w'), indent=1); np.savez(f'{OUT}/shap_choque_v2.npz', sv=sv, X=X16.iloc[i_dev].values, cols=np.array(F16))
print(out)
