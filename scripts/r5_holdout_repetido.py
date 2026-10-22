import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
from sklearn.metrics import roc_auc_score
best = load_best(); res = {nm: [] for nm in ['LR', 'RF', 'XGB', 'LGBM']}
for seed in range(1, 21):
    ii = np.arange(len(y)); d, h = train_test_split(ii, test_size=0.20, stratify=y, random_state=seed)
    spw_s = (y[d] == 0).sum() / (y[d] == 1).sum()
    for nm in res:
        m = make_model(nm, best[nm], spw_=spw_s).fit(X.iloc[d], y[d])
        res[nm].append(roc_auc_score(y[h], m.predict_proba(X.iloc[h])[:, 1]))
R = {k: np.array(v) for k, v in res.items()}
out = {}
for nm, a in R.items():
    out[nm] = dict(media=a.mean(), dp=a.std(), min=a.min(), max=a.max())
    print(f"{nm:5s} media={a.mean():.3f} dp={a.std():.3f} min={a.min():.3f} max={a.max():.3f}")
for a, b in [('XGB', 'LR'), ('RF', 'LR'), ('LGBM', 'LR'), ('XGB', 'RF')]:
    d = R[a] - R[b]; out[f'{a}_menos_{b}'] = dict(media=d.mean(), dp=d.std(), min=d.min(), max=d.max(), vitorias=int((d > 0).sum()))
    print(f"  {a}-{b}: media={d.mean():+.3f} dp={d.std():.3f} [{d.min():+.3f},{d.max():+.3f}] {a} vence em {(d>0).sum()}/20")
json.dump(out, open(f'{OUT}/holdout_repetido_v2.json', 'w'), indent=1, default=float)
np.savez(f'{OUT}/holdout_repetido_v2.npz', **R)
