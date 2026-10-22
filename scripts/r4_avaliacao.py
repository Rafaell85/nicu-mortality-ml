import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, f1_score, matthews_corrcoef, confusion_matrix, roc_curve)
from scipy import stats
best = load_best()

def metricas(yt, proba, thr):
    pred = (proba >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()
    return dict(AUROC=roc_auc_score(yt, proba), AUPRC=average_precision_score(yt, proba), Brier=brier_score_loss(yt, proba),
                Sens=tp/(tp+fn), Espec=tn/(tn+fp), F1=f1_score(yt, pred), MCC=matthews_corrcoef(yt, pred), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))

def boot_ci_auroc(yt, proba, n=2000, seed=SEED):
    rng = np.random.RandomState(seed); aucs = []; ix = np.arange(len(yt))
    for _ in range(n):
        b = rng.choice(ix, len(ix), replace=True)
        if len(np.unique(yt[b])) < 2: continue
        aucs.append(roc_auc_score(yt[b], proba[b]))
    return np.percentile(aucs, [2.5, 97.5])

# DeLong (Sun & Xu 2014, componentes estruturais)
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    T2 = np.empty(N); T2[J] = T; return T2
def delong(yt, p1, p2):
    order = np.argsort(-yt); yt_s = yt[order]; m = int(yt_s.sum()); n = len(yt_s) - m
    preds = np.vstack([p1[order], p2[order]])
    tx = np.array([_midrank(pr[:m]) for pr in preds]); ty = np.array([_midrank(pr[m:]) for pr in preds]); tz = np.array([_midrank(pr) for pr in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    d = aucs[0] - aucs[1]; se = np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1]); z = d / se
    return dict(auc1=aucs[0], auc2=aucs[1], delta=d, se=se, z=z, p=2 * stats.norm.sf(abs(z)), ci=[d - 1.96 * se, d + 1.96 * se])

res = {}; probs = {}; oofs = {}; cv_auc = {}
for nm in ['LR', 'RF', 'XGB', 'LGBM']:
    pipe = make_model(nm, best[nm])
    cv_auc[nm] = cross_val_score(pipe, Xdev, ydev, cv=cv_oof, scoring='roc_auc', n_jobs=1).mean()
    oof = cross_val_predict(pipe, Xdev, ydev, cv=cv_oof, method='predict_proba', n_jobs=1)[:, 1]
    fpr, tpr, thrs = roc_curve(ydev, oof); thr = float(thrs[np.argmax(tpr - fpr)])
    pipe.fit(Xdev, ydev); hp = pipe.predict_proba(Xho)[:, 1]
    lo, hi = boot_ci_auroc(yho, hp)
    res[nm] = dict(thr=thr, dev_oof=metricas(ydev, oof, thr), holdout=metricas(yho, hp, thr), auroc_ci=[float(lo), float(hi)], cv_auroc_dev=float(cv_auc[nm]))
    probs[nm] = hp; oofs[nm] = oof
    h = res[nm]['holdout']; print(f"{nm:5s} thr={thr:.3f} | dev-CV AUROC={cv_auc[nm]:.3f} | HO AUROC={h['AUROC']:.3f} [{lo:.3f}-{hi:.3f}] AUPRC={h['AUPRC']:.3f} Brier={h['Brier']:.3f} Sens={h['Sens']:.3f} Esp={h['Espec']:.3f} F1={h['F1']:.3f} MCC={h['MCC']:.3f} | TN/FP/FN/TP={h['TN']}/{h['FP']}/{h['FN']}/{h['TP']}")

print('\nDeLong (bicaudal):')
dl = {}
for a, b in [('XGB', 'LR'), ('XGB', 'RF'), ('XGB', 'LGBM'), ('LGBM', 'LR')]:
    dl[f'{a}_vs_{b}'] = delong(yho, probs[a], probs[b]); r = dl[f'{a}_vs_{b}']
    print(f"  {a} vs {b}: delta={r['delta']:+.3f} IC95% [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] p={r['p']:.3f}")

json.dump(dict(res=res, delong=dl, best=best), open(f'{OUT}/desempenho_v2.json', 'w'), indent=1, default=float)
np.savez(f'{OUT}/probs_v2.npz', yho=yho, ydev=ydev, **{f'ho_{k}': v for k, v in probs.items()}, **{f'oof_{k}': v for k, v in oofs.items()})
