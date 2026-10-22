import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score
import statsmodels.api as sm
best = load_best()
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

P = {}; met = {}
for nm in ['LR', 'RF', 'XGB', 'LGBM']:
    P[f'{nm}_raw'] = make_model(nm, best[nm]).fit(Xdev, ydev).predict_proba(Xho)[:, 1]
    P[f'{nm}_platt'] = CalibratedClassifierCV(make_model(nm, best[nm]), method='sigmoid', cv=5).fit(Xdev, ydev).predict_proba(Xho)[:, 1]
P['XGB_iso'] = CalibratedClassifierCV(make_model('XGB', best['XGB']), method='isotonic', cv=5).fit(Xdev, ydev).predict_proba(Xho)[:, 1]
print(f"{'modelo':10s} {'Brier':>7s} {'ECE':>7s} {'AUROC':>7s} {'p media':>8s} {'CITL (IC95)':>24s} {'Inclinacao (IC95)':>24s}")
for k, p in P.items():
    lp = logit(p)
    m0 = sm.Logit(yho, np.ones(len(yho)), offset=lp).fit(disp=0); m1 = sm.Logit(yho, sm.add_constant(lp)).fit(disp=0)
    met[k] = dict(brier=brier_score_loss(yho, p), ece=ece(yho, p), auroc=roc_auc_score(yho, p), pmean=p.mean(),
                  citl=m0.params[0], citl_ci=list(m0.conf_int()[0]), slope=m1.params[1], slope_ci=list(m1.conf_int()[1]))
    r = met[k]; print(f"{k:10s} {r['brier']:7.3f} {r['ece']:7.3f} {r['auroc']:7.3f} {r['pmean']:8.3f}  {r['citl']:6.2f} ({r['citl_ci'][0]:.2f} a {r['citl_ci'][1]:.2f})   {r['slope']:5.2f} ({r['slope_ci'][0]:.2f} a {r['slope_ci'][1]:.2f})")
print('taxa observada:', round(yho.mean(), 3))

# LOESS + banda bootstrap 2000 (XGB Platt)
rng = np.random.default_rng(SEED); grid = np.linspace(0.02, 0.98, 97)
def loess_grid(p, yy, frac=0.7):
    o = np.argsort(p); fit = sm.nonparametric.lowess(yy[o], p[o], frac=frac, it=0, return_sorted=True)
    g = grid[(grid >= p.min()) & (grid <= p.max())]; return g, np.clip(np.interp(g, fit[:, 0], fit[:, 1]), 0, 1)
yf = yho.astype(float); gx, gy = loess_grid(P['XGB_platt'], yf)
boot = np.full((2000, len(gx)), np.nan)
for b in range(2000):
    ix = rng.integers(0, len(yf), len(yf)); pb, yb = P['XGB_platt'][ix], yf[ix]; o = np.argsort(pb)
    fit = sm.nonparametric.lowess(yb[o], pb[o], frac=0.7, it=0, return_sorted=True); boot[b] = np.clip(np.interp(gx, fit[:, 0], fit[:, 1]), 0, 1)
lo, hi = np.nanpercentile(boot, 2.5, 0), np.nanpercentile(boot, 97.5, 0)
dentro = (lo <= gx) & (gx <= hi)
loess_out = dict(faixa=[float(gx.min()), float(gx.max())], n_pontos=int(len(gx)), n_dentro=int(dentro.sum()), fora=[float(v) for v in gx[~dentro]],
                 acima=[float(v) for v in gx[~dentro & (gx < lo)]], abaixo=[float(v) for v in gx[~dentro & (gx > hi)]])
print('LOESS: faixa', loess_out['faixa'], 'diagonal dentro em', loess_out['n_dentro'], 'de', loess_out['n_pontos'], '| fora em', np.round(gx[~dentro], 2))

# Curva de decisao (probabilidades Platt)
pts = np.arange(0.05, 0.801, 0.01); prev = yho.mean(); n = len(yho)
def nb(p, pt): pred = p >= pt; tp = (pred & (yho == 1)).sum(); fp = (pred & (yho == 0)).sum(); return tp / n - fp / n * pt / (1 - pt)
NB = {k: np.array([nb(P[k], pt) for pt in pts]) for k in ['XGB_platt', 'LR_platt']}; nb_all = prev - (1 - prev) * pts / (1 - pts)
x = NB['XGB_platt']; ok = (x > nb_all + 1e-9) & (x > 1e-9)
dca = dict(pts=pts.tolist(), xgb=x.tolist(), lr=NB['LR_platt'].tolist(), treat_all=nb_all.tolist(),
           faixa_supera_ambos=[float(pts[ok].min()), float(pts[ok].max())] if ok.any() else None, n_ok=int(ok.sum()),
           xgb_maior_lr=int((x > NB['LR_platt'] + 1e-9).sum()), n_pts=len(pts),
           exemplos={f'{pt:.2f}': dict(xgb=float(x[np.argmin(abs(pts - pt))]), lr=float(NB['LR_platt'][np.argmin(abs(pts - pt))]), all=float(nb_all[np.argmin(abs(pts - pt))])) for pt in [0.2, 0.3, 0.4, 0.5]})
print('DCA: XGB supera tratar-todos e ninguem em', dca['faixa_supera_ambos'], f"({dca['n_ok']}/{len(pts)} limiares contiguos?)", '| XGB > LR em', dca['xgb_maior_lr'], 'de', len(pts))
for k, v in dca['exemplos'].items(): print(f"   limiar {k}: XGB={v['xgb']:.3f} LR={v['lr']:.3f} tratar todos={v['all']:.3f}")
json.dump(dict(met=met, loess=loess_out, dca=dca, prev=float(prev)), open(f'{OUT}/calibracao_v2.json', 'w'), indent=1, default=float)
np.savez(f'{OUT}/calib_probs_v2.npz', yho=yho, gx=gx, gy=gy, lo=lo, hi=hi, **P)
