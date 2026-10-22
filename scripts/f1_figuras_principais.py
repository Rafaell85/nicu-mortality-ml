import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle, Circle, Polygon, FancyArrowPatch
import shap
from sklearn.metrics import roc_curve
from PIL import Image
plt.rcParams['font.family'] = 'Liberation Sans'
FIG = FIG_MAIN
D = json.load(open(f'{OUT}/desempenho_v2.json')); C = json.load(open(f'{OUT}/calibracao_v2.json')); T = json.load(open(f'{OUT}/tabelas_1_S1.json'))
PR = np.load(f'{OUT}/probs_v2.npz'); CP = np.load(f'{OUT}/calib_probs_v2.npz'); SH = np.load(f'{OUT}/shap_v2.npz', allow_pickle=True)

def salvar(fig, base):
    fig.savefig(f'{FIG}/{base}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(f'{FIG}/{base}.svg', bbox_inches='tight', facecolor='white')
    fig.savefig(f'{FIG}/{base}.pdf', bbox_inches='tight', facecolor='white'); plt.close(fig)
    Image.open(f'{FIG}/{base}.png').save(f'{FIG}/{base}.tiff', dpi=(300, 300), compression='tiff_lzw'); print(base)
def fmt(v, lang): s = f'{v:.2f}'.replace('-', '\u2212'); return s.replace('.', ',') if lang == 'pt' else s
def virgula(*axes):
    """Eixos com virgula decimal (versao PT): envolve o ScalarFormatter original e troca o ponto."""
    from matplotlib.ticker import FuncFormatter
    for a in axes:
        for axis in (a.xaxis, a.yaxis):
            sf = axis.get_major_formatter()
            def f(v, pos, sf=sf, axis=axis): sf.set_locs(axis.get_majorticklocs()); return sf(v, pos).replace('.', ',')
            axis.set_major_formatter(FuncFormatter(f))

# ---------------- FIGURA 1: fluxograma ----------------
def fig1(lang):
    L = {'pt': ['BASE DE DADOS\nINSTITUCIONAL (616 registros)', 'REGISTROS DUPLICADOS\nREMOVIDOS (n = 9)', 'AUDITORIA DE\nINTEGRIDADE DOS DADOS', 'CONTROLE DE VAZAMENTO\nDE INFORMAÇÃO', 'ENGENHARIA DE\nVARIÁVEIS (54 \u2192 15)',
                  f'CONJUNTO DE\nDESENVOLVIMENTO (n = {T["n_dev"]})', 'VALIDAÇÃO CRUZADA +\nAJUSTE DE HIPERPARÂMETROS', f'CONJUNTO DE\nTESTE (n = {T["n_ho"]})', 'AVALIAÇÃO DE\nDESEMPENHO', 'INTERPRETAÇÃO DO\nMODELO (SHAP)'],
         'en': ['INSTITUTIONAL\nDATABASE (616 records)', 'DUPLICATE RECORDS\nREMOVED (n = 9)', 'DATA INTEGRITY\nAUDIT', 'INFORMATION LEAKAGE\nCONTROL', 'FEATURE\nENGINEERING (54 \u2192 15)',
                  f'DEVELOPMENT\nSET (n = {T["n_dev"]})', 'CROSS-VALIDATION +\nHYPERPARAMETER TUNING', f'TEST SET\n(n = {T["n_ho"]})', 'PERFORMANCE\nEVALUATION', 'MODEL\nINTERPRETATION (SHAP)']}[lang]
    B = {'pt': [('Preditores:', ' 15 variáveis disponíveis à admissão (peso ao nascer, idade gestacional, Apgar 5º min, tempo até admissão,'), ('', 'idade materna, gestações, abortos, consultas de pré-natal, sexo, gemelaridade, parto cesárea,'),
                ('', 'intercorrência gestacional, reanimação em sala de parto, procedência, local de nascimento)'), ('Desfecho:', ' óbito hospitalar (binário)'),
                (f'Amostra:', f' {T["n"]} recém-nascidos após remoção de 9 registros duplicados ({T["obitos"]} óbitos, {T["obitos"]/T["n"]*100:.1f}%)'.replace('.', ',')),
                ('Divisão:', f' {T["n_dev"]} desenvolvimento / {T["n_ho"]} teste independente, estratificada pelo desfecho'),
                ('Modelos:', ' regressão logística, random forest, XGBoost, LightGBM'), ('Métricas:', ' AUROC, AUPRC, escore de Brier, sensibilidade, especificidade, MCC')],
         'en': [('Predictors:', ' 15 variables available at admission (birth weight, gestational age, 5-min Apgar, time to admission,'), ('', 'maternal age, pregnancies, miscarriages, prenatal visits, sex, twin pregnancy, cesarean delivery,'),
                ('', 'gestational complication, delivery room resuscitation, origin, birth setting)'), ('Outcome:', ' in-hospital death (binary)'),
                ('Sample:', f' {T["n"]} neonates after removal of 9 duplicate records ({T["obitos"]} deaths, {T["obitos"]/T["n"]*100:.1f}%)'),
                ('Split:', f' {T["n_dev"]} development / {T["n_ho"]} independent test, stratified by outcome'),
                ('Models:', ' logistic regression, random forest, XGBoost, LightGBM'), ('Metrics:', ' AUROC, AUPRC, Brier score, sensitivity, specificity, MCC')]}[lang]
    fig, ax = plt.subplots(figsize=(14.5, 9.6)); ax.set_xlim(0, 14.5); ax.set_ylim(0, 9.6); ax.axis('off')
    def box(x, y, w, h, text, dashed=True, fs=8.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc='white', ec='black', lw=1.0, ls=(0, (4, 3)) if dashed else '-'))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs)
    def arrow(x1, y1, x2, y2, dashed=True):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9, lw=0.9, color='0.35', ls=(0, (3, 3)) if dashed else '-'))
    # icones (coluna esquerda)
    def ic_db(x, y):
        for k, dy in enumerate([0.0, 0.16, 0.32]): ax.add_patch(Ellipse((x, y + dy), 0.44, 0.14, fc='white', ec='black', lw=1.0, zorder=3 - k))
        ax.add_patch(Rectangle((x - 0.22, y), 0.44, 0.32, fc='white', ec='none')); ax.plot([x - 0.22, x - 0.22], [y, y + 0.32], color='black', lw=1); ax.plot([x + 0.22, x + 0.22], [y, y + 0.32], color='black', lw=1)
        ax.add_patch(Ellipse((x, y + 0.32), 0.44, 0.14, fc='white', ec='black', lw=1.0, zorder=4))
    def ic_dup(x, y):
        ax.add_patch(Rectangle((x - 0.24, y - 0.1), 0.34, 0.42, fc='white', ec='black', lw=1.0)); ax.add_patch(Rectangle((x - 0.1, y + 0.02), 0.34, 0.42, fc='white', ec='black', lw=1.0))
    def ic_list(x, y):
        ax.add_patch(Rectangle((x - 0.22, y - 0.05), 0.44, 0.5, fc='white', ec='black', lw=1.0))
        for dy in [0.32, 0.2, 0.08]: ax.plot([x - 0.12, x + 0.12], [y + dy, y + dy], color='black', lw=0.9)
    def ic_check(x, y):
        ax.add_patch(Circle((x, y + 0.2), 0.24, fc='white', ec='black', lw=1.0)); ax.plot([x - 0.11, x - 0.03, x + 0.13], [y + 0.2, y + 0.1, y + 0.3], color='black', lw=1.4)
    def ic_funnel(x, y):
        ax.add_patch(Polygon([[x - 0.26, y + 0.45], [x + 0.26, y + 0.45], [x + 0.05, y + 0.18], [x + 0.05, y - 0.05], [x - 0.05, y - 0.05], [x - 0.05, y + 0.18]], closed=True, fc='white', ec='black', lw=1.0))
    ys = [8.35, 7.2, 6.05, 4.9, 3.75]; icons = [ic_db, ic_dup, ic_list, ic_check, ic_funnel]
    for i, (yb, ic) in enumerate(zip(ys, icons)):
        ic(0.75, yb + 0.15); box(1.55, yb, 2.6, 0.82, L[i], dashed=(i < 4))
        if i < 4: arrow(2.85, yb, 2.85, yb - 0.33)
    # bloco de metodos (direita, topo)
    ax.add_patch(FancyBboxPatch((4.75, 5.55), 9.4, 3.62, boxstyle='round,pad=0.02,rounding_size=0.15', fc='white', ec='black', lw=1.0, ls=(0, (4, 3))))
    yy = 8.82
    for k, v in B:
        ax.text(5.0, yy, k, fontsize=8.6, fontweight='bold', va='top', ha='left'); ax.text(5.0 + (0.98 if k else 0.98), yy, v if k else '   ' + v, fontsize=8.6, va='top', ha='left'); yy -= 0.44
    # fluxo inferior
    box(3.55, 2.55, 2.5, 0.85, L[5]); box(6.5, 2.55, 2.9, 0.85, L[6]); box(3.55, 0.65, 2.5, 0.85, L[7])
    box(9.75, 1.55, 2.1, 0.9, L[8], dashed=False); box(12.05, 1.55, 2.2, 0.9, L[9], dashed=False)
    arrow(2.85, 3.75, 2.85, 2.0); ax.plot([2.85, 3.55], [2.97, 2.97], color='0.35', lw=0.9, ls=(0, (3, 3))); ax.plot([2.85, 3.55], [1.07, 1.07], color='0.35', lw=0.9, ls=(0, (3, 3)))
    arrow(6.05, 2.97, 6.5, 2.97); arrow(9.4, 2.97, 9.9, 2.45); arrow(6.05, 1.07, 9.75, 1.85); arrow(11.85, 2.0, 12.05, 2.0, dashed=False)
    salvar(fig, 'Figura1_Fluxograma_PT' if lang == 'pt' else 'Figure1_Flowchart_EN')

# ---------------- FIGURA 2: calibracao flexivel + DCA ----------------
def fig2(lang):
    yf = CP['yho'].astype(float); gx, gy, lo, hi = CP['gx'], CP['gy'], CP['lo'], CP['hi']
    import statsmodels.api as sm
    grid = np.linspace(0.02, 0.98, 97)
    def lo_grid(p):
        o = np.argsort(p); fit = sm.nonparametric.lowess(yf[o], p[o], frac=0.7, it=0, return_sorted=True); g = grid[(grid >= p.min()) & (grid <= p.max())]
        return g, np.clip(np.interp(g, fit[:, 0], fit[:, 1]), 0, 1)
    R = {'pt': dict(xa='Probabilidade prevista', ya='Fração observada de óbitos', ideal='Calibração perfeita', xr='XGBoost (bruto)', xp='XGBoost (Platt)', lr='Regressão logística (Platt)', band='IC 95% (XGBoost Platt)', xb='Limiar de probabilidade', yb='Benefício líquido', ta='Tratar todos', tn='Tratar ninguém'),
         'en': dict(xa='Predicted probability', ya='Observed fraction of deaths', ideal='Perfect calibration', xr='XGBoost (raw)', xp='XGBoost (Platt)', lr='Logistic regression (Platt)', band='95% CI (XGBoost Platt)', xb='Threshold probability', yb='Net benefit', ta='Treat all', tn='Treat none')}[lang]
    FS = dict(tick=11, label=12, leg=10, letter=17)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
    # Painel A: tons de cinza separados por valor E por tracado (banda clara; referencia preta fina tracejada; bruto cinza escuro traco-ponto; Platt pretos solido/pontilhado)
    a1.fill_between(gx, lo, hi, color='0.90', lw=0, label=R['band']); a1.plot([0, 1], [0, 1], ls='--', color='black', lw=1.0, label=R['ideal'])
    x, yv = lo_grid(CP['XGB_raw']); a1.plot(x, yv, color='0.45', ls=(0, (6, 2, 1, 2)), lw=2, label=R['xr']); a1.plot(gx, gy, color='black', lw=2.2, label=R['xp'])
    x, yv = lo_grid(CP['LR_platt']); a1.plot(x, yv, color='black', ls=':', lw=2.2, label=R['lr'])
    a1.set_xlim(0, 1); a1.set_ylim(0, 1); a1.set_xlabel(R['xa'], fontsize=FS['label']); a1.set_ylabel(R['ya'], fontsize=FS['label']); a1.legend(frameon=False, fontsize=FS['leg'], loc='upper left')
    pts = np.array(C['dca']['pts']); a2.plot(pts, C['dca']['treat_all'], color='0.45', lw=1.6, label=R['ta']); a2.axhline(0, color='black', ls='--', lw=1.0, label=R['tn'])
    a2.plot(pts, C['dca']['xgb'], color='black', lw=2.2, label=R['xp']); a2.plot(pts, C['dca']['lr'], color='black', ls=':', lw=2.2, label=R['lr'])
    a2.set_ylim(-0.05, 0.40); a2.set_xlim(0.05, 0.80); a2.set_xlabel(R['xb'], fontsize=FS['label']); a2.set_ylabel(R['yb'], fontsize=FS['label']); a2.legend(frameon=False, fontsize=FS['leg'])
    for a, s_ in ((a1, 'A'), (a2, 'B')):
        a.tick_params(labelsize=FS['tick'])
        for s in ['top', 'right']: a.spines[s].set_visible(False)
    if lang == 'pt': virgula(a1, a2)
    plt.tight_layout(w_pad=3)
    for a, s_ in ((a1, 'A'), (a2, 'B')):
        bb = a.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        fig.text(bb.x0, bb.y1 + 0.01, s_, fontsize=FS['letter'], fontweight='bold', ha='left', va='bottom')
    salvar(fig, 'Figura2_CalibracaoFlexivel_DCA_PT' if lang == 'pt' else 'Figure2_FlexibleCalibration_DCA_EN')

# ---------------- FIGURA 3: painel combinado (L) ----------------
def fig3(lang):
    NM = {'pt': {'LR': 'Regressão logística', 'RF': 'Random forest', 'XGB': 'XGBoost', 'LGBM': 'LightGBM'}, 'en': {'LR': 'Logistic regression', 'RF': 'Random forest', 'XGB': 'XGBoost', 'LGBM': 'LightGBM'}}[lang]
    R = {'pt': dict(xa='AUROC (IC 95%)', sens='Sensibilidade', esp='1 − especificidade', area='Área entre as curvas', dl='Teste de DeLong\nΔAUC = {d}\nIC 95% {lo} a {hi}\np bicaudal = {p}',
                    shap_x='Valor SHAP (impacto na saída do modelo)', shap_cb='Valor do preditor', lo='Baixo', hi='Alto'),
         'en': dict(xa='AUROC (95% CI)', sens='Sensitivity', esp='1 − specificity', area='Area between curves', dl="DeLong's test\nΔAUC = {d}\n95% CI {lo} to {hi}\ntwo-sided p = {p}",
                    shap_x='SHAP value (impact on model output)', shap_cb='Feature value', lo='Low', hi='High')}[lang]
    FS = dict(tick=13, label=14, leg=12, ann=12, letter=22, shap_y=13.5)
    W, H = 13.6, 11.0; fig = plt.figure(figsize=(W, H))
    def ax_in(x0, y0, w, h): return fig.add_axes([x0 / W, y0 / H, w / W, h / H])
    aA = ax_in(1.85, 6.55, 3.7, 3.85); aB = ax_in(1.85, 0.95, 3.7, 4.5); aC = ax_in(9.45, 0.95, 3.35, 9.45)
    ordem = sorted(['LR', 'RF', 'XGB', 'LGBM'], key=lambda k: D['res'][k]['holdout']['AUROC'])
    for i, k in enumerate(ordem):
        auc = D['res'][k]['holdout']['AUROC']; lo, hi = D['res'][k]['auroc_ci']
        aA.errorbar(auc, i, xerr=[[auc - lo], [hi - auc]], fmt='o', color='black', capsize=4, lw=1.6, markersize=8)
        aA.text(hi + 0.02, i + 0.22, f"{fmt(auc, lang)} ({fmt(lo, lang)}–{fmt(hi, lang)})", fontsize=FS['ann'], va='center')
    aA.set_yticks(range(4)); aA.set_yticklabels([NM[k] for k in ordem]); aA.axvline(0.5, ls='--', color='black', lw=1); aA.set_xlim(0.45, 1.15); aA.set_ylim(-0.6, 3.6)
    aA.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); aA.set_xticklabels([fmt(v, lang)[:3] for v in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]])
    aA.set_xlabel(R['xa'], fontsize=FS['label'])
    fx, tx, _ = roc_curve(PR['yho'], PR['ho_XGB']); fl, tl, _ = roc_curve(PR['yho'], PR['ho_LR']); g = np.linspace(0, 1, 500)
    ix, il = np.interp(g, fx, tx), np.interp(g, fl, tl); aB.fill_between(g, ix, il, color='0.85', lw=0, label=R['area'])
    aB.plot(fx, tx, color='black', lw=2.2, label=f"XGBoost (AUC = {fmt(D['res']['XGB']['holdout']['AUROC'], lang)})"); aB.plot(fl, tl, color='0.4', lw=2.2, ls='--', label=f"{NM['LR']} (AUC = {fmt(D['res']['LR']['holdout']['AUROC'], lang)})")
    aB.plot([0, 1], [0, 1], ':', color='black', lw=0.9); dl = D['delong']['XGB_vs_LR']
    aB.text(0.97, 0.26, R['dl'].format(d=fmt(dl['delta'], lang), lo=fmt(dl['ci'][0], lang), hi=fmt(dl['ci'][1], lang), p=f"{dl['p']:.3f}".replace('.', ',' if lang == 'pt' else '.')),
            fontsize=FS['ann'], ha='right', va='bottom', bbox=dict(boxstyle='round', fc='white', ec='black', lw=0.8))
    aB.set_xlabel(R['esp'], fontsize=FS['label']); aB.set_ylabel(R['sens'], fontsize=FS['label']); aB.legend(loc='lower right', fontsize=FS['leg'], frameon=False)
    for a in (aA, aB):
        a.tick_params(labelsize=FS['tick'])
        for s in ['top', 'right']: a.spines[s].set_visible(False)
    if lang == 'pt': virgula(aB)
    plt.sca(aC); cols = list(SH['cols']); rot = ROTULOS if lang == 'pt' else ROTULOS_EN
    import shap.plots._labels as SL; SL.labels.update(VALUE=R['shap_x'], FEATURE_VALUE=R['shap_cb'], FEATURE_VALUE_LOW=R['lo'], FEATURE_VALUE_HIGH=R['hi'])
    np.random.seed(SEED)  # ordem de desenho dos pontos do beeswarm (shap embaralha sem semente)
    shap.summary_plot(SH['sv'], pd.DataFrame(SH['Xdev'], columns=cols).rename(columns=rot), show=False, max_display=15, plot_size=None, color_bar=True, color_bar_label=R['shap_cb'])
    aC.tick_params(axis='y', labelsize=FS['shap_y']); aC.tick_params(axis='x', labelsize=FS['tick']); aC.xaxis.label.set_size(FS['label'])
    aC.set_xticks([-0.5, 0, 0.5, 1.0, 1.5]); aC.set_xticklabels([('\u22120,5', '0,0', '0,5', '1,0', '1,5') if lang == 'pt' else ('\u22120.5', '0.0', '0.5', '1.0', '1.5')][0])
    cb = [a for a in fig.axes if a not in (aA, aB, aC)][0]; cb.tick_params(labelsize=FS['tick']); cb.yaxis.label.set_size(FS['label'])
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    bb = {k: a.get_tightbbox(rend).transformed(fig.transFigure.inverted()) for k, a in (('A', aA), ('B', aB), ('C', aC))}
    x_esq = min(bb['A'].x0, bb['B'].x0)  # letras A e B alinhadas na mesma coluna (borda esquerda do rotulo mais longo)
    for k in ('A', 'B', 'C'):
        fig.text(x_esq if k in 'AB' else bb[k].x0, bb[k].y1 + 0.006, k, fontsize=FS['letter'], fontweight='bold', ha='left', va='bottom')
    salvar(fig, 'Figura3_PainelCombinado_PT' if lang == 'pt' else 'Figure3_CombinedPanel_EN')

for lang in ['pt', 'en']: fig1(lang); fig2(lang); fig3(lang)
