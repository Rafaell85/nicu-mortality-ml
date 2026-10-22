import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import shap
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_curve, brier_score_loss, confusion_matrix
from sklearn.calibration import calibration_curve
from PIL import Image
plt.rcParams['font.family'] = 'Liberation Sans'
FIG = FIG_SUPL
D = json.load(open(f'{OUT}/desempenho_v2.json')); C = json.load(open(f'{OUT}/calibracao_v2.json'))
PR = np.load(f'{OUT}/probs_v2.npz'); CP = np.load(f'{OUT}/calib_probs_v2.npz'); SC = np.load(f'{OUT}/shap_choque_v2.npz', allow_pickle=True)
NM = {'pt': {'LR': 'Regressão logística', 'RF': 'Random forest', 'XGB': 'XGBoost', 'LGBM': 'LightGBM'}, 'en': {'LR': 'Logistic regression', 'RF': 'Random forest', 'XGB': 'XGBoost', 'LGBM': 'LightGBM'}}
COR = {'XGB': '#1f5f8b', 'LGBM': '#e69f00', 'RF': '#009e73', 'LR': '#8b1a1a'}
def salvar(fig, base):
    fig.savefig(f'{FIG}/{base}.png', dpi=300, bbox_inches='tight', facecolor='white'); fig.savefig(f'{FIG}/{base}.svg', bbox_inches='tight', facecolor='white')
    fig.savefig(f'{FIG}/{base}.pdf', bbox_inches='tight', facecolor='white'); plt.close(fig)
    Image.open(f'{FIG}/{base}.png').save(f'{FIG}/{base}.tiff', dpi=(300, 300), compression='tiff_lzw'); print(base)
def virgula(*axes):
    from matplotlib.ticker import FuncFormatter
    for a in axes:
        for axis in (a.xaxis, a.yaxis):
            sf = axis.get_major_formatter()
            def f(v, pos, sf=sf, axis=axis): sf.set_locs(axis.get_majorticklocs()); return sf(v, pos).replace('.', ',')
            axis.set_major_formatter(FuncFormatter(f))
def f3(v, lang): return f'{v:.3f}'.replace('.', ',') if lang == 'pt' else f'{v:.3f}'
yho_ = PR['yho']

def figS1(lang):
    fig, ax = plt.subplots(figsize=(6, 5.8))
    for k in ['XGB', 'LGBM', 'RF', 'LR']:
        fx, tx, _ = roc_curve(yho_, PR[f'ho_{k}']); ax.plot(fx, tx, color=COR[k], lw=1.8, label=f"{NM[lang][k]} (AUC = {f3(D['res'][k]['holdout']['AUROC'], lang)})")
    ax.plot([0, 1], [0, 1], 'k--', lw=0.9, label=('Referência' if lang == 'pt' else 'Reference') + ' (AUC = ' + ('0,500' if lang == 'pt' else '0.500') + ')')
    ax.set_xlabel('1 \u2212 especificidade' if lang == 'pt' else '1 \u2212 specificity'); ax.set_ylabel('Sensibilidade' if lang == 'pt' else 'Sensitivity'); ax.legend(loc='lower right', fontsize=9, frameon=False)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    salvar(fig, 'FiguraS1_CurvasROC_PT' if lang == 'pt' else 'FigureS1_ROCCurves_EN')

def figS2(lang):
    fig, axs = plt.subplots(2, 2, figsize=(8, 8.2)); lab = ['Alta', 'Óbito'] if lang == 'pt' else ['Discharge', 'Death']
    for ax, k in zip(axs.ravel(), ['XGB', 'LGBM', 'LR', 'RF']):
        h = D['res'][k]['holdout']; cm = np.array([[h['TN'], h['FP']], [h['FN'], h['TP']]])
        ax.imshow(np.zeros((2, 2)), cmap='Greys', vmin=0, vmax=1, alpha=0.08)
        for i in range(2):
            for j in range(2): ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=16, fontweight='bold')
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(lab, fontsize=9); ax.set_yticklabels(lab, fontsize=9)
        ax.set_xlabel('Previsto' if lang == 'pt' else 'Predicted', fontsize=9); ax.set_ylabel('Observado' if lang == 'pt' else 'Observed', fontsize=9)
        ax.axhline(0.5, color='black', lw=0.8); ax.axvline(0.5, color='black', lw=0.8)
        ax.set_title(f"{NM[lang][k]}\n({'sensib.' if lang == 'pt' else 'sens.'}={f3(h['Sens'], lang)}  {'espec.' if lang == 'pt' else 'spec.'}={f3(h['Espec'], lang)})", fontsize=9, fontweight='bold')
    plt.tight_layout(); salvar(fig, 'FiguraS2_MatrizConfusao_PT' if lang == 'pt' else 'FigureS2_ConfusionMatrix_EN')

def figS3(lang):
    p = PR['ho_XGB']; thr = D['res']['XGB']['thr']; g = np.linspace(0, 1, 400); fig, ax = plt.subplots(figsize=(8.5, 5))
    for val, lab, cor, hat in [(0, 'Alta' if lang == 'pt' else 'Discharge', '0.7', None), (1, 'Óbito' if lang == 'pt' else 'Death', '0.45', '//')]:
        kd = gaussian_kde(p[yho_ == val])(g); ax.fill_between(g, kd, color=cor, alpha=0.6, hatch=hat, edgecolor='black', lw=1.2, label=f'{lab} (n={int((yho_ == val).sum())})')
    ax.axvline(thr, color='black', ls='--', lw=1.5); ax.text(thr + 0.02, ax.get_ylim()[1] * 0.9, ('Limiar de decisão\n(' if lang == 'pt' else 'Decision threshold\n(') + f3(thr, lang) + ')', fontsize=10)
    ax.set_xlabel('Probabilidade prevista de óbito' if lang == 'pt' else 'Predicted probability of death'); ax.set_ylabel('Densidade' if lang == 'pt' else 'Density'); ax.set_xlim(0, 1); ax.legend(frameon=False, fontsize=10)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    salvar(fig, 'FiguraS3_DistribuicaoProbabilidades_PT' if lang == 'pt' else 'FigureS3_ProbabilityDistribution_EN')

def figS4(lang):
    cols = list(SC['cols']); rot = dict(ROTULOS if lang == 'pt' else ROTULOS_EN); rot['diag_choque'] = 'Choque refratário (diagnóstico)' if lang == 'pt' else 'Refractory shock (diagnosis)'
    import shap.plots._labels as SL
    SL.labels.update(VALUE='Valor SHAP (impacto na saída do modelo)' if lang == 'pt' else 'SHAP value (impact on model output)', FEATURE_VALUE_LOW='Baixo' if lang == 'pt' else 'Low', FEATURE_VALUE_HIGH='Alto' if lang == 'pt' else 'High')
    np.random.seed(SEED)
    shap.summary_plot(SC['sv'], pd.DataFrame(SC['X'], columns=cols).rename(columns=rot), show=False, max_display=16, plot_size=(8.0, 7.0), color_bar_label='Valor do preditor' if lang == 'pt' else 'Feature value')
    ax = plt.gca(); ax.set_xticks([-1, 0, 1, 2, 3]) if ax.get_xlim()[1] > 2 else None
    if lang == 'pt': ax.set_xticklabels([t.get_text().replace('.', ',') for t in ax.get_xticklabels()])
    plt.tight_layout()
    salvar(plt.gcf(), 'FiguraS4_SHAP_Choque_PT' if lang == 'pt' else 'FigureS4_SHAP_Shock_EN')

def figS5(lang):
    FS = dict(tick=11, label=12, leg=10)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 7.4), gridspec_kw={'height_ratios': [3, 1.3]})
    a1.plot([0, 1], [0, 1], 'k--', lw=0.9, label='Calibração perfeita' if lang == 'pt' else 'Perfect calibration')
    est = {'XGB_raw': dict(color='0.45', ls='--', mfc='white', mec='0.45', lab='XGBoost bruto' if lang == 'pt' else 'XGBoost raw'),
           'XGB_platt': dict(color='black', ls='-', mfc='black', mec='black', lab='XGBoost + Platt')}
    for k, e in est.items():
        p = CP[k]; m = C['met'][k]; ft, mp = calibration_curve(yho_, p, n_bins=10, strategy='quantile')
        a1.plot(mp, ft, marker='o', ls=e['ls'], color=e['color'], mfc=e['mfc'], mec=e['mec'], mew=1.4, lw=1.6, markersize=6.5, clip_on=False, zorder=3 if k == 'XGB_platt' else 2,
                label=f"{e['lab']} (Brier = {f3(m['brier'], lang)}; ECE = {f3(m['ece'], lang)})")
    a1.set_xlim(0, 1); a1.set_ylim(0, 1); a1.set_xlabel('Probabilidade prevista média (por decil)' if lang == 'pt' else 'Mean predicted probability (by decile)', fontsize=FS['label'])
    a1.set_ylabel('Frequência observada de óbito' if lang == 'pt' else 'Observed frequency of death', fontsize=FS['label']); a1.legend(fontsize=FS['leg'], frameon=False, loc='upper left')
    # Histogramas lado a lado (sem sobreposicao de tons): bruto cinza claro, Platt cinza escuro
    bins = np.linspace(0, 1, 21); cen = (bins[:-1] + bins[1:]) / 2; w = 0.05
    h_raw, _ = np.histogram(CP['XGB_raw'], bins); h_pl, _ = np.histogram(CP['XGB_platt'], bins)
    a2.bar(cen - w / 4, h_raw, width=w / 2, color='0.78', edgecolor='black', lw=0.4, label=est['XGB_raw']['lab'])
    a2.bar(cen + w / 4, h_pl, width=w / 2, color='0.25', edgecolor='black', lw=0.4, label=est['XGB_platt']['lab'])
    a2.set_xlim(0, 1); a2.set_xlabel('Probabilidade prevista' if lang == 'pt' else 'Predicted probability', fontsize=FS['label']); a2.set_ylabel('Nº de pacientes' if lang == 'pt' else 'No. of patients', fontsize=FS['label']); a2.legend(fontsize=FS['leg'], frameon=False)
    for a in (a1, a2):
        a.tick_params(labelsize=FS['tick'])
        for s_ in ['top', 'right']: a.spines[s_].set_visible(False)
    if lang == 'pt': virgula(a1, a2)
    plt.tight_layout(); salvar(fig, 'FiguraS5_DiagramaConfiabilidade_PT' if lang == 'pt' else 'FigureS5_ReliabilityDiagram_EN')

for lang in ['pt', 'en']: figS1(lang); figS2(lang); figS3(lang); figS4(lang); figS5(lang)
