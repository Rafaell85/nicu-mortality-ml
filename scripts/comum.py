import os, warnings, json, numpy as np, pandas as pd
# Caminhos do repositorio: data/ (nao distribuida), results/ (saidas agregadas) e figures/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('NICU_DATA', os.path.join(ROOT, 'data'))
OUT = os.environ.get('NICU_RESULTS', os.path.join(ROOT, 'results'))
FIG_MAIN, FIG_SUPL, LOGS = os.path.join(ROOT, 'figures', 'main'), os.path.join(ROOT, 'figures', 'supplementary'), os.path.join(OUT, 'logs')
for _d in (OUT, FIG_MAIN, FIG_SUPL, LOGS): os.makedirs(_d, exist_ok=True)
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 42
M = pd.read_excel(f'{DATA}/matriz_v2.xlsx', sheet_name='MATRIZ_MODELAGEM')
dic = pd.read_excel(f'{DATA}/matriz_v2.xlsx', sheet_name='DICIONARIO_FEATURES')
def grupo(g): return dic.loc[dic.grupo == g, 'feature'].tolist()
PRIMARIO = grupo('PRIMARIO'); INTERV = grupo('SENSIB_INTERVENCAO'); LAB = grupo('SENSIB_LAB')
ROTULOS = dict(zip(dic['feature'], dic['rotulo_exibicao']))
ROTULOS_EN = {'peso_nascer_g':'Birth weight (g)','apgar_5min':'5-minute Apgar score','idade_gestacional_sem':'Gestational age (weeks)',
    'procedencia_interior':'Origin outside the state capital','tempo_ate_admissao_min':'Time from birth to admission (min)',
    'idade_materna_anos':'Maternal age (years)','num_gestacoes':'Number of pregnancies','reanimacao_sala_parto':'Delivery room resuscitation',
    'parto_cesarea':'Cesarean delivery','num_consultas_prenatal':'Prenatal care visits','sexo_masculino':'Male sex',
    'intercorrencia_gestacional':'Gestational complication','num_abortos':'Previous miscarriages','gemelaridade':'Twin pregnancy',
    'nascimento_extra_hospitalar':'Out-of-hospital birth'}
CONT = ['peso_nascer_g','idade_gestacional_sem','apgar_5min','tempo_ate_admissao_min','idade_materna_anos','num_gestacoes','num_abortos','num_consultas_prenatal']
BIN = [f for f in PRIMARIO if f not in CONT]

y = M['obito'].astype(int).values
X = M[PRIMARIO].copy()
idx = np.arange(len(y))
i_dev, i_ho = train_test_split(idx, test_size=0.20, stratify=y, random_state=SEED)
Xdev, Xho = X.iloc[i_dev], X.iloc[i_ho]
ydev, yho = y[i_dev], y[i_ho]
spw = (ydev == 0).sum() / (ydev == 1).sum()

cv_tune = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
cv_oof = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

def _log_tempo(df):
    df = df.copy()
    if 'tempo_ate_admissao_min' in df.columns:
        df['tempo_ate_admissao_min'] = np.log1p(df['tempo_ate_admissao_min'])
    return df

def make_model(nome, p, spw_=None):
    spw_ = spw if spw_ is None else spw_
    if nome == 'LR':   # transformacao logaritmica do tempo (a priori, modelos lineares), conforme Metodos
        return Pipeline([('log', FunctionTransformer(_log_tempo)), ('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()),
                         ('m', LogisticRegression(max_iter=2000, class_weight='balanced', C=p['C'], random_state=SEED))])
    if nome == 'RF':
        return Pipeline([('imp', SimpleImputer(strategy='median')),
                         ('m', RandomForestClassifier(class_weight='balanced', random_state=SEED, n_jobs=1, **p))])
    if nome == 'XGB':
        return Pipeline([('m', XGBClassifier(eval_metric='logloss', scale_pos_weight=spw_, random_state=SEED, n_jobs=1, tree_method='hist', **p))])
    if nome == 'LGBM':
        return Pipeline([('m', LGBMClassifier(class_weight='balanced', random_state=SEED, n_jobs=1, verbose=-1, **p))])
    raise ValueError(nome)

def load_best():
    return json.load(open(f'{OUT}/best_params_v2.json'))

def ece(yt, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1]) if i < bins - 1 else (p >= edges[i]) & (p <= edges[i + 1])
        if m.sum() > 0: e += m.mean() * abs(yt[m].mean() - p[m].mean())
    return e
