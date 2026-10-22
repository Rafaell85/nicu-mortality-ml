import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from comum import make_model, load_best, PRIMARIO, OUT, DATA, SEED
best = load_best()

novo = pd.read_excel(f'{DATA}/Banco_UTIN_MAX_25_09_2026.xlsx', sheet_name='dados_analise').sort_values('id').reset_index(drop=True)
velho = pd.read_excel(f'{DATA}/banco_max_features_final.xlsx', sheet_name='MATRIZ_MODELAGEM')
MAPA = {'peso_nascer_g':'peso_nasc_g','idade_gestacional_sem':'ig_semanas','apgar_5min':'apgar5','tempo_ate_admissao_min':'tempo_ate_admissao_min',
 'idade_materna_anos':'idade_materna','num_gestacoes':'n_gestacao','num_abortos':'n_aborto','num_consultas_prenatal':'n_consultas_pn',
 'sexo_masculino':'sexo_masculino','gemelaridade':'gemelar','parto_cesarea':'parto_cesareo','intercorrencia_gestacional':'intercorrencia_gestacao',
 'reanimacao_sala_parto':'reanimacao_sp','procedencia_interior':'procedente_interior','nascimento_extra_hospitalar':'nascido_domicilio_transito'}
M616 = pd.DataFrame({'id': novo['id'], 'obito': novo['obito'].astype(int), **{f: pd.to_numeric(novo[c], errors='coerce') for f, c in MAPA.items()}})
PARES = [(259,494),(261,493),(275,447),(276,500),(277,495),(279,501),(284,303),(557,583),(563,587)]
rem = [b for _, b in PARES]
A = M616[~M616.id.isin(rem)].reset_index(drop=True)                      # mantem primeiro (V11)
B = M616.copy()
for a, b in PARES:                                                       # mesma posicao do primeiro, valores do segundo
    B.loc[B.id == a, PRIMARIO] = M616.loc[M616.id == b, PRIMARIO].values
B = B[~B.id.isin(rem)].reset_index(drop=True)
V = pd.DataFrame({'obito': velho['obito'].astype(int), **{f: pd.to_numeric(velho[f], errors='coerce') for f in PRIMARIO}})  # base antiga, 616

def avaliar(df, nome):
    X, y = df[PRIMARIO], df['obito'].values
    res = {}
    for seed, tag in [(SEED, 'canonico')] + [(s, f's{s}') for s in range(1, 21)]:
        ii = np.arange(len(y)); dv, ho = train_test_split(ii, test_size=0.20, stratify=y, random_state=seed)
        spw = (y[dv] == 0).sum() / (y[dv] == 1).sum()
        for nm in ['XGB', 'LR']:
            m = make_model(nm, best[nm], spw_=spw).fit(X.iloc[dv], y[dv])
            res.setdefault(nm, {})[tag] = roc_auc_score(y[ho], m.predict_proba(X.iloc[ho])[:, 1])
    xr = np.array([res['XGB'][f's{s}'] for s in range(1, 21)]); lr = np.array([res['LR'][f's{s}'] for s in range(1, 21)])
    out = dict(n=len(df), obitos=int(y.sum()), xgb_canon=res['XGB']['canonico'], lr_canon=res['LR']['canonico'],
               xgb_rep=xr.mean(), lr_rep=lr.mean(), delta_rep=(xr - lr).mean(), vitorias=int((xr > lr).sum()))
    print(f"{nome:42s} n={out['n']} ob={out['obitos']} | canônico XGB={out['xgb_canon']:.3f} LR={out['lr_canon']:.3f} | 20 divisões XGB={out['xgb_rep']:.3f} LR={out['lr_rep']:.3f} Δ={out['delta_rep']:+.3f} XGB vence {out['vitorias']}/20")
    return out
R = {}
R['antiga_616'] = avaliar(V, 'Base antiga (616, sem correções)')
R['nova_616_sem_dedup'] = avaliar(M616, 'Base nova sem dedup (616, corrigida)')
R['nova_607_primeiro'] = avaliar(A, 'Base nova dedup, 1º registro (V11)')
R['nova_607_segundo'] = avaliar(B, 'Base nova dedup, 2º registro')
json.dump(R, open(f'{OUT}/sensibilidade_duplicatas_v2.json', 'w'), indent=1, default=float)
