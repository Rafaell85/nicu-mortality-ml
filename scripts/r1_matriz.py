"""Constroi a matriz de modelagem v2 (base revisada de 25/09/2026, deduplicada).
Entradas: Banco_UTIN_MAX_25_09_2026.xlsx (base revisada) e banco_max_features_final.xlsx
(matriz antiga, usada so para o dicionario de features e para o hemograma, que nao esta na base revisada).
Saida: matriz_v2.xlsx (abas MATRIZ_MODELAGEM, DICIONARIO_FEATURES, DUPLICACOES_REMOVIDAS) e coorte_v2.json."""
import os, pandas as pd, numpy as np, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('NICU_DATA', os.path.join(ROOT, 'data')); OUT = os.environ.get('NICU_RESULTS', os.path.join(ROOT, 'results')); os.makedirs(OUT, exist_ok=True)
novo = pd.read_excel(f'{DATA}/Banco_UTIN_MAX_25_09_2026.xlsx', sheet_name='dados_analise').sort_values('id').reset_index(drop=True)
velho = pd.read_excel(f'{DATA}/banco_max_features_final.xlsx', sheet_name='MATRIZ_MODELAGEM')
dic_velho = pd.read_excel(f'{DATA}/banco_max_features_final.xlsx', sheet_name='DICIONARIO_FEATURES')
assert len(novo) == 616 and len(velho) == 616 and (novo['id'].values == np.arange(1, 617)).all()

MAPA_PRIM = {
 'peso_nascer_g':'peso_nasc_g','idade_gestacional_sem':'ig_semanas','apgar_5min':'apgar5','tempo_ate_admissao_min':'tempo_ate_admissao_min',
 'idade_materna_anos':'idade_materna','num_gestacoes':'n_gestacao','num_abortos':'n_aborto','num_consultas_prenatal':'n_consultas_pn',
 'sexo_masculino':'sexo_masculino','gemelaridade':'gemelar','parto_cesarea':'parto_cesareo','intercorrencia_gestacional':'intercorrencia_gestacao',
 'reanimacao_sala_parto':'reanimacao_sp','procedencia_interior':'procedente_interior','nascimento_extra_hospitalar':'nascido_domicilio_transito'}
MAPA_INTERV = {'hipotermia_terapeutica':'int_hipotermia_terap','surfactante':'int_surfactante','antibiotico':'int_antibiotico',
 'procedimento_invasivo':'int_proc_invasivo','ventilacao_invasiva':'int_vent_invasiva','ventilacao_nao_invasiva':'int_vent_nao_invasiva',
 'gasometria_realizada':'int_gasometria','droga_vasoativa':'int_droga_vasoativa'}
LAB = ['hemoglobina','hematocrito','leucocitos','segmentados','linfocitos','monocitos','basofilos','plaquetas']
BAIXA = {'comorbidade_materna':'comorbidade_materna','vdrl_reagente':'vdrl_reagente','corticoide_antenatal':'corticoide_antenatal'}

M = pd.DataFrame({'id': novo['id'], 'obito': novo['obito'].astype(int)})
for f, c in {**MAPA_PRIM, **MAPA_INTERV, **BAIXA}.items():
    M[f] = pd.to_numeric(novo[c], errors='coerce')
for f in LAB:  # hemograma so existe no banco antigo; alinhado por id (= indice antigo + 1)
    M[f] = pd.to_numeric(velho[f], errors='coerce').values
M['diag1'] = pd.to_numeric(novo['diag1'], errors='coerce')
for f in MAPA_INTERV:  # conferencia: bloco de intervencoes identico ao banco antigo
    a, b = velho[f].values, M[f].values
    assert ((a == b) | (np.isnan(a) & np.isnan(b))).all(), f'intervencao difere: {f}'

# Deduplicacao: 9 pares (mesmo recem-nascido digitado duas vezes); mantido o primeiro registro (id menor)
PARES = [(259,494),(261,493),(275,447),(276,500),(277,495),(279,501),(284,303),(557,583),(563,587)]
remover = [b for _, b in PARES]
for a, b in PARES:
    assert M.loc[M.id == a, 'obito'].item() == M.loc[M.id == b, 'obito'].item()
M2 = M[~M.id.isin(remover)].reset_index(drop=True)
assert len(M2) == 607

with pd.ExcelWriter(f'{DATA}/matriz_v2.xlsx') as w:  # matriz derivada fica em data/ (dados individuais, nao distribuidos)
    M2.to_excel(w, sheet_name='MATRIZ_MODELAGEM', index=False)
    dic_velho.to_excel(w, sheet_name='DICIONARIO_FEATURES', index=False)
    pd.DataFrame(PARES, columns=['id_mantido','id_removido']).to_excel(w, sheet_name='DUPLICACOES_REMOVIDAS', index=False)
y = M2['obito'].values
res = dict(n=len(M2), obitos=int(y.sum()), altas=int((y==0).sum()), pct_obito=round(float(y.mean())*100, 1), removidos=remover, mantidos=[a for a,_ in PARES])
json.dump(res, open(f'{OUT}/coorte_v2.json','w'), indent=1)
print(res)
