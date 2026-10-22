import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
from scipy import stats

def fmt_cont(s): return f"{s.median():.1f} ({s.quantile(.25):.1f}\u2013{s.quantile(.75):.1f})"
def fmt_int(s):  return f"{s.median():.0f} ({s.quantile(.25):.0f}\u2013{s.quantile(.75):.0f})"
def fmt_p(p):    return '<0,001' if p < 0.001 else f"{p:.3f}".replace('.', ',')
def tabela(df_a, df_b, la, lb, decimais_int):
    rows = []
    for f in CONT:
        a, b = df_a[f].dropna(), df_b[f].dropna(); p = stats.mannwhitneyu(a, b).pvalue
        fm = fmt_int if f in decimais_int else fmt_cont
        rows.append([ROTULOS[f], fm(M[f].dropna()) if la == 'Total' else None, fm(a), fm(b), fmt_p(p)])
    for f in BIN:
        n1, n2 = int(df_a[f].sum()), int(df_b[f].sum()); nt = int(M[f].sum())
        p = stats.fisher_exact([[n1, len(df_a)-n1], [n2, len(df_b)-n2]])[1]
        rows.append([ROTULOS[f], f"{nt} ({nt/len(M)*100:.1f}%)" if la == 'Total' else None,
                     f"{n1} ({n1/len(df_a)*100:.1f}%)", f"{n2} ({n2/len(df_b)*100:.1f}%)", fmt_p(p)])
    return rows

INT = ['idade_gestacional_sem','apgar_5min','tempo_ate_admissao_min','num_gestacoes','num_abortos','num_consultas_prenatal']
# Tabela 1: alta vs obito, coorte completa
t1 = tabela(M[M.obito==0], M[M.obito==1], 'Total', 'x', INT)
t1 = [[r[0], r[1], r[2], r[3], r[4]] for r in t1]
# Tabela S1: desenvolvimento vs hold-out (inclui taxa de obito)
Mdev, Mho = M.iloc[i_dev], M.iloc[i_ho]
p_ob = stats.fisher_exact([[int(ydev.sum()), int((ydev==0).sum())], [int(yho.sum()), int((yho==0).sum())]])[1]
ts1 = [['Óbito', f"{int(ydev.sum())} ({ydev.mean()*100:.1f}%)", f"{int(yho.sum())} ({yho.mean()*100:.1f}%)", fmt_p(p_ob)]]
for r in tabela(Mdev, Mho, 'dev', 'ho', []):  # S1 antiga usava uma casa decimal em todas as continuas
    ts1.append([r[0], r[2], r[3], r[4]])
ausentes = {ROTULOS[f]: int(M[f].isna().sum()) for f in PRIMARIO if M[f].isna().sum()}
out = dict(n=len(M), obitos=int(y.sum()), altas=int((y==0).sum()), n_dev=len(ydev), ob_dev=int(ydev.sum()), n_ho=len(yho), ob_ho=int(yho.sum()),
           epv=round(ydev.sum()/len(PRIMARIO), 1), spw=round(spw, 3), tabela1=t1, tabelaS1=ts1, ausentes=ausentes,
           p_sig_S1=[r[0] for r in ts1 if r[3] != '<0,001' and float(r[3].replace(',', '.')) < 0.05])
json.dump(out, open(f'{OUT}/tabelas_1_S1.json', 'w'), ensure_ascii=False, indent=1)
print(f"N={out['n']} obitos={out['obitos']} altas={out['altas']} | dev={out['n_dev']} ({out['ob_dev']} obitos) | ho={out['n_ho']} ({out['ob_ho']} obitos) | EPV={out['epv']} | spw={out['spw']}")
print('\nTABELA 1'); [print(f"{r[0]:40s} {r[1]:24s} {r[2]:24s} {r[3]:24s} {r[4]}") for r in t1]
print('\nTABELA S1'); [print(f"{r[0]:40s} {r[1]:24s} {r[2]:24s} {r[3]}") for r in ts1]
print('\nausentes:', ausentes, '\nS1 com p<0,05:', out['p_sig_S1'])
