"""Ratio score normalisation on Gait3D/GREW: tables (median±std ddof=0, 50 splits) and paired Wilcoxon."""
import sys, pickle, numpy as np
from scipy.stats import wilcoxon
O, S = sys.argv[1], sys.argv[2]
G = [('Gait3D', 'GaitBase', 'GaitBase_Su2024_NoOpenSetLoss_76ea429', 'GaitBase_Su2024_OpenPair_v2a', O),
     ('Gait3D', 'SwinGait-3D (E4.4)', 'SwinGait3D_Su2024', 'SwinGait3D_Su2024_Gait3D_OpenPair_v2a', S),
     ('GREW', 'GaitBase', 'GaitBase_GREW_Su2024', 'GaitBase_GREW_OpenPair_v2a', O),
     ('GREW', 'SwinGait-3D 1-stage (E4.7)', 'SwinGait3D_Su2024_GREW', 'SwinGait3D_Su2024_GREW_OpenPair_v2a', S),
     ('GREW', 'SwinGait-3D 2-stage (a/c)', 'SwinGait3D_B1442_C2_GREW', 'SwinGait3D_B1442_C2_GREW_OpenPair_v2a', S)]
K = [('rank1', 'R1'), ('fnir@0.01fpir', 'FNIR@1'), ('fnir@0.01fpir_r20', 'FNIR@1 r20'), ('fnir@0.05fpir', 'FNIR@5'),
     ('tar@0.001far', 'TAR@0.1%'), ('auroc', 'AUROC')]
M = ['raw', 'ratio', 'second_best']
low = lambda k: 'fnir' in k
def cmp(u, v, k):
    d = u - v; w = ((d < 0) if low(k) else (d > 0)).sum()
    p = wilcoxon(u, v).pvalue if np.any(d) else 1.0
    return f'{np.median(d):+.2f} (p={p:.0e}, {w}/50)'
for ds, bb, base, op, src in G:
    R = {n: pickle.load(open(f'{d}/res_{ds}_{n}.pkl', 'rb')) for n, d in [(base, src), (op, src)]}
    a = lambda n, m, k: np.array([x[k] for x in R[n][m]])
    print(f'\n## {ds} · {bb}\n\n| model | score | ' + ' | '.join(n for _, n in K) + ' |\n|' + '---|' * (len(K) + 2))
    for n, lab in [(base, 'Baseline'), (op, 'OpenPair v2a')]:
        for m in M:
            print(f'| {lab} | {m} | ' + ' | '.join(f'{np.median(a(n, m, k)):.2f}±{a(n, m, k).std():.2f}' for k, _ in K) + ' |')
    print('\nPaired Wilcoxon, median Δ (p, wins/50); wins = first better than second')
    for title, pairs in [('ratio − raw', [(base, 'ratio', base, 'raw', 'Baseline'), (op, 'ratio', op, 'raw', 'OpenPair v2a')]),
                         ('OpenPair v2a − Baseline', [(op, 'raw', base, 'raw', 'raw'), (op, 'ratio', base, 'ratio', 'ratio')]),
                         ('Baseline+ratio − OpenPair raw', [(base, 'ratio', op, 'raw', '')])]:
        for n1, m1, n2, m2, lab in pairs:
            print(f'- {title} {lab}: ' + ' | '.join(f'{nm} {cmp(a(n1, m1, k), a(n2, m2, k), k)}' for k, nm in K[1:]))
