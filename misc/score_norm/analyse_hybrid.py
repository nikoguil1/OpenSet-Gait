"""Point-3 analysis: per model, median±std (ddof=0) and paired Wilcoxon vs raw for each score."""
import sys, glob, os, pickle, numpy as np
from scipy.stats import wilcoxon
O = sys.argv[1]
M = ['raw', 'ratio', 'scale_med', 'scale_k10', 'hyb0.25', 'hyb0.5', 'hyb1']
K = [('fnir@0.01fpir', 'FNIR@1'), ('fnir@0.05fpir', 'FNIR@5'), ('tar@0.001far', 'TAR@0.1%'), ('auroc', 'AUROC')]
ORDER = ['Gait3D_GaitBase_Su2024_NoOpenSetLoss_76ea429', 'Gait3D_GaitBase_Su2024_OpenPair_v2a', 'Gait3D_SwinGait3D_Su2024',
         'Gait3D_SwinGait3D_Su2024_Gait3D_OpenPair_v2a', 'GREW_GaitBase_GREW_Su2024', 'GREW_GaitBase_GREW_OpenPair_v2a',
         'GREW_SwinGait3D_Su2024_GREW', 'GREW_SwinGait3D_Su2024_GREW_OpenPair_v2a', 'GREW_SwinGait3D_B1442_C2_GREW',
         'GREW_SwinGait3D_B1442_C2_GREW_OpenPair_v2a', 'SUSTech1K_DeepGaitV2_B16x8_50000', 'SUSTech1K_HiPoGaitDeepGaitV2_B16x8_80000']
def block(name, get):
    print(f'\n### {name}\n\n| score | ' + ' | '.join(n for _, n in K) + ' | ΔFNIR@1 vs raw (p, wins) | ΔAUROC vs raw (p, wins) |\n|' + '---|' * (len(K) + 3))
    for m in M:
        cells = [f'{np.median(get(m, k)):.2f}±{get(m, k).std():.2f}' for k, _ in K]
        for k in ['fnir@0.01fpir', 'auroc']:
            if m == 'raw':
                cells.append('–'); continue
            u, v = get(m, k), get('raw', k); d = u - v
            w = ((d < 0) if 'fnir' in k else (d > 0)).sum()
            p = wilcoxon(u, v).pvalue if np.any(d) else 1.0
            cells.append(f'{np.median(d):+.2f} ({p:.0e}, {w}/{len(d)})')
        print(f'| {m} | ' + ' | '.join(cells) + ' |')
for n in ORDER:
    R = pickle.load(open(f'{O}/res_{n}.pkl', 'rb'))
    if n.startswith('SUSTech1K'):
        for c in ['Overall', 'OverallNoNight', 'Night']:
            block(f'{n} · {c}', lambda m, k: np.array([x[k] for x in R[(c, m)]]))
    else:
        block(n, lambda m, k: np.array([x[k] for x in R[m]]))
