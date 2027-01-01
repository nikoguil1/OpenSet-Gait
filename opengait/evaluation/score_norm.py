"""Post-hoc probe-side score normalisation on the su2024 open-set protocol (no training).

Re-scores a stored open-set pkl (roc_data/<dataset>_<save_name>_openset.pkl, written by the evaluators)
with the same per-subject mean templates, Euclidean distance, fixed non-mated splits and metrics as
run_su2024 (evaluate_Gait3D / evaluate_GREW / evaluate_CCGR_MINI / evaluate_OUMVLP) or evaluate_SUSTech1K / evaluate_CCPG /
evaluate_CASIAB (per condition),
replacing the score
by a normalised one. The statistics of each probe use ONLY the templates still enrolled in the split
(the removed non-mated templates are excluded), so nothing outside the deployable gallery is used.
All methods keep the per-probe ranking (lower = better), so Rank-1 and DIR@rank are unchanged.

Methods:
  raw          -1 / (1 + d_ij)                       (s = 1/(1+d) as in Su et al.; reproduces the stored results)
  znorm        (d_ij - mean_j d_i) / std_j d_i       (cohort = whole enrolled gallery)
  topk<K>      (d_ij - mean d_i[2..K+1]) / std d_i[2..K+1]  (cohort = K nearest after the best one)
  second_best  d_ij - min_{j' != j} d_ij'            (best minus second best for the rank-1 identity;
                                                      a ratio-test / cohort normalisation, not a loss margin)
  ratio        d_ij / min_{j' != j} d_ij'            (Lowe's ratio test d1/d2: scale invariant)
  sb_meannorm  second_best / mean_j d_i              (difference in units of the probe's mean distance)
  scale_med    d_ij / median_j d_i                   (global probe scale only; no competitor term)
  scale_k<K>   d_ij / mean d_i[2..K+1]               (local scale: the K nearest enrolled templates after the best)
  hyb<a>       d_ij * (d_ij / min_{j' != j} d_ij')^a (distance x ratio^a: a=0 -> raw ordering, a->inf -> ratio;
                                                      keeps the absolute distance that ratio drops)

Usage (from the repo root, venv active):
  python opengait/evaluation/score_norm.py <dataset> <save_name> <methods,comma> <out.pkl> [conditions,comma]
  conditions only for SUSTech1K (keys of SUSTECH1K_PROBES, e.g. Overall,OverallNoNight,Night), CASIA-B
  (keys of CASIAB_PROBES, default All,NM,BG,CL; shared nm-01..04 gallery) and CCPG
  (All + keys of CCPG_CONDITIONS, default All,CL,UP,DN,BG; each condition has its own gallery,
  All pools the four with one shared threshold).
Output: pickle {method: [per-split metric dicts]} ({(condition, method): ...} for SUSTech1K, CASIA-B and CCPG).
"""
import os
import sys
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation import openset  # noqa: E402
from evaluation.metric import cuda_dist  # noqa: E402


def normalise(d, keep, method):
    """d: [n_probe, n_templates] Euclidean distances; keep: bool mask of the enrolled templates."""
    if method == 'raw':
        return -1.0 / (1.0 + d)
    dk = d[:, keep]
    if method == 'znorm':
        return (d - dk.mean(1, keepdims=True)) / dk.std(1, keepdims=True)
    if method.startswith('topk'):
        srt = np.sort(dk, 1)[:, 1:int(method[4:]) + 1]
        return (d - srt.mean(1, keepdims=True)) / srt.std(1, keepdims=True)
    if method == 'scale_med':
        return d / np.median(dk, 1, keepdims=True)
    if method.startswith('scale_k'):
        return d / np.sort(dk, 1)[:, 1:int(method[7:]) + 1].mean(1, keepdims=True)
    if method in ('second_best', 'ratio', 'sb_meannorm') or method.startswith('hyb'):
        srt = np.sort(dk, 1)
        best, second = srt[:, :1], srt[:, 1:2]
        other_min = np.where(d <= best, second, best)  # min over the OTHER enrolled templates
        if method == 'second_best':
            return d - other_min
        if method == 'ratio':
            return d / other_min
        if method.startswith('hyb'):
            return d * (d / other_min) ** float(method[3:])
        return (d - other_min) / dk.mean(1, keepdims=True)
    raise ValueError(method)


def rescore(d, probe_lbls, template_lbls, unknown_sets, methods):
    template_lbls = np.asarray(template_lbls)
    out = {}
    for meth in methods:
        fn = lambda u, meth=meth: normalise(d, ~np.isin(template_lbls, u), meth)
        r = openset.run_protocol(fn, probe_lbls, template_lbls,
                                 {**openset.SU2024_CFG, 'name': 'x', 'unknown_sets': unknown_sets})['x']
        out[meth] = [{k: float(v) for k, v in m.items()} for m in r['metrics']]
    return out


def euc(x, y):
    return cuda_dist(np.asarray(x, np.float32), np.asarray(y, np.float32), 'euc').cpu().numpy().astype(np.float64)


def main(dataset, save_name, methods, out, conditions=None, roc_dir='roc_data'):
    P = pickle.load(open(os.path.join(roc_dir, f'{dataset}_{save_name}_openset.pkl'), 'rb'))
    res = {}
    if dataset == 'SUSTech1K':
        from evaluation.evaluator import SUSTECH1K_PROBES
        F, L, T = P['features'], np.asarray(P['labels']).astype(str), np.asarray(P['types']).astype(str)
        U = P['results']['su2024_Overall']['unknown_ids']
        g = np.char.find(T, '00-nm') >= 0
        tm, tl = openset.subject_templates(F[g], L[g], normalize=False)
        tl = np.asarray(tl).astype(str)
        for cond in conditions or ['Overall']:
            spec = SUSTECH1K_PROBES[cond]
            inc, exc = spec if isinstance(spec, tuple) else (spec, [])
            pm = np.any([np.char.find(T, k) >= 0 for k in inc], axis=0) & ~g
            if exc:
                pm &= ~np.any([np.char.find(T, k) >= 0 for k in exc], axis=0)
            for meth, v in rescore(euc(F[pm], tm), L[pm], tl, U, methods).items():
                res[(cond, meth)] = v
            print(dataset, save_name, cond, 'done', flush=True)
    elif dataset == 'CASIA-B':
        from evaluation.evaluator import CASIAB_PROBES, CASIAB_GALLERY
        F, L, T = P['features'], np.asarray(P['labels']).astype(str), np.asarray(P['types']).astype(str)
        U = P['results']['su2024_All']['unknown_ids']
        g = np.isin(T, CASIAB_GALLERY)
        tm, tl = openset.subject_templates(F[g], L[g], normalize=False)
        tl = np.asarray(tl).astype(str)
        for cond in conditions or ['All'] + [c for c in CASIAB_PROBES if c != 'All']:
            pm = np.isin(T, CASIAB_PROBES[cond])
            for meth, v in rescore(euc(F[pm], tm), L[pm], tl, U, methods).items():
                res[(cond, meth)] = v
            print(dataset, save_name, cond, 'done', flush=True)
    elif dataset == 'CCPG':
        from evaluation.evaluator import CCPG_CONDITIONS, ccpg_all_distances
        F, L, T = P['features'], np.asarray(P['labels']).astype(str), np.asarray(P['types']).astype(str)
        U = openset.load_su2024_splits(dataset, 'official')
        for cond in conditions or ['All'] + list(CCPG_CONDITIONS):
            if cond == 'All':  # four conditions pooled, each probe against its own condition's gallery templates
                d, pl, tl, _ = ccpg_all_distances(F, L, T, lambda x, y, m: euc(x, y))
                for meth, v in rescore(d, pl, tl, U, methods).items():
                    res[(cond, meth)] = v
                print(dataset, save_name, cond, 'done', flush=True)
                continue
            probe_types, gallery_types = CCPG_CONDITIONS[cond]
            pm, g = np.isin(T, probe_types), np.isin(T, gallery_types)
            tm, tl = openset.subject_templates(F[g], L[g], normalize=False)
            for meth, v in rescore(euc(F[pm], tm), L[pm], np.asarray(tl).astype(str), U, methods).items():
                res[(cond, meth)] = v
            print(dataset, save_name, cond, 'done', flush=True)
    else:
        tm, tl = openset.subject_templates(P['gallery_features'], np.asarray(P['gallery_lbls']), normalize=False)
        U = openset.load_su2024_splits(dataset, 'official')
        res = rescore(euc(P['probe_features'], tm), np.asarray(P['probe_lbls']), tl, U, methods)
        print(dataset, save_name, 'done', flush=True)
    with open(out, 'wb') as f:
        pickle.dump(res, f)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], a[1], a[2].split(','), a[3], a[4].split(',') if len(a) > 4 else None)
