"""Unit tests for opengait/modeling/losses/open_ratio.py (OpenRatioLoss) on CPU.

Run: python tests/test_open_ratio_loss.py   (or pytest tests/)
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'opengait'))
from modeling.losses.open_ratio import OpenRatioLoss  # noqa: E402
from modeling.losses.open_pair import OpenPairLoss  # noqa: E402

N_IDS, N_SEQ, C, P = 16, 8, 32, 6


def loss_of(emb, labels, **cfg):
    fn = OpenRatioLoss(**cfg)
    return OpenRatioLoss.forward.__wrapped__(fn, embeddings=emb, labels=labels)


def batch(noise, seed=0, perm=False, hetero=False):
    g = torch.Generator().manual_seed(seed)
    labels = torch.arange(N_IDS).repeat_interleave(N_SEQ) * 5 + 2
    centers = torch.randn(N_IDS, C, P, generator=g)
    scale = noise * (torch.rand(N_IDS * N_SEQ, 1, 1, generator=g) ** 3 * 3 if hetero else 1.0)  # some near-clean sequences
    emb = centers.repeat_interleave(N_SEQ, 0) + scale * torch.randn(N_IDS * N_SEQ, C, P, generator=g)
    if perm:
        idx = torch.randperm(len(labels), generator=g)
        emb, labels = emb[idx], labels[idx]
    return emb, labels


def dist(a, b):
    """Test distance: mean over parts of the per-part Euclidean distance. a [c, p], b [c, p]."""
    return (a - b).pow(2).sum(0).sqrt().mean()


def reference(emb, labels, num_folds=4, margin=0.1, tail_frac=None, nm_sequences=False, eps=1e-6):
    """Literal loops over probes, identities and (x_m, x_u) pairs; 'nonzero' reduction pooled over folds."""
    uniq = torch.unique(labels)
    terms = []
    for fold in torch.chunk(uniq, num_folds):
        G, gl, pm, pu = OpenPairLoss.split_fold(labels, uniq, fold)
        tmpl = [emb[i].mean(0) for i in G]
        known = {int(l): [int(i) for i in torch.nonzero(labels == l).view(-1)] for l in gl}

        def d_id(x, j):
            d = dist(x, tmpl[j])
            if nm_sequences:
                d = min([d] + [dist(x, emb[i]) for i in known[int(gl[j])]])
            return d
        s_gen = []
        for m in pm:
            y = [j for j in range(len(gl)) if gl[j] == labels[m]][0]
            other = min(d_id(emb[m], j) for j in range(len(gl)) if j != y)
            s_gen.append(math.log(dist(emb[m], tmpl[y]) + eps) - math.log(other + eps))
        s_nm = []
        for u in pu:
            ds = sorted(float(d_id(emb[u], j)) for j in range(len(gl)))
            s_nm.append(math.log(ds[0] + eps) - math.log(ds[1] + eps))
        if tail_frac is not None:
            s_nm = sorted(s_nm)[:max(1, math.ceil(tail_frac * len(s_nm)))]
        terms += [max(0.0, g - n + margin) for g in s_gen for n in s_nm]
    active = [t for t in terms if t > 0]
    return sum(active) / len(active) if active else 0.0


def reference_bank(emb, labels, bank, seen, num_folds=4, margin=0.1, tail_frac=None, nm_sequences=False, eps=1e-6):
    """Literal reference with a memory bank [p, K, c]: one candidate per identity j != own; in-batch distance for the
    fold's gallery identities, d(x, b_j) for the other seen identities."""
    uniq = torch.unique(labels)
    K = bank.shape[1]
    terms = []
    for fold in torch.chunk(uniq, num_folds):
        G, gl, pm, pu = OpenPairLoss.split_fold(labels, uniq, fold)
        tmpl = {int(l): emb[i].mean(0) for l, i in zip(gl, G)}

        def d_id(x, j):
            if j in tmpl:
                d = dist(x, tmpl[j])
                if nm_sequences:
                    d = min([d] + [dist(x, emb[i]) for i in torch.nonzero(labels == j).view(-1).tolist()])
                return float(d)
            return float(dist(x, bank[:, j].T)) if seen[j] else float('inf')
        s_gen = []
        for m in pm:
            y = int(labels[m])
            other = min(d_id(emb[m], j) for j in range(K) if j != y)
            s_gen.append(math.log(float(dist(emb[m], tmpl[y])) + eps) - math.log(other + eps))
        s_nm = []
        for u in pu:
            ds = sorted(d_id(emb[u], j) for j in range(K) if j != int(labels[u]))
            s_nm.append(math.log(ds[0] + eps) - math.log(ds[1] + eps))
        if tail_frac is not None:
            s_nm = sorted(s_nm)[:max(1, math.ceil(tail_frac * len(s_nm)))]
        terms += [max(0.0, g - n + margin) for g in s_gen for n in s_nm]
    active = [t for t in terms if t > 0]
    return sum(active) / len(active) if active else 0.0


def bank_tests():
    K = 5 * N_IDS + 10  # labels are 2, 7, 12, ... < K
    emb, lab = batch(3.0, perm=True)
    plain = float(loss_of(emb, lab, tail_frac=0.25, nm_sequences=True)[0])
    fn = OpenRatioLoss(tail_frac=0.25, nm_sequences=True, memory_bank=True, num_classes=K)
    first, info = OpenRatioLoss.forward.__wrapped__(fn, embeddings=emb, labels=lab)
    check('empty bank -> plain loss, bank then filled', close(float(first), plain) and float(info['bank_active']) == 0
          and int(fn.bank_seen.sum()) == N_IDS)

    # bank built from another batch of other identities (and some shared ones), then a new batch
    for cfg in [{}, {'tail_frac': 0.25, 'nm_sequences': True}]:
        fn = OpenRatioLoss(memory_bank=True, num_classes=K, **cfg)
        src, src_lab = batch(1.0, seed=3)
        src_lab = (src_lab + 1) % K  # labels 3, 8, ...: identities absent from the next batch
        OpenRatioLoss.forward.__wrapped__(fn, embeddings=src, labels=src_lab)
        OpenRatioLoss.forward.__wrapped__(fn, embeddings=src[:40], labels=lab[:40])  # also some batch identities
        bank, seen = fn.bank.clone(), fn.bank_seen.clone()
        emb, lab2 = batch(3.0, seed=5, perm=True)
        got, info = OpenRatioLoss.forward.__wrapped__(fn, embeddings=emb, labels=lab2)
        ref = reference_bank(emb, lab2, bank, seen, **cfg)
        check(f'bank matches literal reference {cfg}: {float(got):.6f} vs {ref:.6f} (nm_from_bank '
              f'{float(info["nm_from_bank"]):.2f})', close(float(got), ref) and float(info['bank_active']) == 1)

    fn = OpenRatioLoss(memory_bank=True, num_classes=K, bank_start_iter=2)
    emb, lab = batch(3.0, perm=True)
    act = [float(OpenRatioLoss.forward.__wrapped__(fn, embeddings=emb, labels=lab)[1]['bank_active']) for _ in range(3)]
    check(f'bank_start_iter delays use, bank filled meanwhile: {act}', act == [0, 0, 1])

    fn = OpenRatioLoss(memory_bank=True, num_classes=K, nm_sequences=True)
    OpenRatioLoss.forward.__wrapped__(fn, embeddings=batch(1.0, seed=7)[0], labels=(lab + 1) % K)
    e = emb.detach().clone().requires_grad_(True)
    l, _ = OpenRatioLoss.forward.__wrapped__(fn, embeddings=e, labels=lab)
    l.sum().backward()
    check('bank: finite gradient, bank constant', bool(torch.isfinite(e.grad).all()) and float(e.grad.abs().sum()) > 0
          and not fn.bank.requires_grad)

    vals = []
    for sc in (1.0, 7.3):
        fn = OpenRatioLoss(memory_bank=True, num_classes=K, tail_frac=0.25)
        OpenRatioLoss.forward.__wrapped__(fn, embeddings=sc * batch(1.0, seed=7)[0], labels=(lab + 1) % K)
        vals.append(float(OpenRatioLoss.forward.__wrapped__(fn, embeddings=sc * emb, labels=lab)[0]))
    check('bank: scale invariant', close(vals[0], vals[1]))

    fn = OpenRatioLoss(memory_bank=True, num_classes=K, bank_momentum=0.2)
    e1, l1 = batch(1.0, seed=8)
    _, info = OpenRatioLoss.forward.__wrapped__(fn, embeddings=e1, labels=l1)
    check('bank_drift nan before any revisit', math.isnan(float(info['bank_drift'])))
    _, info = OpenRatioLoss.forward.__wrapped__(fn, embeddings=e1, labels=l1)
    check(f'bank_drift 0 when the identities return unchanged ({float(info["bank_drift"]):.2e})',
          abs(float(info['bank_drift'])) < 1e-9)
    e2 = e1 + 0.5
    _, info = OpenRatioLoss.forward.__wrapped__(fn, embeddings=e2, labels=l1)
    expect = 0.5 * math.sqrt(C)  # every coordinate shifted by 0.5
    check(f'bank_drift measures the shift: {float(info["bank_drift"]):.4f} vs {expect:.4f}, rel '
          f'{float(info["bank_drift_rel"]):.3f}', close(float(info['bank_drift']), expect)
          and float(info['bank_drift_rel']) > 0)
    j = int(l1[0])
    check('momentum 0.2: bank = 0.2 old + 0.8 new', torch.allclose(
        fn.bank[:, j].double(), (0.2 * e1[l1 == j].mean(0) + 0.8 * e2[l1 == j].mean(0)).permute(1, 0), atol=1e-5))
    center_tests(K)


def center_tests(K):
    """bank_center: translation of the whole cloud must not change the loss, neither within nor across steps."""
    emb, lab = batch(3.0, perm=True)
    cfg = {'tail_frac': 0.25, 'nm_sequences': True}
    check('bank_center without bank = plain loss', close(float(loss_of(emb + 4.0, lab, bank_center=True, **cfg)[0]),
                                                         float(loss_of(emb, lab, **cfg)[0])))
    src, src_lab = batch(1.0, seed=3)
    src_lab = (src_lab + 1) % K
    emb, lab2 = batch(3.0, seed=5, perm=True)
    vals = {}
    for center in (False, True):
        for t1, t2 in ((0.0, 0.0), (5.0, -3.0)):  # the cloud moves between the bank step and the next one
            fn = OpenRatioLoss(memory_bank=True, num_classes=K, bank_center=center, **cfg)
            OpenRatioLoss.forward.__wrapped__(fn, embeddings=src + t1, labels=src_lab)
            OpenRatioLoss.forward.__wrapped__(fn, embeddings=src[:40] + t1, labels=lab2[:40])
            vals[center, t1] = float(OpenRatioLoss.forward.__wrapped__(fn, embeddings=emb + t2, labels=lab2)[0])
    check(f'uncentred bank is broken by a translation ({vals[False, 0.0]:.4f} vs {vals[False, 5.0]:.4f})',
          not close(vals[False, 0.0], vals[False, 5.0], rtol=1e-3))
    check(f'centred bank is translation invariant ({vals[True, 0.0]:.6f} vs {vals[True, 5.0]:.6f})',
          close(vals[True, 0.0], vals[True, 5.0]))

    fn = OpenRatioLoss(memory_bank=True, num_classes=K, bank_center=True, **cfg)
    OpenRatioLoss.forward.__wrapped__(fn, embeddings=src, labels=src_lab)
    e = (emb + 2.0).detach().clone().requires_grad_(True)
    l, _ = OpenRatioLoss.forward.__wrapped__(fn, embeddings=e, labels=lab2)
    l.sum().backward()
    check('centred bank: finite gradient, zero along the global translation',
          bool(torch.isfinite(e.grad).all()) and float(e.grad.abs().sum()) > 0
          and float(e.grad.sum(0).abs().max()) < 1e-6 * float(e.grad.abs().sum()))

    fn = OpenRatioLoss(memory_bank=True, num_classes=K, bank_center=True)
    e1, l1 = batch(1.0, seed=8)
    OpenRatioLoss.forward.__wrapped__(fn, embeddings=e1, labels=l1)
    _, info = OpenRatioLoss.forward.__wrapped__(fn, embeddings=e1 + 0.5, labels=l1)
    check(f'centred bank_drift ignores a global translation ({float(info["bank_drift"]):.2e})',
          abs(float(info['bank_drift'])) < 1e-6)
    scale_tests(K)
    monitor_tests(K)


def scale_tests(K):
    """bank_scale: a global rescaling (and translation) of the cloud between steps must not change the loss."""
    cfg = {'tail_frac': 0.25, 'nm_sequences': True}
    try:
        OpenRatioLoss(memory_bank=True, num_classes=K, bank_scale=True)
        ok = False
    except ValueError:
        ok = True
    check('bank_scale without bank_center is rejected', ok)
    emb, lab = batch(3.0, perm=True)
    check('bank_scale without bank = plain loss', close(
        float(loss_of(3.7 * emb + 4.0, lab, bank_center=True, bank_scale=True, **cfg)[0]), float(loss_of(emb, lab, **cfg)[0])))
    src, src_lab = batch(1.0, seed=3)
    src_lab = (src_lab + 1) % K
    emb, lab2 = batch(3.0, seed=5, perm=True)
    vals = {}
    for scale in (False, True):
        for a, t in ((1.0, 0.0), (0.4, 2.0)):  # the cloud shrinks (and moves) between the bank step and the next one
            fn = OpenRatioLoss(memory_bank=True, num_classes=K, bank_center=True, bank_scale=scale, **cfg)
            OpenRatioLoss.forward.__wrapped__(fn, embeddings=src, labels=src_lab)
            OpenRatioLoss.forward.__wrapped__(fn, embeddings=src[:40], labels=lab2[:40])
            vals[scale, a] = float(OpenRatioLoss.forward.__wrapped__(fn, embeddings=a * emb + t, labels=lab2)[0])
    check(f'centred-only bank is changed by a rescaling ({vals[False, 1.0]:.4f} vs {vals[False, 0.4]:.4f})',
          not close(vals[False, 1.0], vals[False, 0.4], rtol=1e-3))
    check(f'normalised bank is scale and translation invariant ({vals[True, 1.0]:.6f} vs {vals[True, 0.4]:.6f})',
          close(vals[True, 1.0], vals[True, 0.4]))

    fn = OpenRatioLoss(memory_bank=True, num_classes=K, bank_center=True, bank_scale=True, **cfg)
    OpenRatioLoss.forward.__wrapped__(fn, embeddings=src, labels=src_lab)
    e = (2.5 * emb + 1.0).detach().clone().requires_grad_(True)
    l, _ = OpenRatioLoss.forward.__wrapped__(fn, embeddings=e, labels=lab2)
    l.sum().backward()
    g, xc = e.grad, (e - e.mean(0, keepdim=True)).detach()
    tot = float(g.abs().sum())
    check('normalised bank: finite gradient, zero along translation and along global scale',
          bool(torch.isfinite(g).all()) and tot > 0 and float(g.sum(0).abs().max()) < 1e-6 * tot
          and abs(float((g * xc).sum())) < 1e-6 * float((g.abs() * xc.abs()).sum()))

    fn = OpenRatioLoss(memory_bank=True, num_classes=K, bank_center=True, bank_scale=True)
    e1, l1 = batch(1.0, seed=8)
    OpenRatioLoss.forward.__wrapped__(fn, embeddings=e1, labels=l1)
    _, info = OpenRatioLoss.forward.__wrapped__(fn, embeddings=0.3 * e1 + 0.5, labels=l1)
    check(f'normalised bank_drift ignores a global rescaling and translation ({float(info["bank_drift"]):.2e})',
          abs(float(info['bank_drift'])) < 1e-6)


def monitor_tests(K):
    """Drift monitors: raw_mean_norm / raw_rms / raw_mu_rel track the raw (evaluator) space, bank_age the staleness."""
    cfg = {'tail_frac': 0.25, 'nm_sequences': True}
    emb, lab = batch(3.0, seed=11, perm=True)
    infos = {}
    for t in (0.0, 5.0):
        fn = OpenRatioLoss(memory_bank=True, num_classes=K, bank_center=True, bank_scale=True, **cfg)
        loss, info = OpenRatioLoss.forward.__wrapped__(fn, embeddings=emb + t, labels=lab)
        infos[t] = (float(loss), {k: float(v) for k, v in info.items()})
    i0, i5 = infos[0.0][1], infos[5.0][1]
    mu_ref = float((emb + 5.0).mean(0).norm(dim=0).mean())
    rms_ref = float((emb + 5.0).pow(2).sum(1).mean().sqrt())
    check(f'raw monitors follow a translation of the raw space (raw_mean_norm {i0["raw_mean_norm"]:.2f} -> '
          f'{i5["raw_mean_norm"]:.2f}) while the loss does not change',
          close(i5['raw_mean_norm'], mu_ref) and close(i5['raw_rms'], rms_ref)
          and close(i5['raw_mu_rel'], mu_ref / rms_ref, rtol=1e-4) and i5['raw_mean_norm'] > i0['raw_mean_norm'] + 1
          and close(infos[0.0][0], infos[5.0][0]))
    # bank_age: identities visited at calls 0 and 3 have age 3 at call 3; nan before any revisit
    fn = OpenRatioLoss(memory_bank=True, num_classes=K, bank_center=True, bank_scale=True, **cfg)
    e1, l1 = batch(1.0, seed=12)
    ages = []
    for step in range(4):
        e, l = (e1, l1) if step in (0, 3) else batch(1.0, seed=20 + step)
        if step not in (0, 3):
            l = (l + 1 + step) % K  # other identities
            l = torch.where(torch.isin(l, l1), (l + K // 2) % K, l)
        _, info = OpenRatioLoss.forward.__wrapped__(fn, embeddings=e, labels=l)
        ages.append(float(info['bank_age']))
    check(f'bank_age = calls since the last update of the revisited templates ({ages})',
          math.isnan(ages[0]) and abs(ages[3] - 3.0) < 1e-6)


def close(a, b, rtol=1e-5):
    """The loss casts embeddings to float32 (AMP-safe); the reference is float64: compare at float32 precision."""
    return abs(a - b) <= rtol * max(1.0, abs(b))


def check(name, cond):
    print(('OK   ' if cond else 'FAIL ') + name)
    assert cond, name


def main():
    torch.set_default_dtype(torch.float64)
    for cfg in [{}, {'tail_frac': 0.25}, {'nm_sequences': True}, {'tail_frac': 0.25, 'nm_sequences': True}]:
        emb, lab = batch(3.0, perm=True)
        got = float(loss_of(emb, lab, **cfg)[0])
        ref = reference(emb, lab, **cfg)
        check(f'matches literal reference {cfg}: {got:.6f} vs {ref:.6f}', close(got, ref) and ref > 0)

    emb, lab = batch(3.0, hetero=True, perm=True)
    plain = float(loss_of(emb, lab, tail_frac=0.25)[0])
    seqs = float(loss_of(emb, lab, tail_frac=0.25, nm_sequences=True)[0])
    ref = reference(emb, lab, tail_frac=0.25, nm_sequences=True)
    check(f'nm_sequences matters and matches reference (heterogeneous noise): {seqs:.6f} vs {ref:.6f}, plain {plain:.6f}',
          close(seqs, ref) and abs(seqs - plain) > 1e-4)

    emb, lab = batch(3.0)
    l1, _ = loss_of(emb, lab, tail_frac=0.25, nm_sequences=True)
    l2, _ = loss_of(emb * 7.3, lab, tail_frac=0.25, nm_sequences=True)
    check('scale invariant', close(float(l1), float(l2)))

    emb, lab = batch(0.01)
    l, info = loss_of(emb, lab, margin=0.1)
    check(f'well separated identities -> no misranked probes ({float(info["misranked_frac"]):.3f})',
          float(info['misranked_frac']) == 0)

    emb, lab = batch(3.0)
    emb.requires_grad_(True)
    l, info = loss_of(emb, lab, tail_frac=0.25, nm_sequences=True)
    l.sum().backward()
    check('finite gradient', bool(torch.isfinite(emb.grad).all()) and float(emb.grad.abs().sum()) > 0)
    emb2 = emb.detach().clone().requires_grad_(True)
    l, _ = loss_of(emb2, lab, detach_second=True)
    l.sum().backward()
    check('detach_second runs with gradient', float(emb2.grad.abs().sum()) > 0)
    check('logged keys', {'loss', 'active_frac', 's_gen', 's_nm', 'misranked_frac'} <= set(info))
    bank_tests()
    print('all tests passed')


if __name__ == '__main__':
    main()
