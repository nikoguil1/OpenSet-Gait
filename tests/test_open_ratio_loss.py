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
    print('all tests passed')


if __name__ == '__main__':
    main()
