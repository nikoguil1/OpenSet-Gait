"""Open-ratio loss: pairwise hinge on the second-best log-ratio score (Lowe's ratio test) of mated and non-mated probes.

Post-hoc score normalisation (opengait/evaluation/score_norm.py) showed that scoring a probe by the ratio between its
distance to a template and its distance to the nearest OTHER enrolled template, d1 / d2, beats the raw distance on
SUSTech1K (multi-condition scale shift) and the absolute difference d1 - d2 everywhere. This loss trains that score:

    s(x, j) = log d(x, g_j) - log min_{j' != j} d(x, g_j')          (<= 0 only for the nearest identity)
    s_gen(x_m) = s(x_m, y(x_m))       mated probe vs its own template (> 0 if it is rank-1 misidentified)
    s_nm(x_u)  = log d_(1)(x_u) - log d_(2)(x_u)   non-mated probe: two nearest identities of the gallery
    L = mean over (x_m, x_u) of max(0, s_gen(x_m) - s_nm(x_u) + margin)

so a single threshold on the log-ratio accepts mated probes and rejects intruders. The log-ratio is invariant to the
embedding scale (no scale reference needed) and the margin is relative: margin = 0.1 asks the genuine template to
stand out ~10 % more (in ratio) than the best template of any intruder.

Minibatch simulation of the open set as OpenPairLoss / OpenSetLoss (Su et al.): num_folds folds of subjects; each fold
in turn is the non-mated probe set P_NM, every other subject gives a mean template (first half of its sequences) and
mated probes P_M (second half). Unlike OpenPairLoss the distance is the mean over parts of the per-part Euclidean
distances, which is exactly the test distance (evaluation.metric.cuda_dist 'euc'), because min / ratio do not commute
with the mean over parts.

Options (same meaning as OpenPairLoss):
  - tail_frac: keep, per fold, the ceil(tail_frac * |P_NM|) intruders with the smallest s_nm (partial-AUC surrogate).
  - nm_sequences: the distance of a probe to a known identity j is min(d(x, g_j), min over the individual sequences of
    j in the batch) for every identity other than the probe's own (templates of the fold U ~4x more candidates, to
    reduce the extreme-value bias of a ~24-template gallery). The minimum is taken per identity first, so d_(1) and
    d_(2) always come from two different identities. The genuine numerator d(x_m, g_y) is always the template.
  - detach_second: no gradient through d_(2) of the intruders (only d_(1) is pushed away), against a possible
    conflict with the triplet loss, which separates the identities that this term pulls the intruder towards.
  - reduction 'nonzero' (mean over active pairs) or 'mean'.
Logs s_gen, s_nm (means before the tail selection), active_frac and misranked_frac (mated probes with s_gen > 0).
"""
import math

import torch
from torch.nn import functional as F

from .base import BaseLoss, gather_and_scale_wrapper
from .open_pair import OpenPairLoss
from .open_set import compute_distance


def two_smallest(d):
    """d [n_id, n] -> (smallest, second smallest) over dim 0, each [n]."""
    v = d.topk(2, dim=0, largest=False)[0]
    return v[0], v[1]


class OpenRatioLoss(BaseLoss):
    def __init__(self, num_folds=4, margin=0.1, reduction='nonzero', tail_frac=None, nm_sequences=False,
                 detach_second=False, eps=1e-6, loss_term_weight=1.0):
        super(OpenRatioLoss, self).__init__(loss_term_weight)
        if reduction not in ('nonzero', 'mean'):
            raise ValueError(f"reduction must be 'nonzero' or 'mean', got {reduction!r}")
        if tail_frac is not None and not 0 < tail_frac <= 1:
            raise ValueError(f'tail_frac must be in (0, 1], got {tail_frac}')
        self.num_folds = num_folds
        self.margin = margin
        self.reduction = reduction
        self.tail_frac = tail_frac
        self.nm_sequences = nm_sequences
        self.detach_second = detach_second
        self.eps = eps

    def identity_distances(self, gallery, labels_gallery, known_idx, labels, embeddings, emb_x):
        """Mean-over-parts distance of probes emb_x [p, n, c] to every known identity of the fold: [n_g, n].

        Without nm_sequences: distance to the identity's template. With nm_sequences: min over the template and every
        individual sequence (known_idx) of that identity in the batch.
        """
        d = compute_distance(gallery, emb_x).mean(0)  # [n_g, n]
        if self.nm_sequences:
            owner = (labels[known_idx].unsqueeze(1) == labels_gallery.unsqueeze(0)).float().argmax(1)  # [n_k] gallery row
            emb_k = embeddings[known_idx].permute(2, 0, 1).contiguous().float()  # [p, n_k, c]
            d_seq = compute_distance(emb_k, emb_x).mean(0)  # [n_k, n]
            d_id = torch.full_like(d, float('inf')).scatter_reduce(
                0, owner.view(-1, 1).expand_as(d_seq), d_seq, reduce='amin', include_self=True)
            d = torch.minimum(d, d_id)
        return d

    @gather_and_scale_wrapper
    def forward(self, embeddings, labels):
        # embeddings: [n, c, p], labels: [n]
        unique_labels = torch.unique(labels)
        folds = torch.chunk(unique_labels, self.num_folds)
        log = lambda x: torch.log(x + self.eps)
        hinges, s_gen_all, s_nm_all, misranked = [], [], [], []
        for fold in folds:
            gallery_idx, labels_gallery, probe_match, probe_nonmatch = OpenPairLoss.split_fold(
                labels, unique_labels, fold)
            if len(probe_match) == 0 or len(probe_nonmatch) == 0 or len(gallery_idx) < 2:
                continue
            gallery = torch.stack([embeddings[idx].mean(0) for idx in gallery_idx]).permute(2, 0, 1).contiguous().float()
            emb_m = embeddings[probe_match].permute(2, 0, 1).contiguous().float()  # [p, n_m, c]
            emb_u = embeddings[probe_nonmatch].permute(2, 0, 1).contiguous().float()  # [p, n_u, c]
            labels_gallery = torch.stack(labels_gallery)
            own = labels_gallery.unsqueeze(1) == labels[probe_match].unsqueeze(0)  # [n_g, n_m]

            # mated probes: own template vs nearest other identity (candidates may include sequences)
            d_tmpl_m = compute_distance(gallery, emb_m).mean(0)  # [n_g, n_m]
            d_gen = (d_tmpl_m * own).sum(0)  # [n_m]
            known_idx = torch.cat(gallery_idx).tolist() + probe_match  # every sequence of the known identities
            d_cand_m = self.identity_distances(gallery, labels_gallery, known_idx, labels, embeddings, emb_m) \
                if self.nm_sequences else d_tmpl_m
            # a mated probe is also one of the known sequences of its own identity: masked out here
            d_other = d_cand_m.masked_fill(own, float('inf')).min(0)[0]  # [n_m]
            s_gen = log(d_gen) - log(d_other)

            # non-mated probes: two nearest identities
            d_cand_u = self.identity_distances(gallery, labels_gallery, known_idx, labels, embeddings, emb_u)  # [n_g, n_u]
            d1, d2 = two_smallest(d_cand_u)
            if self.detach_second:
                d2 = d2.detach()
            s_nm = log(d1) - log(d2)  # [n_u], <= 0

            s_gen_all.append(s_gen.detach())
            s_nm_all.append(s_nm.detach())
            misranked.append((s_gen > 0).float().detach())
            if self.tail_frac is not None:
                k = max(1, math.ceil(self.tail_frac * s_nm.shape[0]))
                s_nm = s_nm.topk(k, largest=False)[0]  # hardest intruders: most negative (one identity stands out)
            hinges.append(F.relu(s_gen.unsqueeze(1) - s_nm.unsqueeze(0) + self.margin).flatten())

        if not hinges:
            zero = embeddings.sum() * 0
            return zero.view(1), {'loss': zero.detach().view(1)}
        hinge = torch.cat(hinges)
        active = (hinge > 0).sum().float()
        if self.reduction == 'nonzero':
            loss = hinge.sum() / (active + 1e-9) if active > 0 else hinge.sum() * 0
        else:
            loss = hinge.mean()
        loss = loss.view(1)
        self.info.update({
            'loss': loss.detach().clone(),
            'active_frac': (active / hinge.numel()).view(1),
            's_gen': torch.cat(s_gen_all).mean().view(1),
            's_nm': torch.cat(s_nm_all).mean().view(1),
            'misranked_frac': torch.cat(misranked).mean().view(1),
        })
        return loss, self.info
