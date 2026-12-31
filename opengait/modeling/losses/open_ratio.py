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
  - memory_bank: the in-batch gallery has ~24 identities and the test gallery hundreds to thousands, so the in-batch
    d_(1), d_(2) of an intruder and the nearest other identity of a mated probe are far from their test values (the
    FNIR@1%FPIR threshold is set by the few intruders that fall closest to some enrolled identity; GaitBase on Gait3D:
    nearest intruder template 1.37 among 24 vs 1.09 among all 2999 training identities vs 1.10 on test). With
    memory_bank: true every probe (mated or intruder) is compared with one template per training identity:
        d(x, j) = in-batch distance (template, or template U sequences with nm_sequences)  if j is a gallery
                  identity of the fold (current model, with gradient)
                  d(x, b_j)  otherwise, b_j = EMA of the per-identity mean embedding (constant, no gradient)
    and the probe's own identity is always excluded from the candidates (d_other of mated probes; d_(1), d_(2) of
    intruders). Every identity has exactly one candidate distance, so d_(1) and d_(2) always come from two different
    identities. The genuine numerator d(x_m, g_y) stays the in-batch template. The log-ratio is scale invariant, so the
    bank cannot be satisfied by shrinking the embedding space (what discarded the bank in OpenPairLoss, with raw
    distances and an absolute margin). Staleness at high lr remains: the bank is filled from the first iteration but
    used only from bank_start_iter on (forward calls counted by the loss, reset on restart; set it after the first lr
    milestone). The bank is not saved in checkpoints. Labels must be class indices in [0, num_classes).
  - bank_center: subtract the batch mean embedding (per part and channel) at the start of forward. In-batch distances
    are translation invariant, so without bank the loss is unchanged; with bank the templates are stored and compared
    in batch-centred coordinates. Needed because the embeddings fed to this loss (embed_1, before the BNNeck) can
    translate freely: the triplet loss is translation invariant and the BNNeck removes the mean before the CE. Without
    centring the global mean moved ~12 per 5000 iterations (GaitBase Gait3D, uncentred pilot; centred templates moved
    0.46, genuine distance 0.70), so bank_drift_rel was 4-6 and the bank loss was satisfied by moving the whole cloud
    away from the stale templates (|mean| 5 -> 36 by 60k, overflowing the fp16 evaluator).
  - bank_scale (needs bank_center): also divide the centred embeddings by one scalar, the batch RMS of the per-part
    norms sqrt(mean_{i,p} ||x_i^p||^2). One scalar for all parts, so the in-batch log-ratios are unchanged and without
    bank the loss is the same; with bank the templates are stored and compared in normalised coordinates, so neither a
    translation nor a global rescaling of the cloud changes the loss. Needed because with centring only the space
    shrank once the bank was active (mean pairwise distance 1.77 -> 0.47 from 20k to 60k vs 1.69 -> 1.41 without
    bank): current embeddings smaller than the (older, larger) bank templates make every bank candidate look far.
Logs s_gen, s_nm (means before the tail selection), active_frac and misranked_frac (mated probes with s_gen > 0);
with memory_bank also bank_active, bank_filled, nm_from_bank (intruders whose d_(1) is a bank identity) and
gen_from_bank (mated probes whose nearest other identity is a bank identity), bank_drift (staleness: distance between
the stored template of each revisited identity and its mean embedding in the current batch, before the update) and
bank_drift_rel (bank_drift / mean genuine distance d(x_m, g_y) of the step); nan while no identity has been revisited.
Drift monitors (memory_bank only; logged, no effect on the loss), on the raw embeddings before centring/scaling, i.e. the
space the evaluator sees: raw_mean_norm (norm of the batch mean, mean over parts; a growing value is the global
translation of the uncentred Bank pilot), raw_rms (RMS of the per-part norms: global scale), raw_mu_rel
(raw_mean_norm / raw_rms) and bank_age (mean number of forward calls since the stored template of each revisited
identity of the batch was last updated: template staleness in iterations, ~T/2 + T*m/(1-m) with T the visit period).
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
                 detach_second=False, eps=1e-6, memory_bank=False, num_classes=None, bank_momentum=0.5,
                 bank_start_iter=0, bank_center=False, bank_scale=False, loss_term_weight=1.0):
        super(OpenRatioLoss, self).__init__(loss_term_weight)
        if memory_bank and not num_classes:
            raise ValueError('memory_bank needs num_classes (number of training identities)')
        if not 0 <= bank_momentum < 1:
            raise ValueError(f'bank_momentum must be in [0, 1), got {bank_momentum}')
        if bank_scale and not bank_center:
            raise ValueError('bank_scale needs bank_center')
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
        self.memory_bank = memory_bank
        self.num_classes = num_classes
        self.bank_momentum = bank_momentum
        self.bank_start_iter = bank_start_iter
        self.bank_center = bank_center
        self.bank_scale = bank_scale
        self.num_calls = 0
        self.bank_last_call = None  # [num_classes] long: forward call of the last update of each template (-1: never)
        self.last_age = float('nan')
        # Plain tensors (not buffers): the bank is not part of the state dict / checkpoints.
        self.bank = None  # [p, num_classes, c], float32
        self.bank_seen = None  # [num_classes] bool

    @torch.no_grad()
    def bank_drift(self, embeddings, labels):
        """Staleness of the bank: mean-over-parts distance between the stored template of every identity of the batch
        that was already in the bank and its mean embedding in this batch (before the update); nan if none."""
        if self.bank is None:
            return float('nan')
        emb = embeddings.detach().float().permute(2, 0, 1)  # [p, n, c]
        ids, inv = torch.unique(labels, return_inverse=True)
        seen = self.bank_seen[ids]
        if not bool(seen.any()):
            return float('nan')
        means = torch.zeros(emb.shape[0], len(ids), emb.shape[2], device=emb.device, dtype=emb.dtype).index_add_(1, inv, emb)
        means /= torch.bincount(inv, minlength=len(ids)).to(emb.dtype).view(1, -1, 1)
        d = (self.bank[:, ids[seen]] - means[:, seen]).norm(dim=2).mean(0)  # [n_seen]
        return float(d.mean())

    def update_bank(self, embeddings, labels):
        self.last_drift = self.bank_drift(embeddings, labels)
        ids = torch.unique(labels)
        if self.bank_last_call is None or self.bank_last_call.device != labels.device:
            self.bank_last_call = torch.full((self.num_classes,), -1, dtype=torch.long, device=labels.device)
        last = self.bank_last_call[ids]
        seen = last >= 0
        self.last_age = float((self.num_calls - last[seen]).float().mean()) if bool(seen.any()) else float('nan')
        self.bank_last_call[ids] = self.num_calls
        OpenPairLoss.update_bank(self, embeddings, labels)

    def with_bank(self, d_batch, labels_gallery, d_bank, own_label):
        """Per-identity candidate distances [K, n]: in-batch d_batch [n_g, n] for the fold's gallery identities, bank
        distances d_bank [K, n] (constant) for the other seen identities, inf for unseen ones and for own_label [n]."""
        own = torch.arange(self.num_classes, device=own_label.device).unsqueeze(1) == own_label.unsqueeze(0)  # [K, n]
        d = d_bank.masked_fill(own | ~self.bank_seen.unsqueeze(1), float('inf'))
        from_bank = torch.ones_like(d, dtype=torch.bool).index_fill(0, labels_gallery, False)
        d = d.index_copy(0, labels_gallery, d_batch.masked_fill(own[labels_gallery], float('inf')))
        return d, from_bank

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
        if self.memory_bank and labels.max() >= self.num_classes:
            raise ValueError(f'label {int(labels.max())} >= num_classes {self.num_classes}')
        if self.memory_bank:
            with torch.no_grad():  # drift monitors on the raw embeddings (the space the evaluator sees)
                raw = embeddings.detach().float()
                raw_mean_norm = raw.mean(0).norm(dim=0).mean()
                raw_rms = raw.pow(2).sum(1).mean().sqrt()
        if self.bank_center:
            # float32: the uncentred mean can be large; gradient flows through the mean (translation has no effect)
            embeddings = embeddings.float()
            embeddings = embeddings - embeddings.mean(0, keepdim=True)
        if self.bank_scale:
            # one scalar (RMS of the per-part norms [n, c, p] -> over n and p): log-ratios unchanged, bank scale-free
            rms = embeddings.pow(2).sum(1).mean().sqrt()
            embeddings = embeddings / (rms + self.eps)
        use_bank = self.memory_bank and self.num_calls >= self.bank_start_iter and self.bank is not None \
            and bool(self.bank_seen.any())
        self.num_calls += 1
        if use_bank:
            # mean-over-parts distance of every sample to every bank template, computed once: [K, n]
            d_bank_all = compute_distance(self.bank, embeddings.permute(2, 0, 1).contiguous().float()).mean(0)
        hinges, s_gen_all, s_nm_all, misranked, nm_bank, gen_bank, d_gen_all = [], [], [], [], [], [], []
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
            if use_bank:
                d_full, from_bank = self.with_bank(d_cand_m, labels_gallery, d_bank_all[:, probe_match],
                                                   labels[probe_match])
                d_other, arg = d_full.min(0)
                gen_bank.append(from_bank.gather(0, arg.unsqueeze(0)).squeeze(0).float())
            else:
                d_other = d_cand_m.masked_fill(own, float('inf')).min(0)[0]  # [n_m]
            s_gen = log(d_gen) - log(d_other)
            d_gen_all.append(d_gen.detach())

            # non-mated probes: two nearest identities
            d_cand_u = self.identity_distances(gallery, labels_gallery, known_idx, labels, embeddings, emb_u)  # [n_g, n_u]
            if use_bank:
                d_cand_u, from_bank = self.with_bank(d_cand_u, labels_gallery, d_bank_all[:, probe_nonmatch],
                                                     labels[probe_nonmatch])
                nm_bank.append(from_bank.gather(0, d_cand_u.argmin(0, keepdim=True)).squeeze(0).float())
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

        if self.memory_bank:
            self.update_bank(embeddings, labels)  # after the distances: this step used the previous bank
            dev = embeddings.device
            mean_gen = float(torch.cat(d_gen_all).mean()) if d_gen_all else float('nan')
            self.info.update({
                'bank_drift': torch.tensor([self.last_drift], device=dev),
                'bank_drift_rel': torch.tensor([self.last_drift / mean_gen], device=dev),
                'bank_age': torch.tensor([self.last_age], device=dev),
                'raw_mean_norm': raw_mean_norm.view(1),
                'raw_rms': raw_rms.view(1),
                'raw_mu_rel': (raw_mean_norm / (raw_rms + self.eps)).view(1),
                'bank_active': torch.tensor([float(use_bank)], device=embeddings.device),
                'bank_filled': self.bank_seen.float().mean().view(1),
                'nm_from_bank': (torch.cat(nm_bank).mean().view(1) if nm_bank
                                 else torch.zeros(1, device=embeddings.device)),
                'gen_from_bank': (torch.cat(gen_bank).mean().view(1) if gen_bank
                                  else torch.zeros(1, device=embeddings.device)),
            })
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
