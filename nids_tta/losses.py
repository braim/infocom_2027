"""Imbalance-aware criteria and the robust entropy objective."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ENTROPY_W, ENT_CONF_FRAC, FOCAL_GAMMA, LOSS_TYPE, MARGINAL_W, MAX_CLASS_WEIGHT


def compute_class_weights(y) -> torch.Tensor:
    """
    Inverse-frequency ('balanced') weights, w_c = N / (n_classes * N_c),
    capped at MAX_CLASS_WEIGHT. Accepts a numpy array or a torch tensor.
    Falls back to uniform weights if a class is absent (can happen in a tiny
    pool) so the criterion never divides by zero.
    """
    if isinstance(y, torch.Tensor):
        y = y.cpu().numpy()
    y = np.asarray(y)
    counts = np.bincount(y, minlength=2).astype(np.float64)
    if (counts == 0).any():
        print('   [class weights] WARNING: a class is missing from the labelled '
              'data — falling back to uniform weights.')
        return torch.ones(2, dtype=torch.float32)
    w = len(y) / (2.0 * counts)
    w = np.minimum(w, MAX_CLASS_WEIGHT)
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    """
    Focal loss (Lin et al., 2017) for class-imbalanced classification.
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    alpha is a per-class weight tensor (here: the same inverse-frequency
    weights as 'weighted_ce'); gamma down-weights easy examples so training
    focuses on the hard minority. Reduces to alpha-weighted CE at gamma=0.
    """
    def __init__(self, alpha: torch.Tensor = None, gamma: float = FOCAL_GAMMA):
        super().__init__()
        self.gamma = gamma
        # registered as a buffer so .to(device) moves it with the module
        self.register_buffer('alpha',
                             alpha if alpha is not None else torch.ones(2))

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        log_pt    = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt        = log_pt.exp()
        alpha_t   = self.alpha.to(logits.device)[targets]
        loss      = -alpha_t * (1.0 - pt) ** self.gamma * log_pt
        return loss.mean()


def make_criterion(y, device) -> nn.Module:
    """
    Build the classification criterion according to LOSS_TYPE, with class
    statistics taken from the labelled data actually used in that phase
    (source train split for pretraining; labelled pool for CTTA and the
    few-shot baseline). Centralised so every training path stays consistent.
    """
    if LOSS_TYPE == 'ce':
        return nn.CrossEntropyLoss()
    weights = compute_class_weights(y).to(device)
    if LOSS_TYPE == 'weighted_ce':
        print(f'   [criterion] weighted CE | weights='
              f'[benign {weights[0]:.2f}, attack {weights[1]:.2f}]')
        return nn.CrossEntropyLoss(weight=weights)
    if LOSS_TYPE == 'focal':
        print(f'   [criterion] focal (gamma={FOCAL_GAMMA}) | alpha='
              f'[benign {weights[0]:.2f}, attack {weights[1]:.2f}]')
        return FocalLoss(alpha=weights, gamma=FOCAL_GAMMA).to(device)
    raise ValueError(f"Unknown LOSS_TYPE={LOSS_TYPE!r}. "
                     f"Choose 'ce', 'weighted_ce', or 'focal'")


def labels_of(loader) -> torch.Tensor:
    """Pull the label tensor back out of a TensorDataset-backed loader so
    criteria can be built from exactly the data a phase trains on."""
    return loader.dataset.tensors[1]


def pool_prior(loader, device) -> torch.Tensor:
    """
    Class prior estimated from the labelled pool. Because the pool is a
    stratified sample of the target, its attack rate is an unbiased estimate
    of the stream's — the one piece of distributional knowledge CTTA is
    legitimately allowed to use. Clamped away from 0 so the KL term below is
    always finite.
    """
    y = labels_of(loader).cpu().numpy()
    r = float(np.mean(y))
    prior = torch.tensor([1.0 - r, r], dtype=torch.float32, device=device)
    return prior.clamp_min(1e-3)


def stream_entropy_loss(logits_s, prior):
    """
    Robust entropy objective. Plain entropy minimisation fails in two
    documented ways:

      (1) noisy gradients from unreliable samples — high-entropy predictions
          sit near the decision boundary, and pushing them to be confident in
          whatever direction they currently lean amplifies errors
          (Niu et al. 2022, EATA).
      (2) majority-class collapse — unconstrained confidence maximisation on
          an imbalanced stream is minimised by predicting 'benign' for
          everything, silently destroying attack recall.

    Remedies, applied together:
      - reliability filter: only samples with entropy below
        E0 = ENT_CONF_FRAC * ln(2) contribute (ln(2) = max binary entropy);
      - confidence weighting: contributions scaled by exp(E0 - e), so the
        most confident samples dominate (EATA's weighting);
      - prior anchor: KL(batch-mean prediction || pool prior) penalises drift
        of the predicted class ratio away from the pool's attack rate. This
        replaces SHOT-style marginal-entropy 'diversity', whose implicit
        balanced-classes assumption is wrong for NIDS (a 50/50 pull on a 3%%
        attack stream is itself a collapse pressure, just toward the middle).

    Returns a scalar loss (0 contribution from the entropy term if no sample
    passes the filter — the KL anchor is always active).
    """
    E0 = ENT_CONF_FRAC * float(np.log(2.0))
    log_probs = F.log_softmax(logits_s, dim=1)
    probs     = log_probs.exp()
    ent       = -(probs * log_probs).sum(dim=1)

    mask = ent < E0
    if mask.any():
        w = torch.exp(E0 - ent[mask]).detach()   # EATA weights — no grad through w
        loss_ent = (w * ent[mask]).sum() / w.sum()
    else:
        loss_ent = logits_s.new_zeros(())

    p_bar   = probs.mean(dim=0).clamp_min(1e-8)
    loss_kl = (p_bar * (p_bar / prior).log()).sum()

    return ENTROPY_W * loss_ent + MARGINAL_W * loss_kl
