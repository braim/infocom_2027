"""Few-shot layer-selective continual test-time adaptation (run_ctta)."""

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import f1_score

from .config import FEW_SHOT_W, RECON_SOURCE, RECON_W_TTA, RESTORE_PROB, TTA_LR, TTA_STEPS, USE_ENTROPY, USE_SPLINE_GATE
from .adaptation import SplineActivationGate, StochasticRestore, reset_loader_generator
from .losses import labels_of, make_criterion, pool_prior, stream_entropy_loss
from .models import KanAEClassifier, get_trainable_params
from .training import get_spline_only_params


def run_ctta(model, stream_loader, pool_loader, device, spline_only=False,
             ewc=None, ewc_lambda=0.0, spline_gate=None,
             train_all=False, restore_prob=None,
             prior=None, external_gates=None):
    if train_all:
        train_params = list(model.parameters())
    elif spline_only:
        train_params = get_spline_only_params(model)
    else:
        train_params = get_trainable_params(model)

    if len(train_params) == 0:
        raise RuntimeError('run_ctta: no trainable parameters were selected.')

    trainable_ids = {id(p) for p in train_params}
    for p in model.parameters():
        p.requires_grad = (id(p) in trainable_ids)

    optimizer = optim.Adam(train_params, lr=TTA_LR)
    ce_crit   = make_criterion(labels_of(pool_loader), device)
    if USE_ENTROPY:
        prior = pool_prior(pool_loader, device) if prior is None else prior.to(device)
    else:
        prior = None

    restore   = StochasticRestore(train_params, RESTORE_PROB if restore_prob is None else restore_prob)
    use_gate = USE_SPLINE_GATE if spline_gate is None else spline_gate
    manage_gates = external_gates is None
    gates = []
    if not manage_gates:
        gates = list(external_gates)
        for g in gates:
            g.capture = True
    elif use_gate and isinstance(model, KanAEClassifier):
        for layer in model.encoder.layers:
            if any(id(p) in trainable_ids for p in layer.parameters()):
                try:
                    gates.append(SplineActivationGate(layer))
                except ValueError:
                    pass
    model.train()

    reset_loader_generator(pool_loader)
    pool_iter = iter(pool_loader)
    def next_pool():
        nonlocal pool_iter
        try:
            return next(pool_iter)
        except StopIteration:
            pool_iter = iter(pool_loader)
            return next(pool_iter)

    all_preds, all_labels = [], []
    trajectory = []
    batch_count = 0
    TRAJ_INTERVAL = 20

    try:
        for x_stream, y_stream in stream_loader:
            x_stream = x_stream.to(device)

            with torch.no_grad():
                model.eval()
                logits_f, _, _ = model(x_stream)
                preds = logits_f.argmax(1).cpu().numpy()
                model.train()

            all_preds.extend(preds)
            all_labels.extend(y_stream.numpy())

            for _ in range(TTA_STEPS):
                optimizer.zero_grad()

                x_pool, y_pool = next_pool()
                x_pool = x_pool.to(device)
                y_pool = y_pool.to(device)
                logits_pool, recon_pool, _ = model(x_pool)
                loss_ce = ce_crit(logits_pool, y_pool)

                loss = FEW_SHOT_W * loss_ce

                if USE_ENTROPY or RECON_SOURCE in ('stream', 'both'):
                    logits_s, recon_s, _ = model(x_stream)
                    if USE_ENTROPY:
                        loss = loss + stream_entropy_loss(logits_s, prior)
                    if RECON_SOURCE in ('stream', 'both'):
                        loss = loss + RECON_W_TTA * F.mse_loss(recon_s, x_stream)

                if RECON_SOURCE in ('pool', 'both'):
                    benign_mask = (y_pool == 0)
                    if benign_mask.any():
                        loss_recon = F.mse_loss(recon_pool[benign_mask], x_pool[benign_mask])
                        loss = loss + RECON_W_TTA * loss_recon

                if ewc is not None and ewc_lambda > 0:
                    loss = loss + ewc_lambda * ewc.penalty()

                if not (torch.isnan(loss) or torch.isinf(loss)):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(train_params, max_norm=1.0)
                    optimizer.step()
                    restore()

            batch_count += 1
            if batch_count % TRAJ_INTERVAL == 0:
                trajectory.append((batch_count, f1_score(all_labels, all_preds, zero_division=0)))

        if batch_count % TRAJ_INTERVAL != 0:
            trajectory.append((batch_count, f1_score(all_labels, all_preds, zero_division=0)))
    finally:
        if manage_gates:
            for g in gates:
                g.remove()
        else:
            for g in gates:
                g.capture = False

    return np.array(all_preds), np.array(all_labels), trajectory
