"""Source pre-training, evaluation and zero-shot baseline."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score

from .config import PRETRAIN_LR, RECON_W, WEIGHT_DECAY
from .losses import labels_of, make_criterion
from .models import CnnAEClassifier, KanAEClassifier, TabTransformerAEClassifier, build_model


def pretrain_source(model, loader, epochs, device):
    """
    Joint supervised + reconstruction pre-training.
    Loss = CrossEntropy(logits, y) + RECON_W * MSE(recon, x)
    """
    optimizer = optim.Adam(model.parameters(), lr=PRETRAIN_LR, weight_decay=WEIGHT_DECAY)
    ce_crit   = make_criterion(labels_of(loader), device)
    mse_crit  = nn.MSELoss()
    model.train()

    for epoch in range(epochs):
        total_loss, correct, total, n_batches = 0.0, 0, 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, recon, _ = model(x)
            loss = ce_crit(logits, y) + RECON_W * mse_crit(recon, x)
            if not (torch.isnan(loss) or torch.isinf(loss)):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()
                n_batches  += 1
            correct += (logits.argmax(1) == y).sum().item()
            total   += y.size(0)
        print(f'[Pretrain] Epoch {epoch+1}/{epochs} | '
              f'Loss: {total_loss/max(n_batches,1):.4f} | '
              f'Acc: {correct/total:.4f}')


def evaluate(model, loader, device, desc='Eval', return_acc=False):
    """Evaluate using classifier head — argmax of logits. Returns F1, or
    (F1, accuracy) with return_acc=True."""
    was_training = model.training
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            logits, _, _ = model(x.to(device))
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(y.numpy())
    if was_training:
        model.train()
    preds  = np.array(all_preds)
    labels = np.array(all_labels)
    f1  = f1_score(labels, preds, zero_division=0)
    acc = accuracy_score(labels, preds)
    print(f'[{desc}] F1: {f1:.4f} | Acc: {acc:.4f}')
    return (f1, acc) if return_acc else f1


def get_spline_only_params(model):
    """
    Minimal-parameter trainable set for CTTA, per architecture.
    """
    params = []

    if isinstance(model, KanAEClassifier):
        if not hasattr(model.encoder, 'layers') or len(model.encoder.layers) == 0:
            return []
        last = model.encoder.layers[-1]
        if hasattr(last, 'spline_weight') and isinstance(last.spline_weight, torch.nn.Parameter):
            params.append(last.spline_weight)
        if hasattr(last, 'spline_scaler') and isinstance(last.spline_scaler, torch.nn.Parameter):
            params.append(last.spline_scaler)

    elif isinstance(model, CnnAEClassifier):
        last_layer = None
        for m in model.encoder.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                last_layer = m
        if last_layer is not None:
            params.extend(last_layer.parameters())

    elif isinstance(model, TabTransformerAEClassifier):
        params.extend(model.encoder_out.parameters())

    return params


def run_phase1_pretraining(arch, source_name, input_dim, loader, device, epochs, latent_dim):
    print('=' * 60)
    print(f'PHASE 1: SOURCE PRE-TRAINING ({source_name}) | {arch.upper()}')
    print('=' * 60)

    model = build_model(arch, input_dim).to(device)
    pretrain_source(model, loader, epochs=epochs, device=device)
    return model


def run_phase2_zeroshot(model, stream_loader, target_name, device):
    print(f'\n--- PHASE 2: ZERO-SHOT BASELINE ({target_name}) ---')
    return evaluate(model, stream_loader, device, desc=f'Zero-shot {target_name}')
