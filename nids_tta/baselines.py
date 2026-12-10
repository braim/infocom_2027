"""Few-shot baseline (CTTA minus the stream)."""

import gc

import torch
import torch.nn.functional as F
import torch.optim as optim

from .config import FEW_SHOT_W, RECON_W_TTA, TTA_LR
from .adaptation import reset_loader_generator
from .losses import labels_of, make_criterion
from .models import build_model, get_trainable_params
from .training import evaluate, get_spline_only_params


def few_shot_baseline(model_state, pool_loader, stream_loader,
                      input_dim, arch, device, spline_only, epochs=20,
                      train_all=False):
    """
    Fair few-shot baseline = "CTTA minus the stream".

    Identical to run_ctta in: starting point (pretrained model_state),
    trainable parameter subset, supervised pool objective, and optimizer.
    Differs ONLY in never seeing the stream.
    """
    rng_state  = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    fs_model = build_model(arch, input_dim).to(device)
    fs_model.load_state_dict(model_state)

    if train_all:
        # Scratch-baseline mode — all parameters trainable.
        train_params = list(fs_model.parameters())
    else:
        train_params = get_spline_only_params(fs_model) if spline_only \
                       else get_trainable_params(fs_model)
    if len(train_params) == 0:
        raise RuntimeError('few_shot_baseline: empty trainable parameter set.')
    trainable_ids = {id(p) for p in train_params}
    for p in fs_model.parameters():
        p.requires_grad = (id(p) in trainable_ids)

    mode = 'all-params' if train_all else ('spline-only' if spline_only else 'full')
    print(f'[Few-shot/{mode}] updating {len(train_params)} tensors '
          f'({sum(p.numel() for p in train_params)} params).')

    try:
        optimizer = optim.Adam(train_params, lr=TTA_LR)
        # Same imbalance-aware criterion as run_ctta, built from the same
        # pool labels — keeps the 'only difference is the stream' claim intact.
        ce_crit   = make_criterion(labels_of(pool_loader), device)

        reset_loader_generator(pool_loader)
        fs_model.train()
        for epoch in range(epochs):
            for x, y in pool_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits, recon, _ = fs_model(x)

                loss_ce = ce_crit(logits, y)
                loss = FEW_SHOT_W * loss_ce

                benign_mask = (y == 0)
                if benign_mask.any():
                    # NOTE: recon here stays pool-based by definition — this
                    # baseline's defining constraint is zero stream access, so
                    # RECON_SOURCE='stream' cannot apply to it. Any CTTA gain
                    # from stream recon is therefore correctly attributed to
                    # stream access, which is exactly what this baseline isolates.
                    loss_recon = F.mse_loss(recon[benign_mask], x[benign_mask])
                    loss = loss + RECON_W_TTA * loss_recon

                if not (torch.isnan(loss) or torch.isinf(loss)):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(train_params, max_norm=1.0)
                    optimizer.step()

        f1 = evaluate(fs_model, stream_loader, device,
                      desc=f'Few-shot ({mode}, {arch})')
    finally:
        torch.set_rng_state(rng_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)

    del fs_model
    gc.collect()
    return f1
