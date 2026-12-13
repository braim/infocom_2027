"""Trainable-subset and loss-term (Table 5) ablations."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import f1_score

from .config import FEW_SHOT_W, RECON_SOURCE, RECON_W_TTA, RESTORE_PROB, TTA_LR, TTA_STEPS, USE_SPLINE_GATE
from .adaptation import SplineActivationGate, StochasticRestore, reset_loader_generator
from .losses import labels_of, make_criterion, pool_prior, stream_entropy_loss
from .models import CnnAEClassifier, KanAEClassifier, TabTransformerAEClassifier, get_trainable_params
from .training import evaluate, get_spline_only_params


class TypeBAblation:
    def run(self, model, target_name, stream_loader, pool_loader):
        device = next(model.parameters()).device
        model_state = {k: v.clone() for k, v in model.state_dict().items()}

        rng_state  = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        prev_flags = {id(p): p.requires_grad for p in model.parameters()}

        def _norm_params(m):
            out = []
            for mod in m.modules():
                if isinstance(mod, (nn.LayerNorm, nn.GroupNorm)):
                    out.extend(mod.parameters())
            return out

        def _classifier_params(m):
            return list(m.classifier.parameters())

        def _last_layer_full_params(m):
            params = []
            if isinstance(m, KanAEClassifier):
                params.extend(m.encoder.layers[-1].parameters())
            elif isinstance(m, CnnAEClassifier):
                last = None
                for mod in m.encoder.modules():
                    if isinstance(mod, (nn.Conv1d, nn.Linear)):
                        last = mod
                if last is not None:
                    params.extend(last.parameters())
            elif isinstance(m, TabTransformerAEClassifier):
                params.extend(m.encoder_out.parameters())
            return params

        def run_ctta_ablate(m, s_loader, p_loader, dev,
                            trainable='spline_only',
                            use_ce=True, use_ent=True, use_recon=True):
            if trainable == 'spline_only':
                train_params = get_spline_only_params(m)
            elif trainable == 'splines_norm':
                train_params = get_spline_only_params(m) + _norm_params(m)
            elif trainable == 'splines_cls':
                train_params = get_spline_only_params(m) + _classifier_params(m)
            elif trainable == 'splines_norm_cls':
                train_params = get_spline_only_params(m) + _norm_params(m) + _classifier_params(m)
            elif trainable == 'last_layer_full':
                train_params = _last_layer_full_params(m)
            elif trainable == 'full':
                train_params = get_trainable_params(m)
            else:
                raise ValueError(f'unknown trainable={trainable!r}')

            seen, deduped = set(), []
            for p in train_params:
                if id(p) not in seen:
                    seen.add(id(p))
                    deduped.append(p)
            train_params = deduped

            trainable_ids = {id(p) for p in train_params}
            for p in m.parameters():
                p.requires_grad = (id(p) in trainable_ids)

            optimizer = optim.Adam(train_params, lr=TTA_LR)
            # Same imbalance-aware criterion as the headline run_ctta so
            # ablation numbers stay directly comparable to it.
            ce_crit   = make_criterion(labels_of(p_loader), device)
            # Stochastic restore, identical to the headline run.
            restore   = StochasticRestore(train_params, RESTORE_PROB)
            trainable_ids_a = {id(p) for p in train_params}
            gates = []
            if USE_SPLINE_GATE and isinstance(m, KanAEClassifier):
                for layer in m.encoder.layers:
                    if any(id(p) in trainable_ids_a for p in layer.parameters()):
                        try:
                            gates.append(SplineActivationGate(layer))
                        except ValueError:
                            pass
            m.train()

            reset_loader_generator(p_loader)
            pool_iter = iter(p_loader)
            def next_pool():
                nonlocal pool_iter
                try:
                    return next(pool_iter)
                except StopIteration:
                    pool_iter = iter(p_loader)
                    return next(pool_iter)

            all_preds, all_labels = [], []
            # Pool prior for the robust entropy anchor (see run_ctta)
            prior = pool_prior(p_loader, dev)

            try:
                for x_stream, y_stream in s_loader:
                    x_stream = x_stream.to(dev)

                    # Predict-then-adapt — same protocol as run_ctta, so
                    # the ablations stay directly comparable to the headline number.
                    with torch.no_grad():
                        m.eval()
                        logits_f, _, _ = m(x_stream)
                        preds = logits_f.argmax(1).cpu().numpy()
                        m.train()
                    all_preds.extend(preds)
                    all_labels.extend(y_stream.numpy())

                    for _ in range(TTA_STEPS):
                        optimizer.zero_grad()
                        x_pool, y_pool = next_pool()
                        x_pool = x_pool.to(dev)
                        y_pool = y_pool.to(dev)
                        logits_pool, recon_pool, _ = m(x_pool)
                        loss_ce = ce_crit(logits_pool, y_pool)

                        loss = torch.tensor(0.0, device=dev)
                        if use_ce:
                            loss = loss + FEW_SHOT_W * loss_ce

                        need_stream = use_ent or (use_recon and RECON_SOURCE in ('stream', 'both'))
                        if need_stream:
                            logits_s, recon_s, _ = m(x_stream)
                        if use_ent:
                            loss = loss + stream_entropy_loss(logits_s, prior)
                        if use_recon:
                            if RECON_SOURCE in ('stream', 'both'):
                                loss = loss + RECON_W_TTA * F.mse_loss(recon_s, x_stream)
                            if RECON_SOURCE in ('pool', 'both'):
                                benign_mask = (y_pool == 0)
                                if benign_mask.any():
                                    loss = loss + RECON_W_TTA * F.mse_loss(
                                        recon_pool[benign_mask], x_pool[benign_mask])

                        if loss.requires_grad and not (torch.isnan(loss) or torch.isinf(loss)):
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(train_params, max_norm=1.0)
                            optimizer.step()
                            restore()   # Stochastic restore after each update
            finally:
                for g in gates:
                    g.remove()

            # Also score the final adapted model on the full stream. The RNG is
            # restored so this does not change the configs that run after it.
            rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            final_f1 = evaluate(m, s_loader, dev, desc=f'Ablation FINAL {target_name}')
            torch.set_rng_state(rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

            return f1_score(all_labels, all_preds, zero_division=0), final_f1

        def run_experiments_for_target(m, t_name, s_loader, p_loader):
            print('\n' + '=' * 80)
            print(f'ABLATION B TARGET: {t_name}')
            print('=' * 60)
            print('Trainable-subset ablation')
            print('=' * 60)
            table3_order = [
                ('spline_only',      'Spline-only'),
                ('splines_norm',     'Splines + norm'),
                ('splines_cls',      'Splines + classifier'),
                ('splines_norm_cls', 'Splines + norm + classifier'),
                ('last_layer_full',  'Last KAN layer (incl. base path)'),
                ('full',             'Norm + classifier + last layer'),
            ]
            t3, t3_final = {}, {}
            for key, label in table3_order:
                m.load_state_dict(model_state)
                t3[key], t3_final[key] = run_ctta_ablate(m, s_loader, p_loader, device, trainable=key)
                print(f'  {label:35s}  F1 = {t3[key]:.4f}')

            print('\n' + '=' * 60)
            print('Loss-term ablation (spline-only)')
            print('=' * 60)
            loss_configs = [
                ('CE + ent + recon',      True,  True,  True),
                ('CE + ent only',         True,  True,  False),
                ('CE + recon only',       True,  False, True),   # isolates
                ('CE only',               True,  False, False),  # recon's contribution
                ('ent only (TENT-like)',  False, True,  False),
            ]
            t4, t4_final = {}, {}
            for name, ce, ent, recon in loss_configs:
                m.load_state_dict(model_state)
                t4[name], t4_final[name] = run_ctta_ablate(
                    m, s_loader, p_loader, device, trainable='spline_only',
                    use_ce=ce, use_ent=ent, use_recon=recon)
                print(f'  {name:25s}  F1 = {t4[name]:.4f}')

            print(f'\n--- Summary for {t_name} (rounded to 2 dp) ---')
            print('Trainable subset:')
            for key, label in table3_order:
                print(f'  {label:35s} {t3[key]:.2f}')
            print('Loss terms:')
            for name, *_ in loss_configs:
                print(f'  {name:25s} {t4[name]:.2f}')
            print('=' * 80)

            # Return structured rows for persistence
            rows = [{'Target': t_name, 'Table': 'trainable-subset', 'Config': label,
                     'F1': t3[key], 'F1 final': t3_final[key]} for key, label in table3_order]
            rows += [{'Target': t_name, 'Table': 'loss-terms', 'Config': name,
                      'F1': t4[name], 'F1 final': t4_final[name]} for name, *_ in loss_configs]
            return rows

        try:
            rows = run_experiments_for_target(model, target_name, stream_loader, pool_loader)
        finally:
            model.load_state_dict(model_state)               # restore weights
            for p in model.parameters():
                p.requires_grad = prev_flags.get(id(p), True)
            torch.set_rng_state(rng_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
        return rows
