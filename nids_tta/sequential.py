"""Sequential (truly continual) CTTA over real-world domain sequences."""

import gc

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from .config import BATCH_SIZE, DATASETS, FEW_SHOT_RATIO, LATENT_DIM, MIN_POOL_SIZE, PRETRAIN_EPOCHS, SAMPLE_N, SEED, SPLINE_TRUE, device
from .adaptation import SplineActivationGate
from .ctta import run_ctta
from .data import load_dataset, make_source_loaders, make_target_loaders
from .losses import pool_prior
from .models import KanAEClassifier, get_trainable_params
from .seeding import seed_everything, seeded_generator
from .training import evaluate, get_spline_only_params, run_phase1_pretraining


SEQ_ARCHS      = ['kan']                      # add 'cnn'/'tab' for contrast
SEQUENCES      = [
    ('CICIDS2018', 'ToN-IoT', 'UNSW-NB15'),  # source, then targets in order
    ('UNSW-NB15', 'ToN-IoT', 'CICIDS2018'),
]
# Variant spec: replay = mix ALL previously-seen labelled pools into the CE
# term (the analyst who labelled 100 flows at each past site still has them —
# a near-free, deployment-honest assumption); gate = 'off' | 'stage'
# (per-stage AGSA, mass reset each domain) | 'cumulative' (NOVELTY: masks
# persist and freeze_current() folds each domain's activated coefficients
# into a protected set, partitioning the spline support across the sequence).
SEQ_VARIANTS = [
    {'name': 'AGSA per-stage',           'replay': False, 'gate': 'stage'},
    {'name': 'no AGSA',                  'replay': False, 'gate': 'off'},
    {'name': 'replay, no AGSA',          'replay': True,  'gate': 'off'},
    # Completes the 2x2 (replay x gate) so endpoint gains can be
    # attributed between the two mechanisms instead of only their combination.
    {'name': 'replay + AGSA',            'replay': True,  'gate': 'stage'},
    {'name': 'replay + cumulative AGSA', 'replay': True,  'gate': 'cumulative'},
]

# Fraction of each replay-pool epoch drawn from the CURRENT domain.
# A uniform union dilutes the current domain to 1/k at stage k (~15 F1 points
# lower on the final target); weighting restores the retention/plasticity
# dial. 0.5 = half current, half all past domains.
REPLAY_CURRENT_FRAC = 0.5


def build_replay_pool(current_pool, past_pools, current_frac=None):
    """
    Replay pool = current domain's pool + all past domains' pools, with
    the current domain oversampled (by deterministic duplication) so it makes
    up ~current_frac of the mix. Uniform union (current_frac=None) dilutes the
    current domain to 1/k at stage k — observed to cost ~15 F1 on the final
    target; weighting restores plasticity while keeping full retention signal.
    """
    xs_p = torch.cat([l.dataset.tensors[0] for l in past_pools])
    ys_p = torch.cat([l.dataset.tensors[1] for l in past_pools])
    x_c, y_c = current_pool.dataset.tensors
    if current_frac is not None and len(past_pools) > 0:
        # duplicate current pool so n_current*k / (n_current*k + n_past) ~ frac
        k = max(1, int(round(current_frac / max(1e-9, 1 - current_frac)
                             * len(ys_p) / max(1, len(y_c)))))
        x_c = x_c.repeat(k, *([1] * (x_c.dim() - 1)))
        y_c = y_c.repeat(k)
    xs = torch.cat([x_c, xs_p])
    ys = torch.cat([y_c, ys_p])
    ds = TensorDataset(xs, ys)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True,
                      generator=seeded_generator())


def run_sequence(seq_arch, seq):
    """Run every SEQ_VARIANTS variant on one domain sequence (no reset between
    stages). Re-seeded at the start. Returns the per-stage result rows."""
    datasets = DATASETS
    seq_results = []

    seq_src = seq[0]
    seed_everything(SEED)
    print('=' * 80)
    print(f'SEQUENTIAL | Arch: {seq_arch.upper()} | ' + ' -> '.join(seq))
    print('=' * 80)

    # Source pretraining
    X_s, y_s, seq_feat = load_dataset(datasets[seq_src], sample_n=SAMPLE_N)
    seq_input_dim = X_s.shape[1]
    seq_l_tr, seq_l_te, seq_scaler = make_source_loaders(X_s, y_s)
    # A 100-sample stratified SOURCE pool for replay variants —
    # the operator plainly retains a handful of labelled source flows,
    # and the dominant forgetting observed is source collapse, which
    # target-only replay cannot address.
    src_pool_n = max(int(round(len(y_s) * FEW_SHOT_RATIO)), MIN_POOL_SIZE)
    Xp_s, _, yp_s, _ = train_test_split(
        X_s, y_s, train_size=src_pool_n, random_state=SEED, stratify=y_s)
    Xp_s = seq_scaler.transform(Xp_s)
    seq_src_pool = DataLoader(
        TensorDataset(torch.from_numpy(Xp_s), torch.from_numpy(yp_s)),
        batch_size=BATCH_SIZE, shuffle=True, generator=seeded_generator())
    del X_s, y_s, Xp_s, yp_s; gc.collect()
    seq_model = run_phase1_pretraining(seq_arch, seq_src, seq_input_dim,
                                       seq_l_tr, device,
                                       PRETRAIN_EPOCHS, LATENT_DIM)
    seq_state = {k: v.clone() for k, v in seq_model.state_dict().items()}

    # Loaders for every target in the sequence (fresh 100-sample pool
    # per domain — the analyst labels a small batch at each new site)
    seq_pools, seq_streams = {}, {}
    for name in seq[1:]:
        X_t, y_t, _ = load_dataset(datasets[name], sample_n=SAMPLE_N,
                                   align_to=list(seq_feat))
        p, s = make_target_loaders(X_t, y_t, external_scaler=seq_scaler)
        seq_pools[name], seq_streams[name] = p, s
        del X_t, y_t; gc.collect()

    seq_rng  = torch.get_rng_state()
    seq_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    for variant in SEQ_VARIANTS:
        var_name = variant['name']
        torch.set_rng_state(seq_rng)
        if seq_cuda is not None:
            torch.cuda.set_rng_state_all(seq_cuda)
        seq_model.load_state_dict(seq_state)

        # NOVELTY (cumulative AGSA): persistent gates, built once per
        # variant on the layer(s) run_ctta will train, owned here.
        cum_gates = []
        if variant['gate'] == 'cumulative' and isinstance(seq_model, KanAEClassifier):
            tp = get_spline_only_params(seq_model) if SPLINE_TRUE \
                 else get_trainable_params(seq_model)
            tp_ids = {id(p) for p in tp}
            for layer in seq_model.encoder.layers:
                if any(id(p) in tp_ids for p in layer.parameters()):
                    try:
                        g = SplineActivationGate(layer)
                        g.capture = False   # no mass from the
                        cum_gates.append(g) # stage-0 evaluations
                    except ValueError:
                        pass

        def eval_all_domains(stage_label, extra=None):
            row = {'Architecture': seq_arch,
                   'Sequence': ' -> '.join(seq),
                   'Source': seq_src,
                   'Target1': seq[1],
                   'Target2': seq[2],
                   'Variant': var_name,
                   'Stage': stage_label}
            row['F1 source'] = evaluate(
                seq_model, seq_l_te, device,
                desc=f'[{var_name}|{stage_label}] {seq_src} (source)')
            for pos, name in enumerate(seq[1:], start=1):
                row[f'F1 target{pos}'] = evaluate(
                    seq_model, seq_streams[name], device,
                    desc=f'[{var_name}|{stage_label}] {name}')
            if extra:
                row.update(extra)
            seq_results.append(row)

        eval_all_domains(f'0: pretrain({seq_src})')

        # NO reset between stages — this is the continual protocol.
        # Replay variants start with the retained source pool.
        past_pools = [seq_src_pool] if variant['replay'] else []
        try:
            for i, name in enumerate(seq[1:], start=1):
                print(f'\n--- [{var_name}] Stage {i}: CTTA on {name} '
                      f'(no reset) ---')
                current_pool = seq_pools[name]
                if variant['replay']:
                    stage_pool = build_replay_pool(
                        current_pool, past_pools,
                        current_frac=REPLAY_CURRENT_FRAC)
                    print(f'[Replay] pool = current({name}) at '
                          f'~{REPLAY_CURRENT_FRAC:.0%} + '
                          f'{len(past_pools)} past domain(s) '
                          f'({len(stage_pool.dataset)} samples)')
                else:
                    stage_pool = current_pool
                # entropy anchor always uses the CURRENT domain's rate
                stage_prior = pool_prior(seq_pools[name], device)

                run_ctta(seq_model, seq_streams[name], stage_pool,
                         device, spline_only=SPLINE_TRUE,
                         spline_gate=(False if variant['gate'] == 'off'
                                      else None),
                         prior=stage_prior,
                         external_gates=(cum_gates or None)
                                        if variant['gate'] == 'cumulative'
                                        else None)

                extra = None
                if variant['gate'] == 'cumulative' and cum_gates:
                    fracs = []
                    for gi, g in enumerate(cum_gates):
                        cov = g.coverage()
                        pf = g.freeze_current()
                        fracs.append(pf)
                        print(f'[Cumulative AGSA] layer {gi}: '
                              f'{cov:.1%} active this stage; '
                              f'{pf:.1%} now protected (owned by '
                              f'domains seen so far).')
                    extra = {'Protected frac': float(np.mean(fracs))}
                past_pools.append(current_pool)   # becomes 'past' now
                eval_all_domains(f'{i}: after CTTA {name}', extra=extra)
        finally:
            for g in cum_gates:
                g.remove()

    del seq_model, seq_state, seq_pools, seq_streams, seq_l_tr, seq_l_te, seq_src_pool
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return seq_results
