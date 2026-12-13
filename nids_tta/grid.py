"""Full grid experiment (Tables 1-5 and the KAN figures)."""

import datetime
import gc

import torch
from sklearn.metrics import accuracy_score, f1_score

from .config import AGSA_ABLATION, DATASETS, EWC_LAMBDA, FEW_SHOT_MATCH_STEPS, LATENT_DIM, PRETRAIN_EPOCHS, SAMPLE_N, SCRATCH_BASELINE, SEED, SPLINE_TRUE, TTA_STEPS, device
from .ablation import TypeBAblation
from .baselines import few_shot_baseline
from .ctta import run_ctta
from .data import load_dataset, make_source_loaders, make_target_loaders
from .models import build_model, get_trainable_params
from .retention import KAN_Retention
from .seeding import seed_everything
from .training import evaluate, get_spline_only_params, run_phase1_pretraining, run_phase2_zeroshot
from .viz import plot_adaptation_trajectory, run_all_visualizations


def run_source(arch, src_name):
    """Run every experiment for one (architecture, source) config.

    The RNG is re-seeded at the start, so each config gives the same numbers
    whether it runs alone or as part of the full grid. Returns
    (results rows, ablation rows)."""
    datasets = DATASETS
    src_path = datasets[src_name]
    results = []
    ablation_results = []

    seed_everything(SEED)

    print('=' * 80)
    print(f'EXPERIMENT | Arch: {arch.upper()} | Source: {src_name}')
    print('=' * 80)

    # 1. Load Source
    X_src, y_src, feature_names = load_dataset(src_path, sample_n=SAMPLE_N)
    input_dim = X_src.shape[1]
    loader_src_train, loader_src_test, source_scaler = make_source_loaders(X_src, y_src)
    del X_src, y_src; gc.collect()

    # 2. Pre-train Model
    model = run_phase1_pretraining(arch, src_name, input_dim,
                                   loader_src_train, device,
                                   PRETRAIN_EPOCHS, LATENT_DIM)

    # Save post-pretrain state
    model_state = {k: v.clone() for k, v in model.state_dict().items()}

    kan_ret = None
    if arch == 'kan':
        model.load_state_dict(model_state)
        params_to_protect = get_spline_only_params(model) if SPLINE_TRUE \
                            else get_trainable_params(model)
        kan_ret = KAN_Retention(model, loader_src_test, device, params_to_protect)

    # 3. Determine Targets
    targets = {k: v for k, v in datasets.items() if k != src_name}
    trajectories = {}

    for tgt_name, tgt_path in targets.items():
        print('-' * 80)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f'\n--- [{timestamp}] Executing | Arch: {arch.upper()} | '
              f'Source: {src_name} -> Target: {tgt_name} ---')

        X_tgt, y_tgt, _ = load_dataset(tgt_path, sample_n=SAMPLE_N,
                                       align_to=list(feature_names))

        # Using source scaler for consistency (deployment-realistic)
        pool_tgt_src_sc, stream_tgt_src_sc = make_target_loaders(
            X_tgt, y_tgt, external_scaler=source_scaler)
        del X_tgt, y_tgt; gc.collect()

        # Zero-shot Baseline
        model.load_state_dict(model_state)
        zero_shot_f1 = run_phase2_zeroshot(model, stream_tgt_src_sc, tgt_name, device)

        # Source performance before any adaptation — the reference
        # point for the forgetting/retention analysis below.
        src_f1_pre = evaluate(model, loader_src_test, device,
                              desc=f'Source {src_name} (pre-CTTA)')

        # Step-matched few-shot — same optimizer-step budget as CTTA
        # (len(stream_loader) * TTA_STEPS steps total), so stream access is
        # the only remaining difference between the two methods.
        if FEW_SHOT_MATCH_STEPS:
            import math
            fs_epochs = max(1, math.ceil(len(stream_tgt_src_sc) * TTA_STEPS
                                         / max(len(pool_tgt_src_sc), 1)))
        else:
            fs_epochs = 20
        print(f'[Few-shot] step-matched epochs = {fs_epochs} '
              f'({fs_epochs * len(pool_tgt_src_sc)} steps vs CTTA '
              f'{len(stream_tgt_src_sc) * TTA_STEPS})')

        # Few-shot baselines
        few_shot_spline_f1 = few_shot_baseline(
            model_state, pool_tgt_src_sc, stream_tgt_src_sc,
            input_dim, arch, device, spline_only=True,
            epochs=fs_epochs)     # param-matched control
        few_shot_full_f1 = few_shot_baseline(
            model_state, pool_tgt_src_sc, stream_tgt_src_sc,
            input_dim, arch, device, spline_only=False,
            epochs=fs_epochs)    # full-capacity reference

        # CTTA
        model.load_state_dict(model_state)

        if arch == 'kan':
            print('===Type B Ablation===')
            # ablation rows are returned and saved with the results
            abl_rows = TypeBAblation().run(model, tgt_name,
                                           stream_tgt_src_sc, pool_tgt_src_sc)
            for r in abl_rows:
                r.update({'Architecture': arch, 'Source': src_name})
            ablation_results.extend(abl_rows)
            model.load_state_dict(model_state)

        # run BOTH CTTA modes so the final table reports spline-only and
        # full side by side. Both runs start from identical model AND RNG
        # state so they see the same pool shuffling / stochastic-restore
        # draws — the mode is the only difference. The SPLINE_TRUE
        # (headline) mode runs LAST so downstream visualisations and the
        # retention penalty reflect its adapted state.
        ctta = {}
        headline = 'spline' if SPLINE_TRUE else 'full'
        mode_order = [('full', False), ('spline', True)] if SPLINE_TRUE \
                     else [('spline', True), ('full', False)]
        rng_ckpt  = torch.get_rng_state()
        cuda_ckpt = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

        for mode_name, sp in mode_order:
            torch.set_rng_state(rng_ckpt)
            if cuda_ckpt is not None:
                torch.cuda.set_rng_state_all(cuda_ckpt)
            model.load_state_dict(model_state)
            preds_m, labels_m, traj_m = run_ctta(
                model, stream_tgt_src_sc, pool_tgt_src_sc, device,
                spline_only=sp,
                ewc=kan_ret, ewc_lambda=EWC_LAMBDA,
            )
            # Post-adaptation ('final') evaluation — re-score the full
            # stream with the final adapted model. Legitimate (no stream
            # labels were ever used in training) and comparable one-to-one
            # with the frozen few-shot baseline: streaming F1 carries the
            # burn-in penalty of early unadapted batches, final F1 measures
            # the model CTTA actually produced. The gap between the two IS
            # the burn-in cost.
            final_f1, final_acc = evaluate(model, stream_tgt_src_sc, device,
                                           desc=f'CTTA/{mode_name} FINAL {tgt_name}',
                                           return_acc=True)
            # Source retention — how much source performance survived
            # adaptation. Compare against src_f1_pre.
            src_after = evaluate(model, loader_src_test, device,
                                 desc=f'Source {src_name} after CTTA/{mode_name}')
            ctta[mode_name] = {
                'f1':   f1_score(labels_m, preds_m, zero_division=0),
                'acc':  accuracy_score(labels_m, preds_m),
                'final_f1': final_f1,
                'final_acc': final_acc,
                'src_after': src_after,
                'traj': traj_m,
            }
            print(f'[CTTA/{mode_name}] {tgt_name} - '
                  f'stream F1: {ctta[mode_name]["f1"]:.4f} | '
                  f'final F1: {final_f1:.4f} | '
                  f'Acc: {ctta[mode_name]["acc"]:.4f}')

        # AGSA validation: rerun the headline mode with the gate OFF
        # from identical weights + RNG. Two numbers fall out: target F1
        # without AGSA (claim: no cost) and source F1 after adaptation
        # without AGSA (claim: AGSA protects source knowledge).
        agsa_off = {}
        if AGSA_ABLATION and arch == 'kan':
            torch.set_rng_state(rng_ckpt)
            if cuda_ckpt is not None:
                torch.cuda.set_rng_state_all(cuda_ckpt)
            model.load_state_dict(model_state)
            preds_n, labels_n, _ = run_ctta(
                model, stream_tgt_src_sc, pool_tgt_src_sc, device,
                spline_only=SPLINE_TRUE,
                ewc=kan_ret, ewc_lambda=EWC_LAMBDA,
                spline_gate=False,
            )
            agsa_off = {
                'f1': f1_score(labels_n, preds_n, zero_division=0),
                'final_f1': evaluate(model, stream_tgt_src_sc, device,
                                     desc=f'CTTA no-AGSA FINAL {tgt_name}'),
                'src_after': evaluate(model, loader_src_test, device,
                                      desc=f'Source {src_name} after no-AGSA'),
            }
            print(f'[AGSA ablation] gate ON  -> tgt(final) '
                  f'{ctta[headline]["final_f1"]:.4f} | src-after '
                  f'{ctta[headline]["src_after"]:.4f}')
            print(f'[AGSA ablation] gate OFF -> tgt(final) '
                  f'{agsa_off["final_f1"]:.4f} | src-after '
                  f'{agsa_off["src_after"]:.4f} | src-pre {src_f1_pre:.4f}')
            # restore the headline-mode adapted state for visualizations
            torch.set_rng_state(rng_ckpt)
            if cuda_ckpt is not None:
                torch.cuda.set_rng_state_all(cuda_ckpt)
            model.load_state_dict(model_state)
            run_ctta(model, stream_tgt_src_sc, pool_tgt_src_sc, device,
                     spline_only=SPLINE_TRUE,
                     ewc=kan_ret, ewc_lambda=EWC_LAMBDA)

        trajectories[tgt_name] = ctta[headline]['traj']

        retention_val = None
        if arch == 'kan':
            with torch.no_grad():
                retention_val = kan_ret.penalty().item()
            print(f'[KAN Retention] Penalty ({headline}): {retention_val:.4f}')
            run_all_visualizations(model_state, model, stream_tgt_src_sc,
                                   pool_tgt_src_sc, src_name, tgt_name,
                                   device, feature_names)

        # scratch baseline: same objectives and step budget, but
        # starting from a RANDOM init instead of the pretrained source
        # model, training all parameters. Quantifies what source
        # pretraining is worth. AGSA off (activation gating presumes a
        # source function worth protecting) and stochastic restore off
        # (pulling toward a random init would fight learning).
        scratch = {}
        if SCRATCH_BASELINE:
            # Pretrained + train-all — differs from scratch-CTTA below
            # ONLY in starting weights (same all-params, gate off, restore
            # off), cleanly isolating the value of the pretrained init from
            # the capacity confound (20k vs 103k trainable params).
            torch.set_rng_state(rng_ckpt)
            if cuda_ckpt is not None:
                torch.cuda.set_rng_state_all(cuda_ckpt)
            model.load_state_dict(model_state)
            preds_pa, labels_pa, _ = run_ctta(
                model, stream_tgt_src_sc, pool_tgt_src_sc, device,
                spline_only=False, train_all=True,
                spline_gate=False, restore_prob=0.0)
            scratch['pre_all_final'] = evaluate(
                model, stream_tgt_src_sc, device,
                desc=f'Pretrained TRAIN-ALL CTTA FINAL {tgt_name}')

            torch.set_rng_state(rng_ckpt)
            if cuda_ckpt is not None:
                torch.cuda.set_rng_state_all(cuda_ckpt)
            rand_model = build_model(arch, input_dim).to(device)
            rand_state = {k: v.clone() for k, v in rand_model.state_dict().items()}
            # scratch few-shot: pool-only, all params, matched steps
            scratch['fs'] = few_shot_baseline(
                rand_state, pool_tgt_src_sc, stream_tgt_src_sc,
                input_dim, arch, device, spline_only=False,
                epochs=fs_epochs, train_all=True)
            # scratch CTTA: same stream objectives, all params
            preds_r, labels_r, _ = run_ctta(
                rand_model, stream_tgt_src_sc, pool_tgt_src_sc, device,
                spline_only=False, train_all=True,
                spline_gate=False, restore_prob=0.0)
            scratch['stream'] = f1_score(labels_r, preds_r, zero_division=0)
            scratch['final']  = evaluate(rand_model, stream_tgt_src_sc, device,
                                         desc=f'Scratch CTTA FINAL {tgt_name}')
            print(f'[Scratch] few-shot {scratch["fs"]:.4f} | '
                  f'CTTA stream {scratch["stream"]:.4f} | '
                  f'CTTA final {scratch["final"]:.4f}')
            del rand_model, rand_state
            gc.collect()

        results.append({
            'Architecture': arch,
            'Source': src_name,
            'Target': tgt_name,
            'Zero-Shot F1': zero_shot_f1,
            'Few-Shot F1 (spline)': few_shot_spline_f1,
            'Few-Shot F1 (full)':   few_shot_full_f1,
            'CTTA F1 stream (spline)': ctta['spline']['f1'],
            'CTTA F1 stream (full)':   ctta['full']['f1'],
            'CTTA F1 final (spline)':  ctta['spline']['final_f1'],
            'CTTA F1 final (full)':    ctta['full']['final_f1'],
            'CTTA Acc (spline)': ctta['spline']['acc'],
            'CTTA Acc (full)':   ctta['full']['acc'],
            'CTTA Acc final (spline)': ctta['spline']['final_acc'],
            'CTTA Acc final (full)':   ctta['full']['final_acc'],
            'Scratch Few-Shot F1':    scratch.get('fs'),
            'Scratch CTTA F1 stream': scratch.get('stream'),
            'Scratch CTTA F1 final':  scratch.get('final'),
            'Pretrained TrainAll CTTA F1 final': scratch.get('pre_all_final'),
            'Src F1 pre': src_f1_pre,
            'Src F1 after (spline)': ctta['spline']['src_after'],
            'Src F1 after (full)':   ctta['full']['src_after'],
            'CTTA F1 final (no AGSA)': agsa_off.get('final_f1'),
            'Src F1 after (no AGSA)':  agsa_off.get('src_after'),
            'Retention Penalty': retention_val
        })

    if arch == 'kan':
        plot_adaptation_trajectory(trajectories, src_name)

    # Free the model + loaders (GPU memory hygiene)
    del model, model_state, loader_src_train, loader_src_test, kan_ret
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results, ablation_results
