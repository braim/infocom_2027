"""Consolidating per-site adapted KANs: static merges, SSR routing and the
joint-pool baseline (Tables 6 and 7).

One source model is adapted to each of the other two domains separately
(spline-only CTTA with AGSA). The two adapted copies are then
  * merged in weight space (uniform soup, task arithmetic, AGSA-routed), or
  * kept as spline overlays and selected by Spline-Support Routing (SSR):
    traffic goes to the overlay whose basis-activation fingerprint it matches,
    per flow or per window of flows.
The joint-pool baseline fine-tunes one model on the three labelled pools."""

import gc
import os

import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from .config import DATASETS, FIG_DIR, LATENT_DIM, PRETRAIN_EPOCHS, SAMPLE_N, SEED, SPLINE_GATE_THRESH, TTA_LR, device
from .adaptation import SplineActivationGate
from .ctta import run_ctta
from .data import load_dataset, make_source_loaders, make_target_loaders
from .losses import make_criterion
from .models import get_trainable_params
from .seeding import seed_everything
from .training import evaluate, run_phase1_pretraining

ARCH           = 'kan'
ALPHAS         = [0.0, 0.25, 0.5, 0.75, 1.0]
EVAL_N         = 200_000     # merged / routed models are scored on a random
                             # subsample of each target stream
EVAL_BATCH     = 1024
SSR_EPS        = 1e-8
SSR_FP_BATCHES = 200         # unlabelled batches used to record a fingerprint
WINDOWS        = [1, 4, 16, 64, 256, 512]
SWITCH_SEG_N   = 100_000     # flows per domain in the switching stream
SWITCH_WINDOW  = 512
JOINT_POOL_PER_DOMAIN = 100
JOINT_STEPS           = 20   # full-batch steps, matching the few-shot protocol


# ── Weight-space helpers ──────────────────────────────────────────────────────
def snapshot(model):
    """CPU copy of a state dict."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def diff_keys(sd_a, sd_b):
    """Keys whose tensors differ between two state dicts."""
    return [k for k in sd_a if not torch.equal(sd_a[k], sd_b[k])]


def interpolate(sd_src, sd_tgt, alpha):
    """theta(alpha) = theta_src + alpha * (theta_tgt - theta_src)."""
    out = {k: v.clone() for k, v in sd_src.items()}
    for k in sd_src:
        if sd_src[k].dtype.is_floating_point:
            out[k] = sd_src[k] + alpha * (sd_tgt[k] - sd_src[k])
    return out


def merge_uniform(sd_src, sd_a, sd_b):
    """Model soup: theta_src + (delta_A + delta_B) / 2."""
    sd = {k: v.clone() for k, v in sd_src.items()}
    for k in set(diff_keys(sd_src, sd_a)) | set(diff_keys(sd_src, sd_b)):
        sd[k] = sd_src[k] + 0.5*(sd_a[k]-sd_src[k]) + 0.5*(sd_b[k]-sd_src[k])
    return sd


def merge_task_arithmetic(sd_src, sd_a, sd_b):
    """Task arithmetic: theta_src + delta_A + delta_B."""
    sd = {k: v.clone() for k, v in sd_src.items()}
    for k in set(diff_keys(sd_src, sd_a)) | set(diff_keys(sd_src, sd_b)):
        sd[k] = sd_src[k] + (sd_a[k]-sd_src[k]) + (sd_b[k]-sd_src[k])
    return sd


def active_mask(mass):
    """Coefficients a domain activates, using the AGSA threshold."""
    return mass >= SPLINE_GATE_THRESH * mass.max(dim=-1, keepdim=True).values


def merge_agsa_routed(sd_src, sd_a, sd_b, mask_a, mask_b):
    """Per spline coefficient, the domain that activated it owns it; contested
    coefficients are averaged and unvisited ones stay at source. Other tensors
    use the uniform mean."""
    sd = merge_uniform(sd_src, sd_a, sd_b)
    only_a, only_b, both = (mask_a & ~mask_b), (mask_b & ~mask_a), (mask_a & mask_b)
    for k in diff_keys(sd_src, sd_a):
        if not k.endswith('spline_weight'):
            continue
        w = sd_src[k].clone()                       # (out, in, coeff)
        w[:, only_a] = sd_a[k][:, only_a]
        w[:, only_b] = sd_b[k][:, only_b]
        w[:, both]   = 0.5*sd_a[k][:, both] + 0.5*sd_b[k][:, both]
        sd[k] = w
    return sd


def subsample_loader(loader, n=EVAL_N):
    """Random n-flow evaluation loader (the full loader if it is smaller)."""
    xs, ys = loader.dataset.tensors
    if len(ys) <= n:
        return loader
    g = torch.Generator()
    g.manual_seed(SEED)
    idx = torch.randperm(len(ys), generator=g)[:n]
    return DataLoader(TensorDataset(xs[idx], ys[idx]),
                      batch_size=EVAL_BATCH, shuffle=False)


# ── Spline-Support Routing ────────────────────────────────────────────────────
def record_fingerprint(model, layer, loader, n_batches=SSR_FP_BATCHES):
    """Basis-activation mass of `layer` under `loader`'s traffic (no labels)."""
    # the gate registers a gradient hook, which needs requires_grad
    prev = [(p, p.requires_grad) for p in layer.parameters()]
    for p, _ in prev:
        p.requires_grad_(True)
    gate = SplineActivationGate(layer)
    model.eval()
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            model(x.to(device))
            if i + 1 >= n_batches:
                break
    mass = gate.mass.detach().cpu().clone()
    gate.remove()
    for p, flag in prev:
        p.requires_grad_(flag)
    return mass


def log_profile(mass):
    p = mass.clamp(min=0) + SSR_EPS
    return torch.log(p / p.sum(dim=-1, keepdim=True)).to(device)


class SplineSupportRouter:
    """Holds one spline overlay and one activation fingerprint per domain."""

    def __init__(self, model, names, overlays, mass_first, mass_last):
        self.model = model
        self.names = names
        self.overlays = overlays
        self.first = model.encoder.layers[0]
        self.last = model.encoder.layers[-1]
        self.logp_first = [log_profile(mass_first[n]) for n in names]
        self.logp_last = [log_profile(mass_last[n]) for n in names]
        src = overlays[names[0]]
        self.keys = sorted({k for n in names[1:] for k in diff_keys(src, overlays[n])})
        self.params = dict(model.named_parameters())

    @torch.no_grad()
    def apply_overlay(self, index):
        sd = self.overlays[self.names[index]]
        for k in self.keys:
            self.params[k].data.copy_(sd[k].to(device))

    @staticmethod
    def _score(layer, x, logps):
        b = layer.b_splines(x).abs()
        b = b / (b.sum(dim=-1, keepdim=True) + SSR_EPS)
        return torch.stack([(b * lp.unsqueeze(0)).sum(dim=(1, 2)) for lp in logps])

    @torch.no_grad()
    def flow_scores(self, x, mode='L0+L1'):
        """Per-flow log-likelihood of each fingerprint, (n_domains, batch)."""
        s = 0
        if 'L0' in mode:
            s = s + self._score(self.first, x, self.logp_first)
        if 'L1' in mode:
            s = s + self._score(self.last, self.first(x), self.logp_last)
        return s

    @torch.no_grad()
    def evaluate_per_flow(self, loader, mode):
        """Route every flow separately. Returns (F1, routed fraction per domain)."""
        self.model.eval()
        preds_all, labels_all, routes = [], [], []
        for x, y in loader:
            x = x.to(device)
            route = self.flow_scores(x, mode).argmax(dim=0)
            preds = torch.empty(len(x), dtype=torch.long)
            for i in range(len(self.names)):
                sel = (route == i)
                if not sel.any():
                    continue
                self.apply_overlay(i)
                preds[sel.cpu()] = self.model(x[sel])[0].argmax(1).cpu()
            preds_all.append(preds); labels_all.append(y); routes.append(route.cpu())
        routes = torch.cat(routes)
        f1 = f1_score(torch.cat(labels_all).numpy(), torch.cat(preds_all).numpy(),
                      zero_division=0)
        return f1, [(routes == i).float().mean().item() for i in range(len(self.names))]

    @torch.no_grad()
    def predict_window(self, x):
        """One routing decision for the whole window. Returns (domain index, preds)."""
        i = int(self.flow_scores(x).sum(dim=1).argmax())
        self.apply_overlay(i)
        return i, self.model(x)[0].argmax(1).cpu()

    @torch.no_grad()
    def evaluate_per_window(self, loader, true_index):
        """One decision per batch. Returns (F1, correct windows, windows)."""
        self.model.eval()
        preds_all, labels_all, hits = [], [], 0
        for x, y in loader:
            i, preds = self.predict_window(x.to(device))
            hits += (i == true_index)
            preds_all.append(preds); labels_all.append(y)
        f1 = f1_score(torch.cat(labels_all).numpy(), torch.cat(preds_all).numpy(),
                      zero_division=0)
        return f1, hits, len(preds_all)

    @torch.no_grad()
    def window_accuracy(self, loader, true_index):
        """Router accuracy for each window size in WINDOWS."""
        self.model.eval()
        s = torch.cat([self.flow_scores(x.to(device)).cpu() for x, _ in loader], dim=1)
        out = {}
        for w in WINDOWS:
            n = s.shape[1] // w
            sw = s[:, :n * w].reshape(s.shape[0], n, w).sum(-1)
            out[w] = (sw.argmax(0) == true_index).float().mean().item()
        return out


def run_switching_stream(router, loaders, src_name):
    """Concatenate the domains into one stream, route it window by window and
    save the routing / F1 trace as a figure."""
    xs, ys = [], []
    for loader in loaders:
        x, y = loader.dataset.tensors
        xs.append(x[:SWITCH_SEG_N]); ys.append(y[:SWITCH_SEG_N])
    xs, ys = torch.cat(xs), torch.cat(ys)
    trace, f1s = [], []
    router.model.eval()
    for b in range(len(ys) // SWITCH_WINDOW):
        sl = slice(b * SWITCH_WINDOW, (b + 1) * SWITCH_WINDOW)
        i, preds = router.predict_window(xs[sl].to(device))
        trace.append(i)
        f1s.append(f1_score(ys[sl].numpy(), preds.numpy(), zero_division=0))
    n_seg = len(trace) // len(loaders)
    for si, name in enumerate(router.names):
        seg = trace[si * n_seg:(si + 1) * n_seg]
        hits = [i == si for i in seg]
        delay = hits.index(True) if any(hits) else n_seg
        print(f'  segment {name:10s}: {sum(hits)/max(n_seg, 1):.1%} of windows '
              f'correctly routed | switch delay: {delay} window(s)')

    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True,
                           gridspec_kw={'height_ratios': [1, 2]})
    ax[0].step(range(len(trace)), trace, where='post', lw=1.5)
    ax[0].set_yticks(range(len(router.names)))
    ax[0].set_yticklabels(router.names)
    ax[0].set_ylabel('routed overlay')
    for si in range(1, len(loaders)):
        for a in ax:
            a.axvline(si * n_seg, color='k', ls='--', lw=1)
    ax[1].plot(range(len(f1s)), f1s, lw=1)
    ax[1].set_xlabel(f'window index ({SWITCH_WINDOW} flows/window)')
    ax[1].set_ylabel('window F1')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f'ssr_switch_{src_name}.pdf'), bbox_inches='tight')
    plt.close(fig)


# ── Joint-pool baseline ───────────────────────────────────────────────────────
def _pool_tensors(loader, n):
    xs, ys = loader.dataset.tensors
    if len(ys) <= n:
        return xs, ys
    xp, _, yp, _ = train_test_split(xs.numpy(), ys.numpy(), train_size=n,
                                    random_state=SEED, stratify=ys.numpy())
    return torch.as_tensor(xp), torch.as_tensor(yp)


def finetune_joint(model, params, x, y):
    """Full-batch supervised fine-tuning of `params` on the joint pool."""
    ids = {id(p) for p in params}
    for p in model.parameters():
        p.requires_grad = (id(p) in ids)
    opt = optim.Adam(params, lr=TTA_LR)
    crit = make_criterion(y.cpu(), device)
    model.train()
    for _ in range(JOINT_STEPS):
        opt.zero_grad()
        loss = crit(model(x)[0], y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()


# ── Experiment ────────────────────────────────────────────────────────────────
def run_consolidation(src_name):
    """Run every consolidation experiment for one source domain. Returns a dict
    of row lists: 'variants' (Table 6), 'ssr' (Table 7), 'interpolation' and
    'window_accuracy'."""
    targets = [d for d in DATASETS if d != src_name]
    domains = [src_name] + targets

    seed_everything(SEED)
    print('=' * 80)
    print(f'CONSOLIDATION | Arch: {ARCH.upper()} | Source: {src_name} | Targets: {targets}')
    print('=' * 80)

    X, y, feats = load_dataset(DATASETS[src_name], sample_n=SAMPLE_N)
    input_dim = X.shape[1]
    src_train, src_test, scaler = make_source_loaders(X, y)
    del X, y; gc.collect()
    model = run_phase1_pretraining(ARCH, src_name, input_dim, src_train, device,
                                   PRETRAIN_EPOCHS, LATENT_DIM)
    sd_src = snapshot(model)

    # One adapted copy per target, keeping the AGSA activation mass of each run
    adapted, mass_last, pools, streams = {}, {}, {}, {}
    for tgt in targets:
        seed_everything(SEED)
        X, y, _ = load_dataset(DATASETS[tgt], sample_n=SAMPLE_N, align_to=list(feats))
        pools[tgt], streams[tgt] = make_target_loaders(X, y, external_scaler=scaler)
        del X, y; gc.collect()
        model.load_state_dict(sd_src)
        evaluate(model, streams[tgt], device, desc=f'Zero-shot {tgt}')
        gate = SplineActivationGate(model.encoder.layers[-1])
        run_ctta(model, streams[tgt], pools[tgt], device,
                 spline_only=True, external_gates=[gate])
        adapted[tgt] = snapshot(model)
        mass_last[tgt] = gate.mass.detach().cpu().clone()
        gate.remove()
        evaluate(model, streams[tgt], device, desc=f'Adapted {tgt} (full stream)')

    eval_loaders = {src_name: src_test,
                    **{t: subsample_loader(streams[t]) for t in targets}}

    variants = []

    def add_variant(name, scores):
        variants.append({'Source': src_name, 'Variant': name,
                         **{f'F1 {d}': scores[d] for d in DATASETS},
                         'F1 mean': sum(scores.values()) / len(scores)})

    def score_all(name):
        return {d: evaluate(model, eval_loaders[d], device, desc=f'{name} | {d}')
                for d in domains}

    # Source <-> target interpolation
    interpolation = []
    for tgt in targets:
        for a in ALPHAS:
            model.load_state_dict(interpolate(sd_src, adapted[tgt], a))
            interpolation.append({
                'Source': src_name, 'Target': tgt, 'Alpha': a,
                'F1 source': evaluate(model, src_test, device, desc=f'alpha={a:.2f} {src_name}'),
                'F1 target': evaluate(model, eval_loaders[tgt], device, desc=f'alpha={a:.2f} {tgt}')})

    # Static merges
    ta, tb = targets
    sd_a, sd_b = adapted[ta], adapted[tb]
    for name, sd in {
        f'adapted to {ta} only': sd_a,
        f'adapted to {tb} only': sd_b,
        'uniform soup': merge_uniform(sd_src, sd_a, sd_b),
        'task arithmetic': merge_task_arithmetic(sd_src, sd_a, sd_b),
        'AGSA-routed (static)': merge_agsa_routed(
            sd_src, sd_a, sd_b, active_mask(mass_last[ta]), active_mask(mass_last[tb])),
    }.items():
        model.load_state_dict(sd)
        add_variant(name, score_all(name))

    # SSR
    model.load_state_dict(sd_src)
    first, last = model.encoder.layers[0], model.encoder.layers[-1]
    mass_first = {src_name: record_fingerprint(model, first, src_train)}
    for tgt in targets:
        mass_first[tgt] = record_fingerprint(model, first, streams[tgt])
    mass_last[src_name] = record_fingerprint(model, last, src_train)
    router = SplineSupportRouter(model, domains, {src_name: sd_src, **adapted},
                                 mass_first, mass_last)
    for mode in ['L0', 'L1', 'L0+L1']:
        scores = {}
        for i, d in enumerate(domains):
            scores[d], frac = router.evaluate_per_flow(eval_loaders[d], mode)
            print(f'[SSR per-flow {mode} | {d}] F1: {scores[d]:.4f} | '
                  f'routed correctly: {frac[i]:.1%}')
        add_variant(f'SSR per-flow ({mode})', scores)

    window_accuracy = []
    for i, d in enumerate(domains):
        acc = router.window_accuracy(eval_loaders[d], i)
        window_accuracy.append({'Source': src_name, 'Domain': d,
                                **{f'W={w}': a for w, a in acc.items()}})
        print(f'  {d:10s} ' + ' '.join(f'W={w}:{a:.1%}' for w, a in acc.items()))

    ssr_scores, hits, windows = {}, 0, 0
    for i, d in enumerate(domains):
        ssr_scores[d], h, n = router.evaluate_per_window(eval_loaders[d], i)
        hits += h; windows += n
        print(f'[SSR window | {d}] F1: {ssr_scores[d]:.4f} | router: {h}/{n} windows')
    add_variant('SSR window', ssr_scores)

    run_switching_stream(router, [src_test] + [streams[t] for t in targets], src_name)

    # Joint-pool baseline
    parts = [_pool_tensors(src_train, JOINT_POOL_PER_DOMAIN)] + \
            [_pool_tensors(pools[t], JOINT_POOL_PER_DOMAIN) for t in targets]
    x_joint = torch.cat([p[0] for p in parts]).to(device)
    y_joint = torch.cat([p[1] for p in parts]).to(device)
    joint_means = []
    for subset, params_of in [('selective', get_trainable_params),
                              ('all params', lambda m: list(m.parameters()))]:
        model.load_state_dict(sd_src)
        finetune_joint(model, params_of(model), x_joint, y_joint)
        add_variant(f'joint pool ({subset})', score_all(f'joint pool ({subset})'))
        joint_means.append(variants[-1]['F1 mean'])

    ssr = [{'Source': src_name, **{f'F1 {d}': ssr_scores[d] for d in DATASETS},
            'F1 mean': sum(ssr_scores.values()) / len(ssr_scores),
            'Joint pool F1 mean (best)': max(joint_means),
            'Router accuracy': hits / windows}]

    del model, router
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {'variants': variants, 'ssr': ssr, 'interpolation': interpolation,
            'window_accuracy': window_accuracy}
