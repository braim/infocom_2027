"""CTTA building blocks: loader re-seeding, stochastic restore, AGSA gate."""

import torch

from .config import RESTORE_PROB, SEED, SPLINE_GATE_EMA, SPLINE_GATE_THRESH


def reset_loader_generator(loader, seed: int = SEED):
    """
    Shuffling DataLoaders carry their own torch.Generator, which
    torch.get_rng_state()/set_rng_state() do not cover. Re-seeding the loader's
    generator at the start of each comparable run makes every run see the
    identical shuffle sequence, independent of what ran before it.
    """
    g = getattr(loader, 'generator', None)
    if g is not None:
        g.manual_seed(seed)


def reseed_loader(loader, seed: int = SEED):
    """Re-seed a loader's private shuffle generator (not reset by
    torch.set_rng_state) so each adaptation run consumes an identical shuffle
    sequence."""
    gen = getattr(loader, 'generator', None)
    if gen is not None:
        gen.manual_seed(seed)


class StochasticRestore:
    """
    CoTTA-style stochastic restore (Wang et al. 2022). After each
    optimizer step, every element of every trainable tensor is reset to its
    source (post-pretrain) value with probability RESTORE_PROB.

    Why: over a ~1M-sample stream (~2000 updates) small per-step errors
    compound — the dominant failure of unsupervised objectives (the entropy-
    only 'F1 = 0.01' collapse), and a latent risk even for anchored CTTA.
    Stochastic restore makes total drift mean-reverting toward the source
    weights without freezing anything, and unlike a hard periodic reset it
    never discards adaptation wholesale. Applied identically to every config
    (headline run + all ablation rows) so comparability is preserved.
    """
    def __init__(self, params, prob: float = RESTORE_PROB):
        self.prob   = float(prob)
        self.params = list(params)
        self.source = [p.data.clone() for p in self.params]

    @torch.no_grad()
    def __call__(self):
        if self.prob <= 0:
            return
        for p, s in zip(self.params, self.source):
            mask = torch.rand_like(p) < self.prob
            p.data[mask] = s[mask]


class SplineActivationGate:
    """
    NOVELTY — Activation-Gated Spline Adaptation (AGSA). KAN-specific TTA.

    Mechanism:
      * a forward pre-hook on a KANLinear layer captures its input on every
        forward pass — including the label-free predict pass, so the
        activation statistics come for free, with zero extra compute;
      * the layer's own b_splines() gives per-(input-dim, coefficient) basis
        activation; an EMA accumulates this 'visitation mass' over the stream;
      * a gradient hook on spline_weight zero-masks coefficients whose mass is
        below SPLINE_GATE_THRESH of the per-dim maximum.

    Why it can't hurt visited regions: for active coefficients the gradient is
    passed through unchanged. Why it protects the rest: dormant coefficients
    receive only basis-tail noise, which Adam would renormalise into full-size
    updates — the gate cuts that path entirely, so the function outside the
    target's support stays exactly at its source shape (retention by
    architecture rather than by penalty; complements or replaces EWC).

    Warm-up: until the first mass estimate exists, gradients pass ungated.
    Call remove() when done; coverage() reports the adapted fraction and
    mask() can be visualised as an adapted-vs-frozen heatmap per input dim.
    """
    def __init__(self, layer, ema: float = SPLINE_GATE_EMA,
                 thresh: float = SPLINE_GATE_THRESH):
        if not (hasattr(layer, 'b_splines') and hasattr(layer, 'spline_weight')):
            raise ValueError('SplineActivationGate needs an efficient-kan '
                             'KANLinear-style layer (b_splines + spline_weight).')
        self.layer  = layer
        self.ema    = float(ema)
        self.thresh = float(thresh)
        self.mass   = None      # (in_features, n_coeff) EMA of |basis|
        # NOVELTY (cumulative AGSA): coefficients owned by previously-adapted
        # domains. None until freeze_current() is called; once set, these
        # coefficients receive zero gradient in all later stages, partitioning
        # the spline support across a domain sequence.
        self.protected = None
        # capture switch: external (cumulative) gates stay attached across a
        # whole domain sequence, including evaluation passes on OTHER domains;
        # capture is enabled only while the current adaptation stage runs so
        # the mass reflects the current domain, not the evaluation traffic.
        self.capture = True
        self._h_in   = layer.register_forward_pre_hook(self._capture)
        self._h_grad = layer.spline_weight.register_hook(self._gate)

    def _capture(self, module, inputs):
        if not self.capture:
            return
        x = inputs[0]
        if x.dim() != 2:                      # defensive: expect (batch, in)
            return
        with torch.no_grad():
            b = module.b_splines(x.detach()).abs().mean(dim=0)  # (in, n_coeff)
            self.mass = b if self.mass is None \
                        else self.ema * self.mass + (1.0 - self.ema) * b

    def mask(self):
        if self.mass is None:
            return None
        ref = self.mass.max(dim=-1, keepdim=True).values.clamp_min(1e-12)
        return (self.mass > self.thresh * ref).to(self.layer.spline_weight.dtype)

    def _gate(self, grad):
        m = self.mask()
        allow = m                              # activation-localised updates
        if self.protected is not None:
            # NOVELTY (cumulative AGSA): zero gradient on coefficients owned
            # by earlier domains in the sequence, regardless of whether the
            # current domain also activates them.
            keep = (~self.protected).to(grad.dtype)
            allow = keep if allow is None else allow * keep
        if allow is None:
            return grad                        # warm-up: ungated
        # spline_weight: (out, in, n_coeff); allow: (in, n_coeff) — broadcast
        return grad * allow.unsqueeze(0)

    def freeze_current(self) -> float:
        """
        NOVELTY (cumulative AGSA): call at the END of a domain's adaptation
        stage. Folds the current domain's activation mask into the protected
        set (union) and resets the mass EMA so the next stage measures the
        next domain's activations from scratch. Returns the protected
        fraction — the share of spline coefficients now owned by past domains.

        NOTE: exact freezing of protected coefficients requires a FRESH
        optimizer for the next stage — a reused Adam would keep moving them
        via leftover momentum despite zero gradients (the same per-parameter
        pathology AGSA targets). run_ctta constructs a new optimizer on every
        call, so the sequential protocol satisfies this by construction.
        """
        m = self.mask()
        if m is not None:
            mb = m.bool()
            self.protected = mb if self.protected is None else (self.protected | mb)
        self.mass = None
        return 0.0 if self.protected is None else float(self.protected.float().mean())

    def coverage(self) -> float:
        m = self.mask()
        return float('nan') if m is None else float(m.mean())

    def remove(self):
        self._h_in.remove()
        self._h_grad.remove()
