"""Experiment configuration. Values here are the ones used in the paper.

SPLINE_TRUE, SAMPLE_N, POOL_SIZE and OUT_DIR can be overridden from the run scripts
(they set NIDS_* environment variables before this module is imported)."""

import os

import torch


# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42

############################ TO CHANGE ACROSS RUNS #############################
SPLINE_TRUE     = os.environ.get('NIDS_SPLINE_TRUE', '1') == '1'   # --spline-true

# ── Data ──────────────────────────────────────────────────────────────────────
SAMPLE_N        = int(os.environ.get('NIDS_SAMPLE_N', 1_000_000))   # --sample-n
################################################################################
BATCH_SIZE      = 256
TTA_BATCH_SIZE  = 512        # larger batches = more stable gradient estimates

# ── Model ─────────────────────────────────────────────────────────────────────
LATENT_DIM      = 32

# ── Pre-training ──────────────────────────────────────────────────────────────
PRETRAIN_EPOCHS = 20
PRETRAIN_LR     = 1e-3
WEIGHT_DECAY    = 1e-4
RECON_W         = 0.5        # reconstruction regularises encoder for transfer

# ── CTTA ──────────────────────────────────────────────────────────────────────
FEW_SHOT_RATIO  = 0.0001     # fraction of target used as labelled pool
FEW_SHOT_MATCH_STEPS = False  # give the few-shot baseline the SAME number
                             # of optimizer steps as CTTA takes over the stream
                             # (False = 20 epochs). With matched steps, stream
                             # access is the ONLY difference.
AGSA_ABLATION   = True       # For KAN, rerun the headline CTTA mode with
                             # the spline gate OFF (same RNG/weights) and also
                             # record source-set F1 after adaptation — the two
                             # numbers that validate AGSA (no target cost +
                             # forgetting protection).
SCRATCH_BASELINE = True      # Also run few-shot and CTTA from a RANDOM
                             # init (no source pretraining) with the same
                             # objectives and step budget, training ALL
                             # parameters — layer-selective updates on a
                             # random frozen encoder would be meaningless, so
                             # full-capacity training is the strongest honest
                             # form of this baseline. Quantifies the value of
                             # source pretraining.
MIN_POOL_SIZE   = 100        # Hard floor so the pool never collapses
POOL_SIZE       = int(os.environ.get('NIDS_POOL_SIZE', 0))   # --pool-size
if POOL_SIZE:                # exact pool size instead of the ratio above
    FEW_SHOT_RATIO, MIN_POOL_SIZE = 0.0, POOL_SIZE
FEW_SHOT_W      = 1.0        # supervised CE weight during CTTA
TTA_LR          = 1e-2       # higher lr is fine — only norm params updated
TTA_STEPS       = 1
USE_ENTROPY     = True       # robust entropy objective (see
                             # stream_entropy_loss): confidence-filtered,
                             # confidence-weighted, and prior-anchored.
ENTROPY_W       = 1.0        # weight on the filtered entropy term
ENT_CONF_FRAC   = 0.4        # EATA-style reliability threshold: only samples
                             # with entropy < ENT_CONF_FRAC * ln(2) contribute
MARGINAL_W      = 1.0        # weight on KL(batch-mean prediction || pool
                             # prior) — anti-collapse anchor for imbalance
RECON_W_TTA     = 0.5        # reconstruction weight during CTTA
RECON_SOURCE    = 'stream'   # 'stream' = TTT-style self-supervision on the
                             # unlabelled stream, where the shift is. Options:
                             #   'stream' | 'pool' | 'both' | 'none'
RESTORE_PROB    = 0.01       # Stochastic restore (CoTTA) — after each
                             # update, each trainable weight snaps back to its
                             # source value with this probability. Bounds
                             # cumulative drift over long streams; the main
                             # defence against unsupervised collapse (the
                             # 'ent-only F1=0.01' failure). 0 disables.

# ── AGSA: Activation-Gated Spline Adaptation (NOVELTY, KAN-only) ──────────────
# KAN spline coefficients are LOCAL: each B-spline basis governs one region of
# an input's range. Coefficients of regions the target stream never visits get
# near-zero (pure-noise) gradients — but Adam's per-parameter normalisation
# amplifies them into full-size updates, silently corrupting the learned
# function exactly where the target provides no evidence. AGSA tracks which
# basis functions target data actually activates (EMA over stream + pool
# forwards) and hard-masks gradients for dormant coefficients: adaptation is
# confined to regions the target exercises, source knowledge elsewhere is
# structurally frozen. Architecture-intrinsic retention — no penalty term, no
# extra loss, no effect on visited-region fitting.
USE_SPLINE_GATE   = True
SPLINE_GATE_EMA   = 0.99     # EMA horizon for basis-activation mass
SPLINE_GATE_THRESH = 0.05    # coefficient is 'active' if its EMA mass exceeds
                             # this fraction of the max mass on that input dim
EWC_LAMBDA      = 0.0        # KAN_Retention (EWC) penalty weight in the CTTA
                             # loss. Set > 0 (e.g. 100.0) to apply retention.

# ── Loss (class imbalance) ────────────────────────────────────────────────────
# 'ce'          : plain CrossEntropy
# 'weighted_ce' : CrossEntropy with inverse-frequency class weights, computed
#                 from whatever labelled data trains each phase (source train
#                 split for pretraining, labelled pool for CTTA / few-shot)
# 'focal'       : Focal loss (Lin et al. 2017) with per-class alpha from the
#                 same inverse-frequency weights + focusing parameter gamma
LOSS_TYPE        = 'weighted_ce'
FOCAL_GAMMA      = 2.0
MAX_CLASS_WEIGHT = 20.0      # cap — a 100-sample pool with ~3 attacks would
                             # otherwise produce weights >16 and destabilise
                             # CTTA's already-high learning rate

# ── Scaling (transfer-friendly scaling) ───────────────────────────────────────
# 'minmax'   : MinMaxScaler(-1, 1) + clip
# 'robust'   : median/IQR scaling; ±ROBUST_CLIP scaled units map to ±1, clip
# 'quantile' : rank-based QuantileTransformer -> uniform [-1, 1]. Immune to
#              heavy tails, and out-of-distribution target values saturate
#              gracefully at the grid boundary instead of a whole feature
#              collapsing when the source min/max doesn't cover target range
SCALER_TYPE = 'quantile'
ROBUST_CLIP = 4.0            # only used when SCALER_TYPE == 'robust'

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ── Datasets (Kaggle handles) ─────────────────────────────────────────────────
DATASETS = {
    'CICIDS2018': 'seyhed/nf-cicids2018-v3',
    'ToN-IoT': 'seyhed/nf-ton-iot-v3',
    'UNSW-NB15': 'seyhed/nf-unsw-nb15-v3'
}

# ── Outputs ───────────────────────────────────────────────────────────────────
OUT_DIR = os.environ.get('NIDS_OUT_DIR',
                         os.path.join('results', ('spline_only' if SPLINE_TRUE else 'full')
                                      + (f'_pool{POOL_SIZE}' if POOL_SIZE else '')))
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
