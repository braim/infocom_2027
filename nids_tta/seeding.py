"""Seeding helpers."""

import random

import numpy as np
import torch

from .config import SEED


def seed_everything(seed: int = SEED):
    """Seed every RNG; re-invoked before each experiment config so every
    (arch, source) run starts from an identical RNG state."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seeded_generator(seed: int = SEED) -> torch.Generator:
    """Dedicated seeded generator for shuffling DataLoaders (reproducibility)."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g
