"""Transfer-friendly feature scaling (FeatureScaler)."""

import numpy as np
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, RobustScaler

from .config import ROBUST_CLIP, SCALER_TYPE, SEED


class FeatureScaler:
    """
    Pluggable scaling strategy with a scikit-learn style fit/transform
    interface. Every mode guarantees float32 output in [-1, 1], which
    the KAN grid_range=[-1, 1] requires.

    'minmax'   — MinMax to [-1,1], then clip.
    'robust'   — (x - median) / IQR per feature; ±ROBUST_CLIP scaled units map
                 to ±1 and everything beyond clips. Outliers no longer define
                 the range, so the bulk of the data keeps its resolution.
    'quantile' — rank-based map to uniform [0,1] rescaled to [-1,1]. Fully
                 immune to heavy tails; out-of-range target values saturate at
                 the boundary instead of compressing the whole feature. This is
                 the transfer-friendliest option: when the source scaler is
                 reused on a shifted target, minmax can push a large share of a
                 feature onto the clip boundary, while quantile degrades softly.
    """
    def __init__(self, kind: str = SCALER_TYPE):
        if kind not in ('minmax', 'robust', 'quantile'):
            raise ValueError(f"Unknown SCALER_TYPE={kind!r}. "
                             f"Choose 'minmax', 'robust', or 'quantile'")
        self.kind = kind
        self._sk = None

    def fit(self, X):
        if self.kind == 'minmax':
            self._sk = MinMaxScaler(feature_range=(-1, 1)).fit(X)
        elif self.kind == 'robust':
            self._sk = RobustScaler(quantile_range=(5.0, 95.0)).fit(X)
        else:  # quantile
            self._sk = QuantileTransformer(
                output_distribution='uniform',
                n_quantiles=min(1000, len(X)),   # n_quantiles must be <= n_samples
                subsample=1_000_000,
                random_state=SEED,
            ).fit(X)
        return self

    def transform(self, X):
        if self._sk is None:
            raise RuntimeError('FeatureScaler.transform called before fit')
        Z = self._sk.transform(X)
        if self.kind == 'robust':
            Z = Z / ROBUST_CLIP                  # ±ROBUST_CLIP IQR-units -> ±1
        elif self.kind == 'quantile':
            Z = Z * 2.0 - 1.0                    # [0,1] -> [-1,1]
        return np.clip(Z, -1, 1).astype(np.float32)
