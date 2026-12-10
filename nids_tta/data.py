"""Dataset download, feature engineering, schema alignment and loaders."""

import os

import kagglehub
import numpy as np
import polars as pl
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from .config import BATCH_SIZE, FEW_SHOT_RATIO, MIN_POOL_SIZE, SCALER_TYPE, SEED, TTA_BATCH_SIZE
from .scaling import FeatureScaler
from .seeding import seeded_generator


def engineer_features(df: pl.DataFrame) -> pl.DataFrame:
    """Derive flow-level features and drop identifier/label columns."""
    if 'FLOW_END_MILLISECONDS' in df.columns and 'FLOW_START_MILLISECONDS' in df.columns:
        df = df.with_columns(
            (pl.col('FLOW_END_MILLISECONDS') - pl.col('FLOW_START_MILLISECONDS'))
            .clip(lower_bound=0).alias('FLOW_DURATION')
        )
    else:
        df = df.with_columns(pl.lit(0).alias('FLOW_DURATION'))
    if 'IN_BYTES' in df.columns and 'IN_PKTS' in df.columns:
        df = df.with_columns(
            (pl.col('IN_BYTES') / (pl.col('IN_PKTS') + 1e-5)).alias('BYTES_PER_PKT')
        )
    log_cols = ['IN_BYTES', 'IN_PKTS', 'FLOW_DURATION', 'BYTES_PER_PKT',
                'SRC_TO_DST_IAT_MAX', 'DST_TO_SRC_IAT_MAX']
    existing = [c for c in log_cols if c in df.columns]
    if existing:
        df = df.with_columns([pl.col(c).clip(lower_bound=0).log1p() for c in existing])
    drop_cols = [
        'FLOW_START_MILLISECONDS', 'FLOW_END_MILLISECONDS',
        'IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'L4_SRC_PORT', 'L4_DST_PORT',
        'Label', 'Attack', 'label', 'attack', 'Date',
    ]
    df = df.drop([c for c in drop_cols if c in df.columns])
    numeric = [c for c, dt in zip(df.columns, df.dtypes) if dt.is_numeric()]
    dropped = [c for c in df.columns if c not in numeric]
    if dropped:
        print(f'   [engineer_features] Dropping non-numeric columns: {dropped}')
    return df.select(numeric)


def align_features(df: pl.DataFrame, reference_features: list) -> pl.DataFrame:
    """Reindex the target to the source feature schema (the scaler and model
    consume a bare NumPy matrix, so column order must match): shared columns are
    reordered, missing ones are zero-filled (with a warning), extras dropped."""
    missing = [c for c in reference_features if c not in df.columns]
    extra   = [c for c in df.columns if c not in reference_features]
    if missing:
        print(f'   [align_features] WARNING: target missing {len(missing)} source '
              f'features (zero-filled): {missing}')
        df = df.with_columns([pl.lit(0.0, dtype=pl.Float32).alias(c) for c in missing])
    if extra:
        print(f'   [align_features] Dropping {len(extra)} target-only features: {extra}')
    return df.select(reference_features)


def load_dataset(dataset_name: str, sample_n: int = None, align_to: list = None):
    """Download dataset and return (X, y, feature_names). Uses random sampling.

    All CSVs in the dataset are concatenated (vertical_relaxed handles dtype
    drift between files).
    """
    print(f'[Data] Loading {dataset_name} ...')
    try:
        path = kagglehub.dataset_download(dataset_name)
    except Exception as e:
        print(f'[Data] Colab cache failed ({type(e).__name__}); '
              f'retrying with direct Kaggle download ...')
        os.environ['DISABLE_COLAB_CACHE'] = 'true'
        path = kagglehub.dataset_download(dataset_name)
    csv_files = sorted(
        os.path.join(root, f)
        for root, _, files in os.walk(path)
        for f in files if f.endswith('.csv')
    )
    if not csv_files:
        raise FileNotFoundError(f'No CSV files found under {path}')
    frames = [pl.scan_csv(f) for f in csv_files]
    df = pl.concat(frames, how='vertical_relaxed').collect(engine='streaming')
    if sample_n and sample_n < df.height:
        df = df.sample(n=sample_n, seed=SEED)
    label_col = next((c for c in df.columns if c.lower() == 'label'), None)
    if label_col is None:
        print("   WARNING: no 'label' column found — y set to all zeros; "
              "F1 on this dataset is meaningless.")
        y = np.zeros(df.height, dtype=np.int64)
    else:
        y = df[label_col].to_numpy().astype(np.int64)
    df = engineer_features(df)
    if align_to is not None:
        df = align_features(df, align_to)
    feature_names = df.columns
    X = df.to_numpy().astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f'   -> Shape: {X.shape} | Attack rate: {np.mean(y):.2%}')
    return X, y, feature_names


def make_source_loaders(X, y):
    """
    Stratified 80/20 split. Scaler fitted on the training split only.
    Training loader contains all labelled samples (benign + attack).
    """
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    # Pluggable scaling strategy (SCALER_TYPE). FeatureScaler.transform
    # already returns float32 clipped to [-1, 1] in every mode.
    scaler = FeatureScaler(SCALER_TYPE).fit(X_tr)
    X_tr   = scaler.transform(X_tr)
    X_te   = scaler.transform(X_te)
    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    test_ds  = TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te))
    loader_tr = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                           generator=seeded_generator())
    loader_te = DataLoader(test_ds,  batch_size=TTA_BATCH_SIZE, shuffle=False)
    return loader_tr, loader_te, scaler


def make_target_loaders(X, y, external_scaler=None):
    """
    Split the target into a small labelled pool and an unlabelled-at-adaptation
    stream (labels kept for evaluation only).

    If external_scaler is given it is used (deployment-realistic — no target
    statistics assumed); otherwise a scaler is fitted on the pool only, which
    is the only data an analyst would have labelled/inspected.

    The pool represents a brief initial analyst review period at deployment.
    """
    pool_n = max(int(round(len(y) * FEW_SHOT_RATIO)), MIN_POOL_SIZE)
    X_pool, X_stream, y_pool, y_stream = train_test_split(
        X, y,
        train_size=pool_n,
        random_state=SEED,
        stratify=y,
    )
    if y_pool.sum() < 2:
        print(f'   WARNING: pool contains only {int(y_pool.sum())} attack '
              f'sample(s); supervised anchoring will be very weak.')

    # Pluggable scaling strategy (SCALER_TYPE) via FeatureScaler.
    scaler   = external_scaler if external_scaler is not None \
               else FeatureScaler(SCALER_TYPE).fit(X_pool)

    X_pool   = scaler.transform(X_pool)
    X_stream = scaler.transform(X_stream)

    pool_ds   = TensorDataset(torch.from_numpy(X_pool),   torch.from_numpy(y_pool))
    stream_ds = TensorDataset(torch.from_numpy(X_stream), torch.from_numpy(y_stream))

    pool_loader   = DataLoader(pool_ds, batch_size=BATCH_SIZE, shuffle=True,
                               generator=seeded_generator())
    stream_loader = DataLoader(stream_ds, batch_size=TTA_BATCH_SIZE, shuffle=False)

    print(f'   -> Pool: {len(y_pool)} samples '
          f'(attack rate: {np.mean(y_pool):.2%}) | '
          f'Stream: {len(y_stream)} '
          f'(attack rate: {np.mean(y_stream):.2%})')
    return pool_loader, stream_loader
