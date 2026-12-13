"""Reproduce Tables 1-5 and the KAN figures.

Each (architecture, source) config is re-seeded independently, so configs can be
run separately (e.g. on different GPUs) and give the same numbers as one full
run. Every finished config is saved to its own CSV; the merged tables are
rebuilt from all saved configs at the end of each invocation.

Examples:
    python run_grid.py                                   # everything
    python run_grid.py --arch kan --source CICIDS2018    # one config
    python run_grid.py --skip-existing                   # resume after a crash
    python run_grid.py --pool-size 50                    # 50-flow rows of Table 3
"""
import argparse
import os

ARCHS = ['kan', 'cnn', 'tab']
SOURCES = ['CICIDS2018', 'ToN-IoT', 'UNSW-NB15']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arch', nargs='+', choices=ARCHS, default=ARCHS)
    p.add_argument('--source', nargs='+', choices=SOURCES, default=SOURCES)
    p.add_argument('--spline-true', type=int, choices=[0, 1], default=1,
                   help='1 = spline-only CTTA is the headline mode (paper default)')
    p.add_argument('--sample-n', type=int, default=None,
                   help='rows sampled per dataset (default: config value, 1,000,000)')
    p.add_argument('--pool-size', type=int, default=None,
                   help='labelled target flows (default: 100); outputs go to a separate folder')
    p.add_argument('--out-dir', default=None,
                   help='default: results/spline_only or results/full, plus _pool<N> with --pool-size')
    p.add_argument('--skip-existing', action='store_true',
                   help='skip configs whose CSV already exists')
    return p.parse_args()


def main():
    args = parse_args()
    # Figures are saved as PDFs; a non-interactive backend keeps plt.show() from
    # opening windows and blocking (e.g. on macOS).
    os.environ.setdefault('MPLBACKEND', 'Agg')
    # config.py reads these at import time, so set them before importing the package
    os.environ['NIDS_SPLINE_TRUE'] = str(args.spline_true)
    if args.sample_n is not None:
        os.environ['NIDS_SAMPLE_N'] = str(args.sample_n)
    if args.pool_size is not None:
        os.environ['NIDS_POOL_SIZE'] = str(args.pool_size)
    if args.out_dir is not None:
        os.environ['NIDS_OUT_DIR'] = args.out_dir

    import pandas as pd
    from nids_tta.config import OUT_DIR, SEED, device, LOSS_TYPE, SCALER_TYPE, SAMPLE_N
    from nids_tta.grid import run_source

    print(f'[System] Seed={SEED} | Device={device} | Loss={LOSS_TYPE} | '
          f'Scaler={SCALER_TYPE} | SAMPLE_N={SAMPLE_N} | Out={OUT_DIR}')

    cfg_dir = os.path.join(OUT_DIR, 'grid')
    abl_dir = os.path.join(OUT_DIR, 'ablation')
    os.makedirs(cfg_dir, exist_ok=True)
    os.makedirs(abl_dir, exist_ok=True)

    def tag(arch, src):
        return f'{arch}_{src}'

    for arch in ARCHS:
        if arch not in args.arch:
            continue
        for src in SOURCES:
            if src not in args.source:
                continue
            res_csv = os.path.join(cfg_dir, tag(arch, src) + '.csv')
            if args.skip_existing and os.path.exists(res_csv):
                print(f'[skip] {arch} / {src} (already in {res_csv})')
                continue
            rows, abl_rows = run_source(arch, src)
            if abl_rows:
                pd.DataFrame(abl_rows).to_csv(
                    os.path.join(abl_dir, tag(arch, src) + '.csv'), index=False)
            # written last: its presence marks the config as complete
            pd.DataFrame(rows).to_csv(res_csv, index=False)

    # Rebuild merged tables from every saved config, in canonical order
    def merge(folder):
        parts = [os.path.join(folder, tag(a, s) + '.csv') for a in ARCHS for s in SOURCES]
        parts = [p for p in parts if os.path.exists(p)]
        return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True) if parts else None

    results_df = merge(cfg_dir)
    if results_df is not None:
        results_df.to_csv(os.path.join(OUT_DIR, 'grid_results.csv'), index=False)
        print(results_df.to_string())
    ablation_df = merge(abl_dir)
    if ablation_df is not None:
        ablation_df = ablation_df.reindex(columns=['Architecture', 'Source', 'Target',
                                                   'Table', 'Config', 'F1', 'F1 final'])
        ablation_df.to_csv(os.path.join(OUT_DIR, 'ablation_results.csv'), index=False)
        print(ablation_df.to_string())


if __name__ == '__main__':
    main()
