"""Reproduce the consolidation results: static merges, SSR and the joint-pool
baseline (Tables 6 and 7).

Each source is re-seeded independently and saved to its own CSVs; the merged
tables are rebuilt from all saved sources at the end of each invocation.

Examples:
    python run_consolidation.py                        # all three sources
    python run_consolidation.py --source CICIDS2018    # Table 6 and the first row of Table 7
"""
import argparse
import os

SOURCES = ['CICIDS2018', 'ToN-IoT', 'UNSW-NB15']
OUTPUTS = {'variants': 'consolidation_results.csv',
           'ssr': 'ssr_results.csv',
           'interpolation': 'interpolation_results.csv',
           'window_accuracy': 'ssr_window_accuracy.csv'}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', nargs='+', choices=SOURCES, default=SOURCES)
    p.add_argument('--sample-n', type=int, default=None,
                   help='rows sampled per dataset (default: config value, 1,000,000)')
    p.add_argument('--out-dir', default=None, help='default: results/spline_only')
    p.add_argument('--skip-existing', action='store_true',
                   help='skip sources whose CSVs already exist')
    return p.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault('MPLBACKEND', 'Agg')
    if args.sample_n is not None:
        os.environ['NIDS_SAMPLE_N'] = str(args.sample_n)
    if args.out_dir is not None:
        os.environ['NIDS_OUT_DIR'] = args.out_dir

    import pandas as pd
    from nids_tta.config import OUT_DIR, SAMPLE_N, SEED, device
    from nids_tta.consolidation import run_consolidation

    print(f'[System] Seed={SEED} | Device={device} | SAMPLE_N={SAMPLE_N} | Out={OUT_DIR}')
    out = os.path.join(OUT_DIR, 'consolidation')
    os.makedirs(out, exist_ok=True)

    def path(src, key):
        return os.path.join(out, f'{src}_{key}.csv')

    for src in SOURCES:
        if src not in args.source:
            continue
        if args.skip_existing and all(os.path.exists(path(src, k)) for k in OUTPUTS):
            print(f'[skip] {src}')
            continue
        for key, rows in run_consolidation(src).items():
            pd.DataFrame(rows).to_csv(path(src, key), index=False)

    for key, name in OUTPUTS.items():
        parts = [path(s, key) for s in SOURCES if os.path.exists(path(s, key))]
        if parts:
            df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
            df.to_csv(os.path.join(OUT_DIR, name), index=False)
            print(f'\n{name}\n{df.to_string()}')


if __name__ == '__main__':
    main()
