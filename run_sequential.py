"""Reproduce the sequential (truly continual) CTTA results.

Each sequence is re-seeded independently and saved to its own CSV; the merged
table is rebuilt from all saved sequences at the end of each invocation.

Examples:
    python run_sequential.py                        # both sequences
    python run_sequential.py --source UNSW-NB15     # only the sequence starting at UNSW-NB15
"""
import argparse
import os


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arch', nargs='+', default=None,
                   help="default: SEQ_ARCHS in nids_tta/sequential.py (['kan'])")
    p.add_argument('--source', nargs='+', default=None,
                   help='only run sequences that start at these sources')
    p.add_argument('--spline-true', type=int, choices=[0, 1], default=1)
    p.add_argument('--sample-n', type=int, default=None)
    p.add_argument('--out-dir', default=None)
    p.add_argument('--skip-existing', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ['NIDS_SPLINE_TRUE'] = str(args.spline_true)
    if args.sample_n is not None:
        os.environ['NIDS_SAMPLE_N'] = str(args.sample_n)
    if args.out_dir is not None:
        os.environ['NIDS_OUT_DIR'] = args.out_dir

    import pandas as pd
    from nids_tta.config import OUT_DIR, SEED, device, SAMPLE_N
    from nids_tta.sequential import SEQ_ARCHS, SEQUENCES, run_sequence

    print(f'[System] Seed={SEED} | Device={device} | SAMPLE_N={SAMPLE_N} | Out={OUT_DIR}')
    archs = args.arch or SEQ_ARCHS
    seq_dir = os.path.join(OUT_DIR, 'sequential')
    os.makedirs(seq_dir, exist_ok=True)

    def path(arch, seq):
        return os.path.join(seq_dir, f"{arch}_{'__'.join(seq)}.csv")

    for arch in archs:
        for seq in SEQUENCES:
            if args.source and seq[0] not in args.source:
                continue
            out = path(arch, seq)
            if args.skip_existing and os.path.exists(out):
                print(f'[skip] {arch} / {" -> ".join(seq)}')
                continue
            pd.DataFrame(run_sequence(arch, seq)).to_csv(out, index=False)

    parts = [path(a, s) for a in archs for s in SEQUENCES if os.path.exists(path(a, s))]
    if parts:
        seq_df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        seq_df.to_csv(os.path.join(OUT_DIR, 'sequential_results.csv'), index=False)
        print(seq_df.to_string())


if __name__ == '__main__':
    main()
