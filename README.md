# SPLINTER — Reproduction Code

This repository contains the reproduction code for the paper

> **SPLINTER: SPLINe TransfER for Auditable Cross-Network Intrusion Detection**  
> Seyyed Hedayati, Marius Portmann, Mahsa Baktashmotlagh, Siamak Layeghy  
> The University of Queensland, Australia  
> IEEE INFOCOM 2027

<!-- TODO: paper link -->

## Setup

Python 3.10+ and a CUDA GPU are recommended. The paper's results were produced on Google Colab with an NVIDIA A100.

```bash
git clone <this-repo-url>
cd infocom_2027
pip install -r requirements.txt
```

The three NetFlow v3 datasets (NF-CICIDS2018-v3, NF-ToN-IoT-v3, NF-UNSW-NB15-v3) are downloaded automatically from Kaggle with `kagglehub` on first use. If Kaggle asks for credentials, run `kagglehub.login()` once or set `KAGGLE_USERNAME` and `KAGGLE_KEY`.

To run in Colab instead, open [`colab_reproduce.ipynb`](colab_reproduce.ipynb).

## Reproducing the results

```bash
python run_grid.py                  # Tables 1, 2, 4, 5, the 100-flow rows of Table 3, KAN figures
python run_grid.py --pool-size 50   # the 50-flow rows of Table 3
python run_consolidation.py         # Tables 6 and 7
```

Outputs go to `results/spline_only/`, except the `--pool-size 50` run, which uses `results/spline_only_pool50/`. Paths are relative to the folder you run from; use `--out-dir` to change them.

| Paper | File | Columns / rows |
|---|---|---|
| Table 1 (datasets, in-domain F1) | `grid_results.csv` | `Src F1 pre`. Attack rates are printed in the log when each dataset loads |
| Table 2 (cross-network adaptation) | `grid_results.csv` | Src: `Src F1 pre`; ZS: `Zero-Shot F1`; TTA: `CTTA F1 final (full)`; Acc: `CTTA Acc final (full)` |
| Table 3 (label budget) | `grid_results.csv` of each run | Pool-only: `Few-Shot F1 (full)`; TTA: `CTTA F1 final (full)` |
| Table 4 (trainable subset) | `grid_results.csv` | Norm + cls. + last layer: `CTTA F1 final (full)`; last layer: `CTTA F1 final (spline)` |
| Table 5 (loss terms) | `ablation_results.csv` | `F1 final`, rows with `Table` = `loss-terms` |
| Table 6 (weight-space consolidation) | `consolidation_results.csv` | Rows with `Source` = `CICIDS2018`. "SSR, per-flow routing" is `SSR per-flow (L0+L1)` |
| Table 7 (Window-SSR) | `ssr_results.csv` | One row per source |
| Figures: logit separation, spline activations, adaptation trajectories | `figures/*.pdf` | From `run_grid.py` |

Tables 3, 4 and 5 report the mean over the six source→target pairs. The paper's MLP-AE is `cnn` in the code and TabTr. is `tab`. In the CSVs, `(spline)` means "last encoder layer only": the spline coefficients for the KAN, the whole last layer for the other two.

`run_consolidation.py` also saves source/target weight interpolation (`interpolation_results.csv`), router accuracy by window size (`ssr_window_accuracy.csv`) and a domain-switching stream plot (`figures/ssr_switch_*.pdf`). `run_sequential.py` runs an additional experiment that is not in the paper's tables: adapting to two domains in sequence without a reset (`sequential_results.csv`).

`run_grid.py` runs 3 architectures (KAN, CNN, TabTransformer) × 3 source datasets, each adapted to the other two datasets. Every (architecture, source) config is re-seeded independently, so you can run configs separately and get the same numbers as a full run:

```bash
python run_grid.py --arch kan --source CICIDS2018
```

Each finished config is saved under `results/spline_only/grid/`, and the merged tables are rebuilt at the end of every invocation. If a long run is interrupted, resume with:

```bash
python run_grid.py --skip-existing
```

`--spline-true 0` makes full-layer CTTA the headline mode instead of spline-only (outputs go to `results/full/`). All other hyperparameters are in [`nids_tta/config.py`](nids_tta/config.py) and are set to the values used in the paper.

The LaTeX snippets for each figure are printed to stdout as the figures are generated.

## Reproducibility notes

- All random number generators are seeded (`SEED = 42`), cuDNN is set to deterministic mode, and DataLoader shuffling uses dedicated seeded generators.
- `efficient-kan` is pinned to a fixed commit in `requirements.txt`.
- GPU floating-point results can still differ slightly across GPU models, CUDA versions and library versions, so expect small differences in the last digits on other hardware.

## Repository layout

```
run_grid.py            Tables 1-5 and KAN figures
run_consolidation.py   Tables 6 and 7
run_sequential.py      sequential CTTA (additional experiment)
colab_reproduce.ipynb  Colab front end for the scripts
nids_tta/
  config.py            all hyperparameters
  data.py              dataset download, feature engineering, loaders
  scaling.py           FeatureScaler
  models.py            KAN / CNN / TabTransformer autoencoder-classifiers
  losses.py            imbalance-aware criteria, robust entropy objective
  adaptation.py        stochastic restore, AGSA spline gate, loader re-seeding
  retention.py         KAN EWC retention
  training.py          source pre-training, evaluation, zero-shot baseline
  ctta.py              run_ctta (few-shot layer-selective CTTA)
  baselines.py         few-shot baseline
  ablation.py          trainable-subset and loss-term ablations
  consolidation.py     weight merging, SSR, joint-pool baseline
  viz.py               figures
  grid.py              one (architecture, source) config of the grid
  sequential.py        sequential CTTA
```

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{splinter2027,
  title     = {{SPLINTER}: {SPLINe} {TransfER} for Auditable Cross-Network Intrusion Detection},
  author    = {Hedayati, Seyyed and Portmann, Marius and Baktashmotlagh, Mahsa and Layeghy, Siamak},
  booktitle = {IEEE INFOCOM 2027 - IEEE Conference on Computer Communications},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE).
