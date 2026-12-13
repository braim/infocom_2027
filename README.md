# SPLINTER — Reproduction Code

This repository contains the code to reproduce all tables and figures in the paper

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

| Paper result | Command | Output (in `results/spline_only/`) |
|---|---|---|
| Main results table | `python run_grid.py` | `grid_results.csv` |
| Ablation tables (Tables 3 and 4) | `python run_grid.py` (same run) | `ablation_results.csv` |
| Figures: logit separation, spline activations, adaptation trajectories | `python run_grid.py` (same run) | `figures/*.pdf` |
| Sequential CTTA | `python run_sequential.py` | `sequential_results.csv` |

<!-- TODO: replace "Main results table" etc. with the paper's table/figure numbers -->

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
run_grid.py            main results, ablation tables, figures
run_sequential.py      sequential CTTA results
colab_reproduce.ipynb  Colab front end for the two scripts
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
  ablation.py          Type B ablation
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
