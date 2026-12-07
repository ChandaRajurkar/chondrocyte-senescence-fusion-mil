# Leakage-Controlled Multimodal Fusion and Cell-Level Attention for Quantifying Articular Chondrocyte Senescence

Code for the paper: cell segmentation and feature extraction, the eight models
(three classical, three deep baselines, SenesFuseNet and Attention-MIL), the
repeated grouped cross-validation, the statistics, and the figures.

## Contents

```
Dataset/README.md                       where to place the images (available on request)
run_all_seeds.sh                        full pipeline: segmentation, checks, 5 x 5-fold CV of all models, statistics
requirements.txt                        package versions used for the paper
results/                                summary tables of the paper's runs (see below)
senescence_classifier/
  common/config.py                      all paths, seeds and hyperparameters
  common/exclusions.py                  duplicate copies removed; CV groups of overlapping fields
  common/field_groups.csv               CV group of every image that shares cells with another image
  common/evaluation.py                  grouped, class-balanced k-fold splitter; metrics
  common/dataset.py                     data loaders (morphology vectors, images, cell bags)
  common/segmentation.py                the 14 shape and GLCM texture descriptors per cell
  segment_cells.py                      Cellpose cyto2 segmentation -> per-cell feature table
  classical/train_classical.py          linear SVM, RBF SVM, Random Forest
  deep/train_resnet18.py                ResNet-18 (ImageNet, layer4 and head fine-tuned)
  deep/train_efficientnet.py            EfficientNet-B0 (ImageNet, last block and head fine-tuned)
  deep/train_dinov2_probe.py            DINOv2-small, frozen, linear probe
  proposed/train_fusion.py              SenesFuseNet (class MorphoFusionNet; outputs in MorphoFusionNet/)
  proposed/train_mil.py                 Attention-MIL (cell bags, gated attention, field burden)
  aggregate_seeds.py                    Table I: pooled out-of-fold metrics, group-bootstrap intervals, comparisons
  burden_and_supplementary_stats.py     burden statistics, correlations, Supplementary Tables S4-S7
  generate_paper_figures.py             result figures
  generate_cellpose_qc_figure.py        Cellpose quality-control figure
```

## Installation

Python 3.12. Install PyTorch for your hardware first, then the rest:

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The DINOv2 weights (`facebook/dinov2-small`) and the ImageNet weights are downloaded
automatically on first use.

## Data

Place the images in `Dataset/control/` and `Dataset/senescence/` (see `Dataset/README.md`),
then check them:

```bash
python -m senescence_classifier.common.exclusions
```

Expected: `OK: 14 copies match their originals; 478 unique images remain in 161 CV groups`.

## Running

Everything, for all five repeats (seeds 42-46):

```bash
bash run_all_seeds.sh
```

One model for one repeat:

```bash
SENES_SEED=42 python -m senescence_classifier.proposed.train_fusion
```

Summary and statistics after all runs:

```bash
python -m senescence_classifier.aggregate_seeds
python -m senescence_classifier.burden_and_supplementary_stats
```

Figures (from the first repeat, seed 42):

```bash
python -m senescence_classifier.generate_paper_figures --figures 2 3 4 5 6 7 8 9 11
```

Outputs are written to `senescence_classifier/Outputs/`: `morphology/` (cell features),
`seed_<N>/` (per-model metrics, out-of-fold predictions, logs), `summary/` (tables),
`paper_figures/`.

## Evaluation protocol

- **Data:** 478 fields of view (82 control, 396 H2O2-treated) after removing 14 duplicate files.
- **Grouping:** images that show the same cells (overlapping fields, found by image
  registration) share a CV group; 161 groups. A group is never split between training and test.
- **Cross-validation:** grouped 5-fold CV with folds balanced for size and class mix
  (`BalancedStratifiedGroupKFold`), repeated with seeds 42, 43, 44, 45 and 46.
- **Early stopping:** on one of five grouped, stratified folds of the training data; the test
  fold is used only for scoring.
- **Metrics:** computed on the pooled out-of-fold predictions of each repeat and reported as
  mean ± SD over the five repeats; primary metric MCC.
- **Uncertainty:** 95% intervals from 5,000 bootstrap resamples of the 161 groups (seed 2026),
  averaged over the five repeats.

Hyperparameters are listed in Supplementary Table S1 and set in `common/config.py` and the
training scripts.

## Figure numbers

`generate_paper_figures.py` numbers its figures differently from the paper:

| Script figure | Paper figure |
|---|---|
| 2 | 6 (dataset characteristics) |
| 6 | 7 (benchmark comparison) |
| 7 | 8 (Random Forest feature importance) |
| 8 | 9 (t-SNE) |
| 9 | 10 (SenesFuseNet fold stability) |
| 3 | 11 (SenesFuseNet gating) |
| 4 | 12 (Attention-MIL burden and attention maps) |
| 5 | 13 (Attention-MIL statistics) |
| 11 | 3 (Cellpose quality control) |

Paper Figures 1, 2, 4 and 5 are schematic artwork. Script Figures 1 and 10 are draft
schematics and are not used in the paper.

## Results of the paper's runs

`results/` holds the summary tables from the runs reported in the paper (image models on an
NVIDIA H100 GPU, classical models on CPU): `pooled_metrics_mean_sd.csv`,
`pooled_metrics_per_seed.csv`, `group_bootstrap.csv`, `paired_comparisons.csv`, `summary.md`
and `supplementary_stats.json`. Deep-learning results can differ slightly on other hardware
or library versions.

## Citation

Please cite the paper and the archived code:

- Code: https://github.com/ChandaRajurkar/chondrocyte-senescence-fusion-mil
- Archived release v1.0.0: [doi:10.5281/zenodo.24931422](https://doi.org/10.5281/zenodo.24931422)

## License

MIT (see `LICENSE`).
