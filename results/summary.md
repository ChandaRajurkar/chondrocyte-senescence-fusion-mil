# Repeated cross-validation summary

Seeds found: [42, 43, 44, 45, 46]
Images: 478

## Integrity

- Every OOF file has the complete, identical image set.

## Pooled out-of-fold metrics, mean ± SD across seeds (primary)

| Model | MCC | Balanced acc. | ROC-AUC | PR-AUC | Specificity | Sensitivity | Per-fold MCC |
|---|---|---|---|---|---|---|---|
| SVM-Linear | 0.517 ± 0.012 | 0.803 ± 0.011 | 0.897 ± 0.009 | 0.976 ± 0.003 | 0.768 ± 0.031 | 0.838 ± 0.012 | 0.530 ± 0.184 (n=25) |
| SVM-RBF | 0.497 ± 0.010 | 0.802 ± 0.006 | 0.887 ± 0.006 | 0.970 ± 0.002 | 0.798 ± 0.016 | 0.806 ± 0.010 | 0.565 ± 0.220 (n=25) |
| Random Forest | 0.618 ± 0.049 | 0.759 ± 0.014 | 0.925 ± 0.014 | 0.981 ± 0.004 | 0.541 ± 0.020 | 0.976 ± 0.013 | 0.607 ± 0.225 (n=25) |
| ResNet-18 | 0.790 ± 0.070 | 0.906 ± 0.019 | 0.950 ± 0.030 | 0.984 ± 0.013 | 0.859 ± 0.014 | 0.953 ± 0.029 | 0.805 ± 0.173 (n=25) |
| EfficientNet-B0 | 0.592 ± 0.105 | 0.840 ± 0.045 | 0.894 ± 0.038 | 0.969 ± 0.012 | 0.820 ± 0.042 | 0.860 ± 0.052 | 0.606 ± 0.259 (n=25) |
| DINOv2 probe | 0.733 ± 0.037 | 0.849 ± 0.014 | 0.933 ± 0.016 | 0.981 ± 0.006 | 0.732 ± 0.024 | 0.967 ± 0.011 | 0.728 ± 0.188 (n=25) |
| SenesFuseNet | 0.737 ± 0.033 | 0.872 ± 0.014 | 0.940 ± 0.023 | 0.982 ± 0.013 | 0.793 ± 0.031 | 0.951 ± 0.015 | 0.736 ± 0.163 (n=25) |
| Attention-MIL | 0.543 ± 0.154 | 0.748 ± 0.062 | 0.845 ± 0.052 | 0.957 ± 0.016 | 0.566 ± 0.096 | 0.931 ± 0.074 | 0.545 ± 0.280 (n=25) |

## Pooled MCC per seed

| Model | seed 42 | seed 43 | seed 44 | seed 45 | seed 46 |
|---|---|---|---|---|---|
| SVM-Linear | 0.537 | 0.510 | 0.510 | 0.509 | 0.521 |
| SVM-RBF | 0.500 | 0.494 | 0.509 | 0.481 | 0.503 |
| Random Forest | 0.635 | 0.541 | 0.662 | 0.601 | 0.651 |
| ResNet-18 | 0.697 | 0.825 | 0.742 | 0.815 | 0.873 |
| EfficientNet-B0 | 0.520 | 0.454 | 0.617 | 0.652 | 0.716 |
| DINOv2 probe | 0.673 | 0.724 | 0.759 | 0.762 | 0.748 |
| SenesFuseNet | 0.704 | 0.786 | 0.724 | 0.718 | 0.752 |
| Attention-MIL | 0.692 | 0.601 | 0.591 | 0.548 | 0.284 |

## Paired comparisons (image models)

Pre-declared main comparison: SenesFuseNet vs DINOv2 probe.

| A vs B | Mean pooled-MCC difference (A − B) | Seeds A > B | Corrected t-test over folds: mean diff, p |
|---|---|---|---|
| SenesFuseNet vs DINOv2 probe | +0.003 | 3/5 | +0.008, p = 0.907 |
| ResNet-18 vs EfficientNet-B0 | +0.198 | 5/5 | +0.199, p = 0.062 |
| ResNet-18 vs DINOv2 probe | +0.057 | 4/5 | +0.077, p = 0.326 |
| ResNet-18 vs SenesFuseNet | +0.054 | 4/5 | +0.069, p = 0.335 |
| EfficientNet-B0 vs DINOv2 probe | -0.141 | 0/5 | -0.122, p = 0.212 |
| EfficientNet-B0 vs SenesFuseNet | -0.145 | 0/5 | -0.130, p = 0.232 |

## Group bootstrap over independent fields (main inference; 5000 replicates)

| Model | Seed-averaged pooled MCC | 95% interval |
|---|---|---|
| SVM-Linear | 0.517 | 0.384 to 0.709 |
| SVM-RBF | 0.497 | 0.332 to 0.803 |
| Random Forest | 0.618 | 0.482 to 0.750 |
| ResNet-18 | 0.790 | 0.658 to 0.958 |
| EfficientNet-B0 | 0.592 | 0.438 to 0.812 |
| DINOv2 probe | 0.733 | 0.604 to 0.857 |
| SenesFuseNet | 0.737 | 0.603 to 0.876 |
| Attention-MIL | 0.543 | 0.399 to 0.732 |

| A vs B | Difference in seed-averaged pooled MCC (A − B) | 95% interval | Share of replicates with A > B |
|---|---|---|---|
| SenesFuseNet vs DINOv2 probe | +0.003 | -0.049 to +0.063 | 0.57 |
| ResNet-18 vs EfficientNet-B0 | +0.198 | +0.105 to +0.268 | 1.00 |
| ResNet-18 vs DINOv2 probe | +0.057 | -0.020 to +0.151 | 0.93 |
| ResNet-18 vs SenesFuseNet | +0.054 | -0.003 to +0.129 | 0.97 |
| EfficientNet-B0 vs DINOv2 probe | -0.141 | -0.229 to +0.010 | 0.04 |
| EfficientNet-B0 vs SenesFuseNet | -0.145 | -0.222 to -0.024 | 0.01 |
