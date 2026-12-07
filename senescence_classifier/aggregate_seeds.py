"""
Summarise the repeated cross-validation (one full 5-fold CV per seed in
config.CV_SEEDS).

Primary metrics: pooled out-of-fold (OOF) metrics of each seed, reported as
mean +/- SD across seeds.  Pooled metrics are used because whole fields are
kept in one fold, so folds differ a lot in size and class mix, and per-fold
scores mostly reflect fold make-up.

Main inference (pre-declared): a bootstrap over CV groups (independent
fields).  Each replicate resamples the groups with replacement; for every
model the pooled MCC is recomputed on the resampled images in each seed and
averaged over seeds.  This gives 95% intervals for each model and for the
difference between two models evaluated on the same resampled fields.  It is
used because images that share cells are not independent, and because the
5 seeds share part of their fold structure (large groups), so the SD across
seeds understates uncertainty.

Pre-declared comparison: SenesFuseNet vs the DINOv2 probe (its own image
stream); every other pair of image models is secondary.  Also reported: the
pooled-MCC difference per seed and a corrected resampled t-test over all folds
(Nadeau & Bengio 2003; Bouckaert & Frank 2004).

Also checks that every OOF file has the same complete image set.

Usage (from the folder that contains senescence_classifier/):
    python -m senescence_classifier.aggregate_seeds
Writes Outputs/summary/summary.md and CSV tables.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from senescence_classifier.common import config as cfg
from senescence_classifier.common.dataset import load_morphology_csv
from senescence_classifier.common.evaluation import compute_metrics
from senescence_classifier.common.exclusions import field_group

MODELS = [  # (name in the paper, folder under Outputs/seed_N/)
    ("SVM-Linear",      "classical/SVM_Linear"),
    ("SVM-RBF",         "classical/SVM_RBF"),
    ("Random Forest",   "classical/RandomForest"),
    ("ResNet-18",       "deep/ResNet18"),
    ("EfficientNet-B0", "deep/EfficientNetB0"),
    ("DINOv2 probe",    "deep/DINOv2_Probe"),
    ("SenesFuseNet",    "proposed/MorphoFusionNet"),
    ("Attention-MIL",   "proposed/AttentionMIL"),
]
IMAGE_MODELS = ["ResNet-18", "EfficientNet-B0", "DINOv2 probe", "SenesFuseNet"]
PRIMARY_PAIR = ("SenesFuseNet", "DINOv2 probe")
KEYS = ["mcc", "balanced_accuracy", "roc_auc", "pr_auc", "specificity", "recall_sensitivity"]
N_BOOT = 5000
BOOT_SEED = 2026

OUT = cfg.OUTPUT_DIR / "summary"


def _seed_dir(seed: int) -> Path:
    return cfg.OUTPUT_DIR / f"seed_{seed}"


def _mcc_from_counts(tp, tn, fp, fn):
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0)


def group_bootstrap(oof, seeds, models, images):
    """Seed-averaged pooled MCC for every model on B group-resampled datasets."""
    images = list(map(str, images))
    grp = np.array([field_group(s) for s in images])
    uniq, inv = np.unique(grp, return_inverse=True)
    rng = np.random.default_rng(BOOT_SEED)
    W = np.zeros((N_BOOT, len(uniq)))
    for b in range(N_BOOT):                       # group multiplicities
        W[b] = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
    Wimg = W[:, inv]                               # (B, n_images)
    out = {}
    for name in models:
        vals = []
        for s in seeds:
            if (s, name) not in oof:
                continue
            d = oof[(s, name)].set_index("image").loc[images]
            t, p = d.true_label.values.astype(int), d.pred_label.values.astype(int)
            ind = [((t == 1) & (p == 1)), ((t == 0) & (p == 0)), ((t == 0) & (p == 1)), ((t == 1) & (p == 0))]
            tp, tn, fp, fn = (Wimg @ i.astype(float) for i in ind)
            vals.append(_mcc_from_counts(tp, tn, fp, fn))
        if vals:
            out[name] = np.mean(vals, axis=0)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = [s for s in cfg.CV_SEEDS if _seed_dir(s).exists()]
    missing = [s for s in cfg.CV_SEEDS if s not in seeds]
    _, y_all, _, _, images = load_morphology_csv(
        cfg.MORPHOLOGY_OUTPUT / "combined_morphology_cellpose.csv", return_images=True)
    expected = set(map(str, images))
    lines = [f"# Repeated cross-validation summary\n",
             f"Seeds found: {seeds}" + (f" (missing: {missing})" if missing else ""),
             f"Images: {len(expected)}\n"]

    # ---- load and check every OOF file
    oof, folds = {}, {}
    problems = []
    for seed in seeds:
        for name, rel in MODELS:
            d = _seed_dir(seed) / rel
            if not (d / "oof_predictions.csv").exists():
                problems.append(f"seed {seed}: {name} has no results")
                continue
            df = pd.read_csv(d / "oof_predictions.csv")
            df["image"] = df["image"].astype(str)
            if len(df) != len(expected) or set(df["image"]) != expected:
                problems.append(f"seed {seed}: {name} OOF has {len(df)} rows / wrong image set")
            oof[(seed, name)] = df
            folds[(seed, name)] = json.load(open(d / "metrics.json"))["per_fold"]
    lines.append("## Integrity\n")
    lines += [f"- PROBLEM: {p}" for p in problems] or ["- Every OOF file has the complete, identical image set."]

    # ---- primary table: pooled OOF per seed, mean +/- SD across seeds
    rows, per_seed = [], []
    for name, _ in MODELS:
        ms = [compute_metrics(oof[(s, name)].true_label, oof[(s, name)].pred_label,
                              oof[(s, name)].prob_senescent) for s in seeds if (s, name) in oof]
        if not ms:
            continue
        for s, m in zip([s for s in seeds if (s, name) in oof], ms):
            per_seed.append({"model": name, "seed": s, **{k: m[k] for k in KEYS},
                             "errors": int(m["confusion_matrix"][0][1] + m["confusion_matrix"][1][0])})
        r = {"model": name, "n_seeds": len(ms)}
        for k in KEYS:
            v = np.array([m[k] for m in ms])
            r[k] = f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}"
        fm = np.array([f["mcc"] for s in seeds if (s, name) in folds for f in folds[(s, name)]])
        r["fold_mcc"] = f"{fm.mean():.3f} ± {fm.std(ddof=1):.3f} (n={len(fm)})"
        rows.append(r)
    tab = pd.DataFrame(rows)
    pd.DataFrame(per_seed).to_csv(OUT / "pooled_metrics_per_seed.csv", index=False)
    tab.to_csv(OUT / "pooled_metrics_mean_sd.csv", index=False)
    lines.append("\n## Pooled out-of-fold metrics, mean ± SD across seeds (primary)\n")
    lines.append("| Model | MCC | Balanced acc. | ROC-AUC | PR-AUC | Specificity | Sensitivity | Per-fold MCC |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in tab.iterrows():
        lines.append(f"| {r['model']} | " + " | ".join(r[k] for k in KEYS) + f" | {r['fold_mcc']} |")

    ps = pd.DataFrame(per_seed)
    if not ps.empty:
        lines.append("\n## Pooled MCC per seed\n")
        piv = ps.pivot(index="model", columns="seed", values="mcc").reindex([m for m, _ in MODELS])
        lines.append("| Model | " + " | ".join(f"seed {s}" for s in piv.columns) + " |")
        lines.append("|---|" + "---|" * len(piv.columns))
        for m, r in piv.iterrows():
            lines.append(f"| {m} | " + " | ".join(f"{v:.3f}" for v in r.values) + " |")

    # ---- paired comparisons among image models
    lines.append("\n## Paired comparisons (image models)\n")
    lines.append(f"Pre-declared main comparison: {PRIMARY_PAIR[0]} vs {PRIMARY_PAIR[1]}.\n")
    lines.append("| A vs B | Mean pooled-MCC difference (A − B) | Seeds A > B | Corrected t-test over folds: mean diff, p |")
    lines.append("|---|---|---|---|")
    n = len(expected)
    pairs = [PRIMARY_PAIR] + [p for p in combinations(IMAGE_MODELS, 2) if set(p) != set(PRIMARY_PAIR)]
    cmp_rows = []
    for a, b in pairs:
        common = [s for s in seeds if (s, a) in oof and (s, b) in oof]
        if not common:
            continue
        da = np.array([ps[(ps.model == a) & (ps.seed == s)].mcc.item() for s in common])
        db = np.array([ps[(ps.model == b) & (ps.seed == s)].mcc.item() for s in common])
        d = np.array([fa["mcc"] - fb["mcc"] for s in common
                      for fa, fb in zip(folds[(s, a)], folds[(s, b)])])
        k = len(d)
        ratio = (1 / cfg.NUM_FOLDS) / (1 - 1 / cfg.NUM_FOLDS)   # n_test / n_train
        se = np.sqrt((1 / k + ratio) * d.var(ddof=1)) if k > 1 else np.nan
        t = d.mean() / se if se and se > 0 else np.nan
        p = 2 * stats.t.sf(abs(t), df=k - 1) if np.isfinite(t) else np.nan
        cmp_rows.append({"A": a, "B": b, "mean_pooled_diff": (da - db).mean(),
                         "seeds_A_better": int((da > db).sum()), "n_seeds": len(common),
                         "fold_mean_diff": d.mean(), "corrected_t": t, "p": p})
        lines.append(f"| {a} vs {b} | {(da - db).mean():+.3f} | {int((da > db).sum())}/{len(common)} "
                     f"| {d.mean():+.3f}, p = {p:.3f} |")
    pd.DataFrame(cmp_rows).to_csv(OUT / "paired_comparisons.csv", index=False)

    # ---- group bootstrap (main inference)
    names = [m for m, _ in MODELS if any((s, m) in oof for s in seeds)]
    if names:
        bs = group_bootstrap(oof, seeds, names, images)
        lines.append(f"\n## Group bootstrap over independent fields (main inference; {N_BOOT} replicates)\n")
        lines.append("| Model | Seed-averaged pooled MCC | 95% interval |")
        lines.append("|---|---|---|")
        brow = []
        for m in names:
            point = ps[ps.model == m].mcc.mean()
            lo, hi = np.percentile(bs[m], [2.5, 97.5])
            brow.append({"model": m, "mcc": point, "ci_low": lo, "ci_high": hi})
            lines.append(f"| {m} | {point:.3f} | {lo:.3f} to {hi:.3f} |")
        lines.append("\n| A vs B | Difference in seed-averaged pooled MCC (A − B) | 95% interval | Share of replicates with A > B |")
        lines.append("|---|---|---|---|")
        for a, b in pairs:
            if a in bs and b in bs:
                diff = bs[a] - bs[b]
                point = ps[ps.model == a].mcc.mean() - ps[ps.model == b].mcc.mean()
                lo, hi = np.percentile(diff, [2.5, 97.5])
                brow.append({"model": f"{a} - {b}", "mcc": point, "ci_low": lo, "ci_high": hi,
                             "share_A_better": float((diff > 0).mean())})
                lines.append(f"| {a} vs {b} | {point:+.3f} | {lo:+.3f} to {hi:+.3f} | {(diff > 0).mean():.2f} |")
        pd.DataFrame(brow).to_csv(OUT / "group_bootstrap.csv", index=False)

    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
