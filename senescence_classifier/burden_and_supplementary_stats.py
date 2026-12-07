"""
Secondary statistics reported in the paper and in Supplementary Tables S4-S7.

Reads the per-seed outputs written by the training scripts (Outputs/seed_N/)
and the cell features (Outputs/morphology/combined_morphology_cellpose.csv):

  - group-bootstrap comparisons of image models with the classical models
  - Attention-MIL burden: descriptive statistics (S4), tests and effect sizes (S5),
    correlations with field-mean cell descriptors (S6), metrics with
    group-bootstrap intervals (S7)
  - optional: per-cell attention contribution vs blue optical density for the
    senescent example field of the attention-map figure (needs the Cellpose overlays)

"First repeat" = seed 42.  Bootstrap: 5,000 resamples of the CV groups
(images that share cells), seed 2026, as in aggregate_seeds.py.

Run from the folder that contains senescence_classifier/:
    python -m senescence_classifier.burden_and_supplementary_stats
Writes Outputs/summary/supplementary_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, pearsonr, ttest_ind
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from senescence_classifier.common import config as cfg
from senescence_classifier.common.exclusions import field_group
import senescence_classifier.aggregate_seeds as A

SEEDS = cfg.CV_SEEDS
FIRST = SEEDS[0]
B = A.N_BOOT
OUT = cfg.OUTPUT_DIR / "summary"
DESC = ["Area", "Perimeter", "Equivalent_Diameter", "Circularity", "Aspect_Ratio", "Extent", "Solidity",
        "Eccentricity", "Texture_Contrast", "Texture_Dissimilarity", "Texture_Homogeneity", "Texture_Energy",
        "Texture_Correlation", "Texture_ASM"]


def _seed_dir(s):
    return cfg.OUTPUT_DIR / f"seed_{s}"


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def cohen(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (b.mean() - a.mean()) / np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))


def wstats(x, w):
    m = np.sum(w*x)/w.sum()
    return m, np.sum(w*(x-m)**2)/(w.sum()-1), w.sum()


def wcohen(xc, wc, xs, ws):
    mc, vc, nc = wstats(xc, wc); ms, vs, ns = wstats(xs, ws)
    return (ms-mc)/np.sqrt(((nc-1)*vc+(ns-1)*vs)/(nc+ns-2))


def load_burden(s):
    d = pd.read_csv(_seed_dir(s) / "proposed/AttentionMIL/senescence_burden_per_field.csv")
    o = pd.read_csv(_seed_dir(s) / "proposed/AttentionMIL/oof_predictions.csv")
    d["image"], o["image"] = d.image.astype(str), o.image.astype(str)
    return d.merge(o[["image", "pred_label"]], on="image").sort_values("image").reset_index(drop=True)


def secondary_comparisons():
    """Image models vs classical models (group bootstrap of seed-averaged pooled MCC)."""
    oof = {}
    for s in SEEDS:
        for name, rel in A.MODELS:
            d = pd.read_csv(_seed_dir(s) / rel / "oof_predictions.csv"); d["image"] = d.image.astype(str)
            oof[(s, name)] = d
    images = sorted(oof[(FIRST, A.MODELS[0][0])].image)
    bs = A.group_bootstrap(oof, SEEDS, [m for m, _ in A.MODELS], images)
    from sklearn.metrics import matthews_corrcoef
    pt = {m: np.mean([matthews_corrcoef(oof[(s, m)].true_label, oof[(s, m)].pred_label) for s in SEEDS])
          for m, _ in A.MODELS}
    pairs = [("ResNet-18", "Random Forest"), ("DINOv2 probe", "Random Forest"), ("SenesFuseNet", "Random Forest"),
             ("SenesFuseNet", "SVM-Linear"), ("SenesFuseNet", "SVM-RBF"), ("ResNet-18", "SenesFuseNet")]
    return {f"{a} - {b}": {"diff": pt[a]-pt[b], "ci": ci(bs[a]-bs[b]), "share_A_better": float(np.mean(bs[a] > bs[b]))}
            for a, b in pairs}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"secondary_comparisons": secondary_comparisons()}

    D = {s: load_burden(s) for s in SEEDS}
    imgs = D[FIRST].image.tolist()
    grp = np.array([field_group(i) for i in imgs])
    _, inv = np.unique(grp, return_inverse=True)
    rng = np.random.default_rng(A.BOOT_SEED)
    W = np.stack([np.bincount(rng.integers(0, inv.max()+1, inv.max()+1), minlength=inv.max()+1)[inv]
                  for _ in range(B)]).astype(float)

    # ---- S4
    d = D[FIRST]; c, s_ = d[d.true_label == 0], d[d.true_label == 1]

    def desc(x):
        q1, q3 = np.percentile(x, [25, 75])
        return dict(mean=x.mean(), sd=x.std(ddof=1), median=np.median(x), iqr=q3-q1, q25=q1, q75=q3, min=x.min(), max=x.max())
    res["S4"] = {k: {"n": len(v), "burden": desc(v.senescence_burden.values), "prob_mean": v.prob_senescent.mean(),
                     "prob_sd": v.prob_senescent.std(ddof=1), "prob_median": v.prob_senescent.median()}
                 for k, v in [("control", c), ("senescent", s_), ("all", d)]}

    # ---- S5
    x, lab = d.senescence_burden.values, d.true_label.values
    xc, xs = x[lab == 0], x[lab == 1]
    U = mannwhitneyu(xs, xc).statistic
    diff = xs.mean() - xc.mean()
    prng = np.random.default_rng(A.BOOT_SEED)
    perm = np.array([x[p == 1].mean() - x[p == 0].mean() for p in (prng.permutation(lab) for _ in range(10000))])
    mc, ms = lab == 0, lab == 1
    bd, bdiff, bcl = [], [], []
    for w in W:
        bd.append(wcohen(x[mc], w[mc], x[ms], w[ms]))
        bdiff.append(np.sum(w[ms]*x[ms])/w[ms].sum() - np.sum(w[mc]*x[mc])/w[mc].sum())
        gt = np.sign(xs[:, None] - xc[None, :])
        bcl.append(np.sum(w[ms][:, None]*w[mc][None, :]*gt)/(w[ms].sum()*w[mc].sum()))
    d["grp"] = grp
    gm = d.groupby(["grp", "true_label"]).senescence_burden.mean().reset_index()
    gU = mannwhitneyu(gm[gm.true_label == 1].senescence_burden, gm[gm.true_label == 0].senescence_burden)
    seed_d, seed_gp = [], []
    for s in SEEDS:
        e = D[s].copy(); e["grp"] = grp
        seed_d.append(cohen(e[e.true_label == 0].senescence_burden, e[e.true_label == 1].senescence_burden))
        g2 = e.groupby(["grp", "true_label"]).senescence_burden.mean().reset_index()
        seed_gp.append(mannwhitneyu(g2[g2.true_label == 1].senescence_burden, g2[g2.true_label == 0].senescence_burden).pvalue)
    tt = ttest_ind(xs, xc, equal_var=False)
    res["S5"] = dict(U=float(U), p=float(mannwhitneyu(xs, xc).pvalue), rank_biserial=float(2*U/(len(xc)*len(xs))-1),
                     mean_diff=float(diff), mean_diff_ci=ci(bdiff),
                     perm_p=float((np.sum(np.abs(perm) >= abs(diff))+1)/10001),
                     welch_t=float(tt.statistic), welch_p=float(tt.pvalue), cohen_d=float(cohen(xc, xs)), cohen_d_ci=ci(bd),
                     cliff_delta=float(2*U/(len(xc)*len(xs))-1), cliff_delta_ci=ci(bcl),
                     group_U=float(gU.statistic), group_p=float(gU.pvalue),
                     cohen_d_per_seed=[float(v) for v in seed_d], group_p_per_seed=[float(v) for v in seed_gp])

    # ---- S6
    cp = pd.read_csv(cfg.MORPHOLOGY_OUTPUT / "combined_morphology_cellpose.csv"); cp["Image"] = cp.Image.astype(str)
    fm = cp.groupby("Image")[DESC].mean()
    S6 = {}
    for k in DESC:
        rs = [spearmanr(*D[s].set_index("image").join(fm, how="inner")[["senescence_burden", k]].values.T).statistic
              for s in SEEDS]
        j = D[FIRST].set_index("image").join(fm, how="inner")
        sp, pe = spearmanr(j.senescence_burden, j[k]), pearsonr(j.senescence_burden, j[k])
        S6[k] = dict(n=len(j), spearman=float(sp.statistic), spearman_p=float(sp.pvalue), pearson=float(pe.statistic),
                     pearson_p=float(pe.pvalue), spearman_range=[float(min(rs)), float(max(rs))])
    res["S6"] = S6

    # ---- S7
    def metrics(t, p, pr, xb, w):
        tp = np.sum(w*((t == 1) & (p == 1))); tn = np.sum(w*((t == 0) & (p == 0)))
        fp = np.sum(w*((t == 0) & (p == 1))); fn = np.sum(w*((t == 1) & (p == 0)))
        sens, spec = tp/(tp+fn), tn/(tn+fp); den = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        return dict(pr_auc=average_precision_score(t, pr, sample_weight=w), roc_auc=roc_auc_score(t, pr, sample_weight=w),
                    mcc=(tp*tn-fp*fn)/den if den else 0.0, balanced_accuracy=(sens+spec)/2, sensitivity=sens,
                    specificity=spec, f1=2*tp/(2*tp+fp+fn),
                    burden_difference=np.sum(w[t == 1]*xb[t == 1])/w[t == 1].sum() - np.sum(w[t == 0]*xb[t == 0])/w[t == 0].sum(),
                    cohen_d=wcohen(xb[t == 0], w[t == 0], xb[t == 1], w[t == 1]))
    arr = {s: (D[s].true_label.values, D[s].pred_label.values, D[s].prob_senescent.values, D[s].senescence_burden.values)
           for s in SEEDS}
    one = np.ones(len(imgs))
    per_seed = pd.DataFrame([metrics(*arr[s], one) for s in SEEDS])
    boot = pd.DataFrame([pd.DataFrame([metrics(*arr[s], w) for s in SEEDS]).mean() for w in W])
    res["S7"] = {k: dict(mean=float(per_seed[k].mean()), sd=float(per_seed[k].std(ddof=1)),
                         first_repeat=float(per_seed[k].iloc[0]), bootstrap_mean=float(boot[k].mean()),
                         ci=ci(boot[k])) for k in per_seed.columns}

    # ---- optional: attention contribution vs staining in the senescent example field
    try:
        import cv2
        from PIL import Image
        import senescence_classifier.generate_paper_figures as F
        stem = "Image_984"
        img = np.asarray(Image.open(cfg.SENESCENT_DIR / f"{stem}.tif").convert("RGB")).astype(float) + 1
        od = -np.log(img / 256.0); blue = np.clip(od[:, :, 0] - od[:, :, 2], 0, None)
        att = pd.read_csv(_seed_dir(FIRST) / "proposed/AttentionMIL/cell_attention_oof.csv")
        att = att[att.image.astype(str) == stem].set_index("Cell_ID")
        cont = F._extract_matched_cell_contours(stem, "Senescent", img.shape[:2], cp[cp.Image == stem])
        rows = []
        for cid, cc in cont.items():
            if cid in att.index:
                m = np.zeros(img.shape[:2], np.uint8); cv2.drawContours(m, [np.asarray(cc, np.int32)], -1, 1, -1)
                if m.sum() >= 20:
                    rows.append((att.loc[cid, "contrib"], blue[m > 0].mean()))
        r = np.array(rows); sp = spearmanr(r[:, 0], r[:, 1])
        res["staining_check"] = dict(image=stem, cells=len(r), spearman=float(sp.statistic), p=float(sp.pvalue),
                                     share_prob_above_half=float((att.inst_prob > 0.5).mean()))
    except Exception as e:  # overlays or image not available
        res["staining_check"] = f"skipped: {type(e).__name__}: {e}"

    (OUT / "supplementary_stats.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    print(f"\nWritten to {OUT / 'supplementary_stats.json'}")


if __name__ == "__main__":
    main()
