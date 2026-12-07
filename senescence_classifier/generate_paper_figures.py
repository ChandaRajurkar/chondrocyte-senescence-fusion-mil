"""
Publication-Quality Master Figure Generation for Chondrocyte Senescence Article.
Generates all 11 numbered paper figures at 1000 DPI:
  - Figure 1: Workflow block diagram & 3-tier benchmark framework
  - Figure 2: Dataset QC, SA-β-gal OD profile, density confound check, & Cellpose segmentation overlay
  - Figure 3: SenesFuseNet architecture, gating weight distribution, confusion matrix, and PR-AUC curve
  - Figure 4: Attention-MIL burden boxplot, cell attention map layout, and PR-AUC curve
  - Figure 5: Statistical validation of Attention-MIL field burden & bag probabilities
  - Figure 6: Benchmark comparison (combined PR curves, MCC/PR-AUC bar chart, and ROC curves)
  - Figure 7: Random Forest Gini feature importance (top 15 descriptors)
  - Figure 8: t-SNE 2D embedding space visualization
  - Figure 9: SenesFuseNet 5-fold cross-validation ROC & PR fold stability bands
  - Figure 10: Detailed architectural schematics (SenesFuseNet & Attention-MIL)
  - Figure 11: 6-panel Cellpose segmentation and size-filtered contour quality control

Formatting Standards:
  1. DPI: Strictly 1000 DPI for journal reproduction.
  2. Canvas Titles: No top title banners across images (titles belong in captions).
  3. Subpanels: Strictly bold lowercase lettering ('a', 'b', 'c', 'd', 'e', 'f').
  4. Colors: Green = Control, Pink/Magenta = Senescent across all figures.
  5. Segmentation: Real Cellpose cyto2 neural network model evaluation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import json
import logging
import shutil

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import seaborn as sns
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    precision_recall_curve, roc_curve, average_precision_score, roc_auc_score, confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# Import Cellpose cyto2 segmentation model
try:
    from cellpose import models
    HAS_CELLPOSE = True
except ImportError:
    HAS_CELLPOSE = False

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from senescence_classifier.common import config as cfg
from senescence_classifier.common.dataset import load_morphology_csv
from senescence_classifier.common.exclusions import is_excluded
from senescence_classifier.common.evaluation import make_cv

TARGET_DPI = 1000
MIN_AREA = 100
MAX_AREA = 50000

logger = logging.getLogger("paper_figures")


def _add_panel_tag(ax, letter, x=-0.06, y=1.05, fontsize=15):
    """Add a bold lowercase panel tag (e.g. 'a', 'b', 'c')."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=fontsize, fontweight="bold", va="top", ha="right")


def _stars(p):
    """Conventional significance stars for a p-value."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def _run_cellpose_model(img_rgb):
    """Run Cellpose cyto2 on an RGB image; return the instance masks."""
    if not HAS_CELLPOSE:
        raise ImportError("Cellpose is required for the segmentation panels: pip install cellpose==3.1.0")
    model = models.Cellpose(gpu=False, model_type="cyto2")
    masks, _, _, _ = model.eval(
        img_rgb, diameter=None, channels=[0, 0],
        flow_threshold=0.6, cellprob_threshold=-1.0,
    )
    return masks


def _classify_cellpose_contours(masks):
    """Extract accepted and rejected contours from Cellpose instance masks."""
    valid, rejected = [], []
    for cid in np.unique(masks):
        if cid == 0:
            continue
        single = np.zeros(masks.shape, dtype=np.uint8)
        single[masks == cid] = 255
        cnts, _ = cv2.findContours(single, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if MIN_AREA <= area <= MAX_AREA:
                valid.append(c)
            else:
                rejected.append(c)
    return valid, rejected


def _colored_mask_overlay(img_rgb, masks, alpha=0.45):
    """Return RGB image with semi-transparent colored instance masks."""
    overlay = img_rgb.copy().astype(np.float64)
    if masks.max() == 0:
        return overlay.astype(np.uint8)
    np.random.seed(42)
    colors = np.random.rand(masks.max() + 1, 3) * 0.8 + 0.2
    colors[0] = [0, 0, 0]
    mask_rgb = (colors[masks] * 255).astype(np.float64)
    fg = masks > 0
    overlay[fg] = (1 - alpha) * overlay[fg] + alpha * mask_rgb[fg]
    return np.clip(overlay, 0, 255).astype(np.uint8)


def _contour_overlay(img_rgb, valid, rejected, line_w=2):
    """Draw accepted (green) and rejected (red) contours on RGB image."""
    out = img_rgb.copy()
    cv2.drawContours(out, valid, -1, (0, 220, 0), line_w)
    cv2.drawContours(out, rejected, -1, (220, 40, 40), line_w)
    return out


def _load_or_compute_field_od() -> pd.DataFrame:
    """Load saved per-field optical density table, or compute directly from Dataset."""
    od_csv = cfg.MORPHOLOGY_OUTPUT / "field_optical_density.csv"
    if od_csv.exists():
        od = pd.read_csv(od_csv)
        return od[~od["image"].astype(str).map(is_excluded)].reset_index(drop=True)

    rows = []
    for lbl, grp, folder in [(0, "Control", cfg.CONTROL_DIR), (1, "Senescent", cfg.SENESCENT_DIR)]:
        for p in sorted(folder.glob("*.tif")):
            if is_excluded(p.stem):          # duplicate copies
                continue
            with Image.open(p) as im:
                mode = im.mode
                w, h = im.size
                rgb = np.array(im.convert("RGB"), dtype=np.float64)
            r, _, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
            bg_r = max(np.percentile(r, 95), 1.0)
            bg_b = max(np.percentile(b, 95), 1.0)
            od_r = np.maximum(-np.log10(np.clip(r, 1, bg_r) / bg_r), 0.0)
            od_b = np.maximum(-np.log10(np.clip(b, 1, bg_b) / bg_b), 0.0)
            blue_od = np.maximum(od_r - od_b, 0.0)
            fg = od_r > 0.05
            rows.append({
                "image": p.stem,
                "true_label": lbl,
                "group": grp,
                "mode": mode,
                "width": w,
                "height": h,
                "mean_od_R_bg": float(od_r.mean()),
                "fg_od_R_bg": float(od_r[fg].mean()) if np.any(fg) else 0.0,
                "mean_blue_od": float(blue_od.mean()),
                "fg_blue_od": float(blue_od[fg].mean()) if np.any(fg) else 0.0,
                "p95_blue_od": float(np.percentile(blue_od, 95)),
                "p99_blue_od": float(np.percentile(blue_od, 99)),
            })
    df_od = pd.DataFrame(rows)
    df_od.to_csv(od_csv, index=False)
    return df_od


def _extract_matched_cell_contours(stem: str, group_name: str, orig_shape: tuple[int, int], df_cp: pd.DataFrame):
    """Recover Cellpose contours from saved overlay PNG and match 1-to-1 to Cell_IDs."""
    ov_path = cfg.OUTPUT_DIR / "Segmented_Images_Cellpose" / group_name / f"{stem}_overlay.png"
    ov = np.array(Image.open(ov_path).convert("RGB"))
    h, w = orig_shape[:2]
    scale = ov.shape[0] / float(h)

    if group_name == "Control":
        line = ((ov[:, :, 1].astype(int) - np.maximum(ov[:, :, 0], ov[:, :, 2]).astype(int)) > 80).astype(np.uint8)
    else:
        line = ((ov[:, :, 0].astype(int) - np.maximum(ov[:, :, 1], ov[:, :, 2]).astype(int)) > 80).astype(np.uint8)

    inv = 1 - line
    num_cc, labels = cv2.connectedComponents(inv, connectivity=4)
    border_ids = (
        set(np.unique(labels[0, :]))
        | set(np.unique(labels[-1, :]))
        | set(np.unique(labels[:, 0]))
        | set(np.unique(labels[:, -1]))
    )
    areas = np.bincount(labels.ravel())
    bg_ids = border_ids | {int(np.argmax(areas[1:]) + 1)}

    cands = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for cid in range(1, num_cc):
        if cid in bg_ids:
            continue
        px_area = areas[cid] / (scale ** 2)
        if px_area < 40 or px_area > 55000:
            continue
        ys, xs = np.where(labels == cid)
        y0, x0 = int(ys.min()), int(xs.min())
        y1, x1 = int(ys.max()) + 1, int(xs.max()) + 1
        crop = (labels[y0:y1, x0:x1] == cid).astype(np.uint8)
        crop_d = cv2.dilate(crop, kernel)
        cnts, _ = cv2.findContours(crop_d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        c_orig = np.round((c.astype(np.float64) + np.array([[[x0, y0]]])) / scale).astype(np.int32)
        a = cv2.contourArea(c_orig)
        if a < 80 or a > 55000:
            continue
        p = cv2.arcLength(c_orig, True)
        _, _, bw, bh = cv2.boundingRect(c_orig)
        ar = float(bw) / bh if bh > 0 else 0.0
        ext = float(a) / (bw * bh) if bw * bh > 0 else 0.0
        hull_a = cv2.contourArea(cv2.convexHull(c_orig))
        sol = float(a) / hull_a if hull_a > 0 else 0.0
        cands.append({"cnt": c_orig, "Area": a, "Perimeter": p, "Aspect_Ratio": ar, "Extent": ext, "Solidity": sol})

    sub = df_cp[df_cp["Image"] == stem].reset_index(drop=True)
    cost = np.zeros((len(sub), len(cands)), dtype=np.float64)
    for col in ["Area", "Perimeter", "Aspect_Ratio", "Extent", "Solidity"]:
        v_sub = sub[col].values[:, None]
        v_cand = np.array([c[col] for c in cands])[None, :]
        sd = max(float(sub[col].std()), 1e-6)
        cost += ((v_sub - v_cand) / sd) ** 2

    row_ind, col_ind = linear_sum_assignment(cost)
    return {int(sub.loc[r, "Cell_ID"]): cands[c]["cnt"] for r, c in zip(row_ind, col_ind)}


def _render_cell_attention_overlay(
    img_rgb: np.ndarray,
    contours_by_id: dict[int, np.ndarray],
    df_field_att: pd.DataFrame,
    cmap_name: str = "YlOrRd",
    vmax: float = 2.5,
) -> np.ndarray:
    """Color each segmented cell by its normalized Attention-MIL burden contribution (N * alpha_i * p_i)."""
    cmap = matplotlib.colormaps[cmap_name]
    n_cells = len(df_field_att)
    fill_layer = img_rgb.copy().astype(np.float64)
    border_img = img_rgb.copy()
    mask_any = np.zeros(img_rgb.shape[:2], dtype=bool)

    for _, row in df_field_att.iterrows():
        cid = int(row["Cell_ID"])
        cnt = contours_by_id.get(cid)
        if cnt is None:
            continue
        score = float(row["alpha"]) * n_cells * float(row["inst_prob"])
        norm_val = float(np.clip(score / vmax, 0.0, 1.0))
        rgba = cmap(norm_val)
        rgb_color = tuple(int(round(c * 255)) for c in rgba[:3])
        cell_mask = np.zeros(img_rgb.shape[:2], dtype=np.uint8)
        cv2.drawContours(cell_mask, [cnt], -1, 1, -1)
        fg = cell_mask > 0
        mask_any |= fg
        fill_layer[fg] = rgb_color

    alpha_blend = 0.55
    blended = img_rgb.astype(np.float64).copy()
    blended[mask_any] = (1.0 - alpha_blend) * blended[mask_any] + alpha_blend * fill_layer[mask_any]
    out = np.clip(blended, 0, 255).astype(np.uint8)

    for _, row in df_field_att.iterrows():
        cid = int(row["Cell_ID"])
        cnt = contours_by_id.get(cid)
        if cnt is None:
            continue
        score = float(row["alpha"]) * n_cells * float(row["inst_prob"])
        norm_val = float(np.clip(score / vmax, 0.0, 1.0))
        rgba = cmap(norm_val)
        rgb_color = tuple(int(round(c * 255)) for c in rgba[:3])
        cv2.drawContours(out, [cnt], -1, rgb_color, 2)

    return out


# =============================================================================
# FIGURE 1: Study Design Workflow Diagram
# =============================================================================
def make_figure1(out_dir: Path):
    logger.info("Generating Figure 1 (Workflow Schematic)...")
    fig, ax = plt.subplots(figsize=(11, 6.5), facecolor="white")
    ax.axis("off")

    box_props = dict(boxstyle="round,pad=0.5", facecolor="#eef2f7", edgecolor="#3b5998", lw=1.5)
    
    stages = [
        "Chondrocyte Culture\n& Senescence Induction\n(Control vs H₂O₂)",
        "SA-β-gal Staining\n& Bright-field\nMicroscopy",
        "Cellpose cyto2\nNeural Segmentation\n(Instance Masking)",
        "Feature Extraction\n(14 Morphology & GLCM\nTexture Descriptors)"
    ]
    
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox
    
    img_c, img_s = None, None
    try:
        ctrl_p = cfg.CONTROL_DIR / "HEALTHY CHOINDRO 10X.tif"
        sen_p = cfg.SENESCENT_DIR / "Image_984.tif"

        if ctrl_p.exists():
            img_c = Image.open(ctrl_p).convert("RGB")
            img_c.thumbnail((80, 80))
        if sen_p.exists():
            img_s = Image.open(sen_p).convert("RGB")
            img_s.thumbnail((80, 80))
    except Exception:
        pass
        
    for i, stage in enumerate(stages):
        ax.text(0.1 + i*0.25, 0.75, stage, ha="center", va="center", bbox=box_props, fontsize=9, zorder=3)
        if i < 3:
            ax.annotate("", xy=(0.225 + i*0.25, 0.75), xytext=(0.275 + i*0.25, 0.75),
                        arrowprops=dict(arrowstyle="<-", color="#3b5998", lw=1.5), zorder=2)
            
    if img_c and img_s:
        ab_c = AnnotationBbox(OffsetImage(img_c, zoom=0.6), (0.1, 0.90), frameon=True, bboxprops=dict(edgecolor="#8bc34a", lw=2))
        ax.add_artist(ab_c)
        ab_s = AnnotationBbox(OffsetImage(img_s, zoom=0.6), (0.1, 0.60), frameon=True, bboxprops=dict(edgecolor="#e91e63", lw=2))
        ax.add_artist(ab_s)
            
    ax.text(0.5, 0.48, "Grouped 5-Fold CV, Overlapping Fields Kept Together, 5 Repeats (MCC & PR-AUC)",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.5", facecolor="#fff9e6", edgecolor="#f0ad4e", lw=1.5),
            fontsize=10, fontweight="bold")
    
    models_list = [
        "Tier 1: Classical ML\n(SVM Linear/RBF, RF)\nInput: 71-d Aggregated Morphology",
        "Tier 2: Deep Baselines\n(ResNet-18, EfficientNet, DINOv2)\nInput: Raw Image Fields",
        "Tier 3: Proposed Models\n(SenesFuseNet & Attention-MIL)\nInput: Multimodal / Bags"
    ]
    
    for i, model in enumerate(models_list):
        ax.text(0.18 + i*0.32, 0.22, model, ha="center", va="center", 
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#f2f9f2", edgecolor="#5cb85c", lw=1.5), fontsize=8.5)
        ax.annotate("", xy=(0.18 + i*0.32, 0.30), xytext=(0.5, 0.42),
                    arrowprops=dict(arrowstyle="<-", color="#5cb85c", lw=1.2, connectionstyle="arc3,rad=0.1"))
        ax.annotate("", xy=(0.5, 0.54), xytext=(0.5, 0.64),
                    arrowprops=dict(arrowstyle="<-", color="#3b5998", lw=1.5))

    fig.savefig(out_dir / "Figure1.png", dpi=TARGET_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    logger.info("Figure 1 saved.")


# =============================================================================
# FIGURE 2: Dataset QC, Staining Profile, Density Confound Check, Cellpose QC Overlay
# =============================================================================
def make_figure2(out_dir: Path):
    logger.info("Generating Figure 2 (Dataset QC & Cellpose Neural Overlay)...")

    mil_burden_csv = cfg.PROPOSED_OUTPUT / "AttentionMIL" / "senescence_burden_per_field.csv"
    df_burden = pd.read_csv(mil_burden_csv)
    df_od = _load_or_compute_field_od()
    df_rgb_od = df_od[df_od["mode"] == "RGB"]

    ctrl_path = cfg.CONTROL_DIR / "HEALTHY CHOINDRO 10X 2.tif"
    sen_path = cfg.SENESCENT_DIR / "Image_984.tif"

    fig = plt.figure(figsize=(16, 11), facecolor="white")
    gs = gridspec.GridSpec(2, 2, hspace=0.36, wspace=0.25,
                           left=0.06, right=0.96, top=0.94, bottom=0.07)

    # -------------------------------------------------------------------------
    # Panel a: Representative Bright-Field Micrographs
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axis("off")
    ax_a.set_title("Representative Bright-Field Micrographs", fontsize=12, fontweight="bold", pad=12)
    _add_panel_tag(ax_a, "a", x=-0.04, y=1.06)

    ax_a_left = fig.add_axes([0.06, 0.58, 0.20, 0.33])
    if ctrl_path.exists():
        img_c = Image.open(ctrl_path).convert("RGB")
        ax_a_left.imshow(img_c)
    ax_a_left.set_title("Control", fontsize=10, fontweight="bold", pad=4)
    ax_a_left.axis("off")

    ax_a_right = fig.add_axes([0.275, 0.58, 0.20, 0.33])
    if sen_path.exists():
        img_s = Image.open(sen_path).convert("RGB")
        ax_a_right.imshow(img_s)
    ax_a_right.set_title("Senescent (H₂O₂)", fontsize=10, fontweight="bold", pad=4)
    ax_a_right.axis("off")

    # -------------------------------------------------------------------------
    # Panel b: Measured SA-β-gal Blue-Stain Optical Density (RGB Fields Only)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ctrl_od = df_rgb_od[df_rgb_od["true_label"] == 0]["fg_blue_od"].values
    sen_od = df_rgb_od[df_rgb_od["true_label"] == 1]["fg_blue_od"].values
    u_od, p_od = stats.mannwhitneyu(sen_od, ctrl_od, alternative="two-sided")

    violin_parts = ax_b.violinplot([ctrl_od, sen_od], positions=[0, 1], showmeans=False, showmedians=False, widths=0.68)
    for i, pc in enumerate(violin_parts["bodies"]):
        pc.set_facecolor(["#8bc34a", "#e91e63"][i])
        pc.set_edgecolor("black")
        pc.set_alpha(0.45)
    for key in ["cmins", "cmaxes", "cbars"]:
        if key in violin_parts:
            violin_parts[key].set_color("black")
            violin_parts[key].set_alpha(0.5)

    bp_od = ax_b.boxplot(
        [ctrl_od, sen_od], positions=[0, 1], widths=0.22, patch_artist=True, showfliers=False,
        medianprops=dict(color="black", linewidth=2),
    )
    bp_od["boxes"][0].set_facecolor("#8bc34a")
    bp_od["boxes"][1].set_facecolor("#e91e63")

    rng_od = np.random.default_rng(cfg.SEED)
    ax_b.scatter(rng_od.normal(0, 0.06, len(ctrl_od)), ctrl_od, alpha=0.45, s=14, color="#333333", zorder=3)
    ax_b.scatter(1 + rng_od.normal(0, 0.06, len(sen_od)), sen_od, alpha=0.25, s=12, color="#333333", zorder=3)

    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels([f"Control (n={len(ctrl_od)} RGB)", f"Senescent (n={len(sen_od)} RGB)"], fontsize=10, fontweight="bold")
    ax_b.set_ylabel("Cellular Blue-Stain OD\n(max(OD_R - OD_B, 0), Foreground)", fontsize=10.5, fontweight="bold")
    ax_b.set_title("SA-β-gal Staining Intensity Profile (RGB Fields)", fontsize=12, fontweight="bold", pad=12)
    ax_b.grid(True, linestyle="--", alpha=0.5, axis="y")
    _add_panel_tag(ax_b, "b")

    y_max = max(sen_od.max(), ctrl_od.max())
    ax_b.text(0, ctrl_od.max() + 0.0018, f"{ctrl_od.mean():.4f} ± {ctrl_od.std(ddof=1):.4f}\n(med {np.median(ctrl_od):.4f})",
              ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#388e3c")
    ax_b.text(1, sen_od.max() + 0.0015, f"{sen_od.mean():.4f} ± {sen_od.std(ddof=1):.4f}\n(med {np.median(sen_od):.4f})",
              ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#c2185b")
    bar_y = y_max + 0.0068
    ax_b.plot([0, 0, 1, 1], [bar_y - 0.001, bar_y, bar_y, bar_y - 0.001], lw=1.2, color="black")
    p_label_od = "p < 0.001" if p_od < 0.001 else f"p = {p_od:.3e}"
    ax_b.text(
        0.5, bar_y + 0.0012,
        f"{_stars(p_od)} {p_label_od} (Mann-Whitney U = {u_od:,.0f})",
        ha="center", va="bottom", fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black"),
    )
    ax_b.set_ylim(0, bar_y + 0.0065)

    # -------------------------------------------------------------------------
    # Panel c: Cell Density Confound Check (Green=Control, Pink=Senescent)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    ctrl_counts = df_burden[df_burden["true_label"] == 0]["n_cells"].values
    sen_counts = df_burden[df_burden["true_label"] == 1]["n_cells"].values
    u_cnt, p_cnt = stats.mannwhitneyu(sen_counts, ctrl_counts, alternative="two-sided")

    bp = ax_c.boxplot([ctrl_counts, sen_counts], positions=[0, 1], widths=0.5, patch_artist=True,
                      showfliers=True, flierprops=dict(markersize=4, alpha=0.5),
                      medianprops=dict(color="black", linewidth=2))
    bp["boxes"][0].set_facecolor("#8bc34a")
    bp["boxes"][1].set_facecolor("#e91e63")

    rng_cnt = np.random.default_rng(cfg.SEED + 1)
    ax_c.scatter(rng_cnt.normal(0, 0.08, len(ctrl_counts)), ctrl_counts, alpha=0.4, s=15, color="gray", zorder=2)
    ax_c.scatter(1 + rng_cnt.normal(0, 0.08, len(sen_counts)), sen_counts, alpha=0.4, s=15, color="gray", zorder=2)

    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels([f"Control (n={len(ctrl_counts)})", f"Senescent (n={len(sen_counts)})"], fontsize=10, fontweight="bold")
    ax_c.set_title("Cell Density Distribution Across FOVs", fontsize=12, fontweight="bold", pad=12)
    ax_c.set_xlabel("Biological Group", fontsize=11, fontweight="bold")
    ax_c.set_ylabel("Segmented Cell Count per FOV", fontsize=11, fontweight="bold")
    ax_c.grid(True, linestyle="--", alpha=0.5, axis="y")
    _add_panel_tag(ax_c, "c")

    ax_c.text(
        0, ctrl_counts.max() + 25,
        f"{ctrl_counts.mean():.1f} ± {ctrl_counts.std(ddof=1):.1f} cells\n(med {np.median(ctrl_counts):.1f})",
        ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#388e3c",
    )
    ax_c.text(
        1, sen_counts.max() + 25,
        f"{sen_counts.mean():.1f} ± {sen_counts.std(ddof=1):.1f} cells\n(med {np.median(sen_counts):.1f})",
        ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#c2185b",
    )
    bar_y_cnt = max(ctrl_counts.max(), sen_counts.max()) + 215
    ax_c.plot([0, 0, 1, 1], [bar_y_cnt - 25, bar_y_cnt, bar_y_cnt, bar_y_cnt - 25], lw=1.2, color="black")
    p_label_cnt = "p < 0.001" if p_cnt < 0.001 else f"p = {p_cnt:.3e}"
    ax_c.text(
        0.5, bar_y_cnt + 20,
        f"{_stars(p_cnt)} {p_label_cnt} (U = {u_cnt:,.0f})",
        ha="center", va="bottom", fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black"),
    )
    ax_c.set_ylim(0, bar_y_cnt + 145)

    # -------------------------------------------------------------------------
    # Panel d: Cellpose Neural Segmentation Overlay QC
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")
    ax_d.set_title("Cellpose Neural Segmentation Overlay QC", fontsize=12, fontweight="bold", pad=12)
    _add_panel_tag(ax_d, "d", x=-0.04, y=1.06)

    ax_d1 = fig.add_axes([0.54, 0.08, 0.19, 0.32])
    ax_d2 = fig.add_axes([0.76, 0.08, 0.19, 0.32])
    for ax_sub in [ax_d1, ax_d2]:
        ax_sub.axis("off")

    cache_ctrl = cfg.MORPHOLOGY_OUTPUT / "panel_d_cache" / "ctrl_cellpose_qc.png"
    cache_sen = cfg.MORPHOLOGY_OUTPUT / "panel_d_cache" / "sen_cellpose_qc.png"
    n_ctrl_rep = int(df_burden[df_burden["image"] == ctrl_path.stem]["n_cells"].iloc[0])
    n_sen_rep = int(df_burden[df_burden["image"] == sen_path.stem]["n_cells"].iloc[0])

    if HAS_CELLPOSE and ctrl_path.exists() and sen_path.exists():
        img_ctrl_rgb = cv2.cvtColor(cv2.imread(str(ctrl_path)), cv2.COLOR_BGR2RGB)
        img_sen_rgb = cv2.cvtColor(cv2.imread(str(sen_path)), cv2.COLOR_BGR2RGB)
        ctrl_valid, ctrl_rej = _classify_cellpose_contours(_run_cellpose_model(img_ctrl_rgb))
        sen_valid, sen_rej = _classify_cellpose_contours(_run_cellpose_model(img_sen_rgb))
        ax_d1.imshow(_contour_overlay(img_ctrl_rgb, ctrl_valid, ctrl_rej, line_w=2))
        ax_d1.set_title(f"Control\n({len(ctrl_valid)} cells detected)", fontsize=9.5, fontweight="bold", pad=4)
        ax_d2.imshow(_contour_overlay(img_sen_rgb, sen_valid, sen_rej, line_w=2))
        ax_d2.set_title(f"Senescent (H₂O₂)\n({len(sen_valid)} cells detected)", fontsize=9.5, fontweight="bold", pad=4)
        legend_els = [
            Line2D([0], [0], color="#00dc00", linewidth=2.5, label="Accepted"),
            Line2D([0], [0], color="#dc2828", linewidth=2.5, label="Rejected"),
        ]
        ax_d1.legend(handles=legend_els, loc="lower left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.85)
    elif cache_ctrl.exists() and cache_sen.exists():
        ax_d1.imshow(Image.open(cache_ctrl))
        ax_d1.set_title(f"Control\n({n_ctrl_rep} cells detected)", fontsize=9.5, fontweight="bold", pad=4)
        ax_d2.imshow(Image.open(cache_sen))
        ax_d2.set_title(f"Senescent (H₂O₂)\n({n_sen_rep} cells detected)", fontsize=9.5, fontweight="bold", pad=4)

    fig.savefig(out_dir / "Figure2.png", dpi=TARGET_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    logger.info("Figure 2 saved.")


# =============================================================================
# FIGURE 3: SenesFuseNet Multimodal Gating
# =============================================================================
def make_figure3(out_dir: Path):
    logger.info("Generating Figure 3 (SenesFuseNet)...")
    oof_csv = cfg.PROPOSED_OUTPUT / "MorphoFusionNet" / "oof_predictions.csv"
    if not oof_csv.exists():
        logger.warning("SenesFuseNet OOF csv missing. Skipping Figure 3.")
        return
        
    df = pd.read_csv(oof_csv)
    fig = plt.figure(figsize=(14, 10), facecolor="white")
    grid = plt.GridSpec(2, 2, hspace=0.3, wspace=0.25)

    # Panel a: Architecture schematic
    ax_a = fig.add_subplot(grid[0, 0])
    ax_a.axis("off")
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 10)
    ax_a.text(0.5, 9.5, "SenesFuseNet Gated Architecture", fontsize=11, fontweight="bold")
    _add_panel_tag(ax_a, "a", x=-0.02, y=1.0)
    
    box_img = patches.FancyBboxPatch((1, 6), 3, 2, boxstyle="round,pad=0.2", facecolor="#d6eaf8", edgecolor="#2980b9", lw=1.5)
    ax_a.add_patch(box_img)
    ax_a.text(2.5, 7, "Image Stream\n(DINOv2 ViT)", ha="center", va="center", fontsize=9, fontweight="bold")
    
    box_morph = patches.FancyBboxPatch((6, 6), 3, 2, boxstyle="round,pad=0.2", facecolor="#d5f5e3", edgecolor="#27ae60", lw=1.5)
    ax_a.add_patch(box_morph)
    ax_a.text(7.5, 7, "Morphology Stream\n(MLP Projection)", ha="center", va="center", fontsize=9, fontweight="bold")
    
    ax_a.annotate("", xy=(3.5, 4.5), xytext=(2.5, 6), arrowprops=dict(arrowstyle="->", lw=1.5, color="#34495e"))
    ax_a.annotate("", xy=(6.5, 4.5), xytext=(7.5, 6), arrowprops=dict(arrowstyle="->", lw=1.5, color="#34495e"))
    
    box_fusion = patches.FancyBboxPatch((3.5, 2), 3, 2.5, boxstyle="round,pad=0.2", facecolor="#fadbd8", edgecolor="#c0392b", lw=1.5)
    ax_a.add_patch(box_fusion)
    ax_a.text(5, 3.8, "Gated Fusion\nModule", ha="center", va="center", fontsize=9, fontweight="bold")
    
    # gate shares are computed from the run outputs
    g_img = float(df["gate_image"].mean()); w_img = 2.4 * g_img
    ax_a.add_patch(patches.Rectangle((3.8, 2.5), w_img, 0.6, facecolor="#3498db"))
    ax_a.add_patch(patches.Rectangle((3.8 + w_img, 2.5), 2.4 - w_img, 0.6, facecolor="#2ecc71"))
    ax_a.text(3.8 + w_img / 2, 2.8, f"{100 * g_img:.0f}%", ha="center", va="center", fontsize=8, color="white", weight="bold")
    ax_a.text(3.8 + w_img + (2.4 - w_img) / 2, 2.8, f"{100 * (1 - g_img):.0f}%", ha="center", va="center", fontsize=7, color="black", weight="bold")
    
    ax_a.annotate("", xy=(5, 0.5), xytext=(5, 2), arrowprops=dict(arrowstyle="->", lw=1.5, color="#34495e"))
    ax_a.text(5, 0.2, "Classifier Head", ha="center", va="center", fontsize=9, fontweight="bold")

    # Panel b: Modality Gating Boxplot
    ax_b = fig.add_subplot(grid[0, 1])
    df_melt = pd.melt(df, value_vars=["gate_image", "gate_morph"], var_name="Modality", value_name="Weight")
    df_melt["Modality"] = df_melt["Modality"].map({"gate_image": "Image Stream", "gate_morph": "Morphology"})
    sns.boxplot(x="Modality", y="Weight", hue="Modality", data=df_melt, palette=["#2196f3", "#ff9800"], width=0.4, ax=ax_b, legend=False)
    np.random.seed(cfg.SEED)  # reproducible point jitter
    sns.stripplot(x="Modality", y="Weight", data=df_melt, color="black", alpha=0.15, jitter=0.1, ax=ax_b)
    ax_b.set_title("Learned Modality Gating Weights (seed 42)", fontsize=11, fontweight="bold")
    ax_b.set_ylim(-0.05, 1.05)
    ax_b.grid(True, linestyle="--", alpha=0.5)
    _add_panel_tag(ax_b, "b")

    # Panel c: Confusion Matrix Heatmap
    ax_c = fig.add_subplot(grid[1, 0])
    cm = confusion_matrix(df["true_label"], df["pred_label"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Control", "Senescent"], yticklabels=["Control", "Senescent"], ax=ax_c, cbar=False)
    ax_c.set_title("Out-of-Fold Confusion Matrix (seed 42)", fontsize=11, fontweight="bold")
    ax_c.set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
    ax_c.set_ylabel("True Class", fontsize=10, fontweight="bold")
    _add_panel_tag(ax_c, "c")

    # Panel d: PR Curve
    ax_d = fig.add_subplot(grid[1, 1])
    prec, rec, _ = precision_recall_curve(df["true_label"], df["prob_senescent"])
    ap = average_precision_score(df["true_label"], df["prob_senescent"])
    ax_d.plot(rec, prec, color="#3b5998", lw=2.5, label=f"PR-AUC = {ap:.3f}")
    ax_d.set_title("Out-of-Fold Precision-Recall Curve (seed 42)", fontsize=11, fontweight="bold")
    ax_d.set_xlabel("Recall", fontsize=10, fontweight="bold")
    ax_d.set_ylabel("Precision", fontsize=10, fontweight="bold")
    ax_d.legend(loc="lower left")
    ax_d.grid(True, linestyle="--", alpha=0.5)
    _add_panel_tag(ax_d, "d")

    fig.savefig(out_dir / "Figure3.png", dpi=TARGET_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    logger.info("Figure 3 saved.")


# =============================================================================
# FIGURE 4: Attention-MIL and Senescence Burden
# =============================================================================
def make_figure4(out_dir: Path):
    logger.info("Generating Figure 4 (Attention-MIL)...")
    burden_csv = cfg.PROPOSED_OUTPUT / "AttentionMIL" / "senescence_burden_per_field.csv"
    mil_oof_csv = cfg.PROPOSED_OUTPUT / "AttentionMIL" / "oof_predictions.csv"
    cell_att_csv = cfg.PROPOSED_OUTPUT / "AttentionMIL" / "cell_attention_oof.csv"
    morph_cp_csv = cfg.MORPHOLOGY_OUTPUT / "combined_morphology_cellpose.csv"

    if not burden_csv.exists() or not mil_oof_csv.exists():
        logger.warning("AttentionMIL outputs missing. Skipping Figure 4.")
        return

    df_burden = pd.read_csv(burden_csv)
    df_oof = pd.read_csv(mil_oof_csv)

    fig = plt.figure(figsize=(15, 11), facecolor="white")
    grid = plt.GridSpec(2, 2, hspace=0.32, wspace=0.25)

    # Panel a: Burden boxplot (Green=Control, Pink=Senescent)
    ax_a = fig.add_subplot(grid[0, 0])
    df_burden["Class"] = df_burden["true_label"].map({0: "Control", 1: "Senescent"})
    sns.boxplot(x="Class", y="senescence_burden", hue="Class", data=df_burden, order=["Control", "Senescent"],
                palette={"Control": "#8bc34a", "Senescent": "#e91e63"}, width=0.4, ax=ax_a, legend=False)
    np.random.seed(cfg.SEED)  # reproducible point jitter
    sns.stripplot(x="Class", y="senescence_burden", data=df_burden, order=["Control", "Senescent"],
                  color="black", alpha=0.2, jitter=0.1, ax=ax_a)
    ax_a.set_title("Continuous Field Senescence Burden (seed 42)", fontsize=11, fontweight="bold")
    ax_a.set_xlabel("Biological Group", fontsize=10, fontweight="bold")
    ax_a.set_ylabel("SA-β-gal-Positive Burden (Attention Weighted)", fontsize=10, fontweight="bold")
    ax_a.grid(True, linestyle="--", alpha=0.5)
    _add_panel_tag(ax_a, "a", x=-0.11)

    # Panels b & c: Real OOF Cell-Level Attention Overlays on Bright-Field Micrographs
    vmax_attn = 2.5
    cmap_name = "YlOrRd"
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=vmax_attn), cmap=matplotlib.colormaps[cmap_name])
    sm.set_array([])

    if cell_att_csv.exists() and morph_cp_csv.exists():
        df_att = pd.read_csv(cell_att_csv)
        df_cp = pd.read_csv(morph_cp_csv)

        rep_specs = [
            (grid[0, 1], "b", "Control", "HEALTHY CHOINDRO 10X", cfg.CONTROL_DIR / "HEALTHY CHOINDRO 10X.tif", "Control Attention Map"),
            (grid[1, 0], "c", "Senescent", "Image_984", cfg.SENESCENT_DIR / "Image_984.tif", "Senescent Attention Map"),
        ]
        for grid_slot, tag, grp_name, stem, img_path, title_prefix in rep_specs:
            ax_img = fig.add_subplot(grid_slot)
            img_rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            contours_by_id = _extract_matched_cell_contours(stem, grp_name, img_rgb.shape[:2], df_cp)
            df_f = df_att[df_att["image"] == stem]
            burden_val = float(df_f["contrib"].sum())
            overlay_rgb = _render_cell_attention_overlay(
                img_rgb, contours_by_id, df_f, cmap_name=cmap_name, vmax=vmax_attn
            )
            ax_img.imshow(overlay_rgb)
            ax_img.axis("off")
            ax_img.set_title(
                f"{title_prefix} (n={len(df_f)} cells, Burden={burden_val:.3f})",
                fontsize=10.5, fontweight="bold", pad=10,
            )
            cbar = fig.colorbar(sm, ax=ax_img, fraction=0.036, pad=0.025)
            cbar.set_label(r"Cell Burden Contrib. ($N \cdot \alpha_i \cdot p_i^{\mathrm{sen}}$)", fontsize=8.5, fontweight="bold")
            cbar.ax.tick_params(labelsize=8)
            _add_panel_tag(ax_img, tag, x=-0.06, y=1.10)

    # Panel d: MIL PR Curve
    ax_d = fig.add_subplot(grid[1, 1])
    prec, rec, _ = precision_recall_curve(df_oof["true_label"], df_oof["prob_senescent"])
    ap = average_precision_score(df_oof["true_label"], df_oof["prob_senescent"])
    ax_d.plot(rec, prec, color="#e91e63", lw=2.5, label=f"PR-AUC = {ap:.3f}")
    ax_d.set_title("Attention-MIL Precision-Recall (OOF) (seed 42)", fontsize=11, fontweight="bold")
    ax_d.set_xlabel("Recall", fontsize=10, fontweight="bold")
    ax_d.set_ylabel("Precision", fontsize=10, fontweight="bold")
    ax_d.legend(loc="lower left")
    ax_d.grid(True, linestyle="--", alpha=0.5)
    _add_panel_tag(ax_d, "d")

    fig.savefig(out_dir / "Figure4.png", dpi=TARGET_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    logger.info("Figure 4 saved.")


# =============================================================================
# FIGURE 5: Statistical Validation of Attention-MIL Group Differentiation
# =============================================================================
def make_figure5(out_dir: Path):
    logger.info("Generating Figure 5 (Statistical Validation of Burden)...")
    burden_csv = cfg.PROPOSED_OUTPUT / "AttentionMIL" / "senescence_burden_per_field.csv"
    if not burden_csv.exists():
        logger.warning(f"Burden CSV missing: {burden_csv}")
        return
    
    df = pd.read_csv(burden_csv)
    df["Class"] = df["true_label"].map({0: "Control", 1: "Senescent"})
    control = df[df["true_label"] == 0]
    senescent = df[df["true_label"] == 1]
    
    b_ctrl = control["senescence_burden"].values
    b_sen = senescent["senescence_burden"].values
    U_b, p_b = stats.mannwhitneyu(b_sen, b_ctrl, alternative="two-sided")
    pooled_std_b = np.sqrt(((len(b_ctrl)-1)*b_ctrl.std(ddof=1)**2 + (len(b_sen)-1)*b_sen.std(ddof=1)**2) / (len(b_ctrl)+len(b_sen)-2))
    d_b = (b_sen.mean() - b_ctrl.mean()) / pooled_std_b
    
    p_ctrl = control["prob_senescent"].values
    p_sen = senescent["prob_senescent"].values
    U_p, p_p = stats.mannwhitneyu(p_sen, p_ctrl, alternative="two-sided")
    pooled_std_p = np.sqrt(((len(p_ctrl)-1)*p_ctrl.std(ddof=1)**2 + (len(p_sen)-1)*p_sen.std(ddof=1)**2) / (len(p_ctrl)+len(p_sen)-2))
    d_p = (p_sen.mean() - p_ctrl.mean()) / pooled_std_p
    
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 6.0), facecolor="white")
    palette = {"Control": "#8bc34a", "Senescent": "#e91e63"}
    order_groups = ["Control", "Senescent"]
    
    # Panel a: SA-β-gal-Positive Burden
    sns.violinplot(x="Class", y="senescence_burden", hue="Class", data=df, order=order_groups,
                   palette=palette, inner=None, alpha=0.3, ax=ax_a, legend=False, cut=0)
    sns.boxplot(x="Class", y="senescence_burden", hue="Class", data=df, order=order_groups,
                palette=palette, width=0.25, ax=ax_a, legend=False,
                boxprops=dict(alpha=0.8), whiskerprops=dict(alpha=0.8),
                medianprops=dict(color="black", linewidth=2))
    np.random.seed(cfg.SEED)  # reproducible point jitter
    sns.stripplot(x="Class", y="senescence_burden", data=df, order=order_groups,
                  color="black", alpha=0.15, jitter=0.12, size=3, ax=ax_a)
    
    ax_a.set_xlabel("Biological Group", fontsize=12, fontweight="bold")
    ax_a.set_ylabel("SA-β-gal-Positive Burden\n(Attention-Weighted Cell Probability)", fontsize=11, fontweight="bold")
    ax_a.set_title("Continuous Field Senescence Burden (seed 42)", fontsize=12, fontweight="bold", pad=10)
    ax_a.grid(True, axis="y", linestyle="--", alpha=0.4)
    _add_panel_tag(ax_a, "a")
    
    y_max_b = df["senescence_burden"].max()
    bar_y = y_max_b + 0.06
    ax_a.plot([0, 0, 1, 1], [bar_y - 0.01, bar_y, bar_y, bar_y - 0.01], lw=1.5, color="black")
    p_str_b = "p < 0.001" if p_b < 0.001 else f"p = {p_b:.4f}"
    ax_a.text(0.5, bar_y + 0.01, f"{_stars(p_b)}\n{p_str_b}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    
    stats_text_a = (f"Control: {b_ctrl.mean():.3f} ± {b_ctrl.std(ddof=1):.3f} (n={len(b_ctrl)})\n"
                    f"Senescent: {b_sen.mean():.3f} ± {b_sen.std(ddof=1):.3f} (n={len(b_sen)})\n"
                    f"U = {U_b:,.0f}, Cohen's d = {d_b:.2f}")
    ax_a.text(0.02, 0.02, stats_text_a, transform=ax_a.transAxes, fontsize=8.5,
              verticalalignment="bottom", fontfamily="monospace",
              bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="lightgray", alpha=0.9))
    ax_a.set_ylim(None, bar_y + 0.12)
    
    # Panel b: Bag-Level Predicted Probability
    sns.violinplot(x="Class", y="prob_senescent", hue="Class", data=df, order=order_groups,
                   palette=palette, inner=None, alpha=0.3, ax=ax_b, legend=False, cut=0)
    sns.boxplot(x="Class", y="prob_senescent", hue="Class", data=df, order=order_groups,
                palette=palette, width=0.25, ax=ax_b, legend=False,
                boxprops=dict(alpha=0.8), whiskerprops=dict(alpha=0.8),
                medianprops=dict(color="black", linewidth=2))
    np.random.seed(cfg.SEED)  # reproducible point jitter
    sns.stripplot(x="Class", y="prob_senescent", data=df, order=order_groups,
                  color="black", alpha=0.15, jitter=0.12, size=3, ax=ax_b)
    
    ax_b.set_xlabel("Biological Group", fontsize=12, fontweight="bold")
    ax_b.set_ylabel("Bag-Level Predicted Probability\n(Senescent Class)", fontsize=11, fontweight="bold")
    ax_b.set_title("Bag-Level Classification Probability (seed 42)", fontsize=12, fontweight="bold", pad=10)
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.4)
    _add_panel_tag(ax_b, "b")
    
    y_max_p = df["prob_senescent"].max()
    bar_y_p = min(y_max_p + 0.06, 1.08)
    ax_b.plot([0, 0, 1, 1], [bar_y_p - 0.01, bar_y_p, bar_y_p, bar_y_p - 0.01], lw=1.5, color="black")
    p_str_p = "p < 0.001" if p_p < 0.001 else f"p = {p_p:.4f}"
    ax_b.text(0.5, bar_y_p + 0.01, f"{_stars(p_p)}\n{p_str_p}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    
    stats_text_b = (f"Control: {p_ctrl.mean():.3f} ± {p_ctrl.std(ddof=1):.3f} (n={len(p_ctrl)})\n"
                    f"Senescent: {p_sen.mean():.3f} ± {p_sen.std(ddof=1):.3f} (n={len(p_sen)})\n"
                    f"U = {U_p:,.0f}, Cohen's d = {d_p:.2f}")
    ax_b.text(0.02, 0.02, stats_text_b, transform=ax_b.transAxes, fontsize=8.5,
              verticalalignment="bottom", fontfamily="monospace",
              bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="lightgray", alpha=0.9))
    ax_b.set_ylim(-0.05, bar_y_p + 0.12)
    
    fig.tight_layout()
    fig.savefig(out_dir / "Figure5.png", dpi=TARGET_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    logger.info("Figure 5 saved.")


# =============================================================================
# FIGURE 6: Benchmark Model Comparison Curves
# =============================================================================
def make_figure6(out_dir: Path):
    logger.info("Generating Figure 6 (Benchmark Comparisons)...")
    models_config = [
        ("SVM_Linear",      cfg.CLASSICAL_OUTPUT / "SVM_Linear" / "oof_predictions.csv"),
        ("SVM_RBF",         cfg.CLASSICAL_OUTPUT / "SVM_RBF" / "oof_predictions.csv"),
        ("RandomForest",    cfg.CLASSICAL_OUTPUT / "RandomForest" / "oof_predictions.csv"),
        ("ResNet18",        cfg.DEEP_OUTPUT / "ResNet18" / "oof_predictions.csv"),
        ("EfficientNetB0",  cfg.DEEP_OUTPUT / "EfficientNetB0" / "oof_predictions.csv"),
        ("DINOv2_Probe",    cfg.DEEP_OUTPUT / "DINOv2_Probe" / "oof_predictions.csv"),
        ("SenesFuseNet",    cfg.PROPOSED_OUTPUT / "MorphoFusionNet" / "oof_predictions.csv"),
        ("AttentionMIL",    cfg.PROPOSED_OUTPUT / "AttentionMIL" / "oof_predictions.csv"),
    ]
    
    fig = plt.figure(figsize=(16, 12), facecolor="white")
    grid = plt.GridSpec(2, 2, hspace=0.35, wspace=0.25)
    colors = sns.color_palette("husl", len(models_config))
    
    # Panel a: Combined PR curves
    ax_a = fig.add_subplot(grid[0, 0])
    for i, (name, path) in enumerate(models_config):
        if not path.exists(): continue
        df = pd.read_csv(path)
        prec, rec, _ = precision_recall_curve(df["true_label"], df["prob_senescent"])
        ap = average_precision_score(df["true_label"], df["prob_senescent"])
        ax_a.plot(rec, prec, color=colors[i], lw=2, label=f"{name} (AP={ap:.3f})")
        
    ax_a.set_xlabel("Recall", fontsize=10, fontweight="bold")
    ax_a.set_ylabel("Precision", fontsize=10, fontweight="bold")
    ax_a.set_title("Precision-Recall Curves (OOF, seed 42)", fontsize=12, fontweight="bold")
    ax_a.legend(loc="lower left", fontsize=8.5, frameon=True, edgecolor="lightgray")
    ax_a.grid(True, linestyle="--", alpha=0.5)
    _add_panel_tag(ax_a, "a")

    # Panel b: all 5 seeds, matching the results table.
    # MCC = pooled out-of-fold MCC averaged over seeds, error bar = 95% group-
    # bootstrap interval, dots = individual seeds.  PR-AUC = mean ± SD over seeds.
    ax_b = fig.add_subplot(grid[:, 1])
    summ_dir = cfg.RESULTS_DIR.parent / "summary"
    paper_name = {"SVM_Linear": "SVM-Linear", "SVM_RBF": "SVM-RBF", "RandomForest": "Random Forest",
                  "ResNet18": "ResNet-18", "EfficientNetB0": "EfficientNet-B0",
                  "DINOv2_Probe": "DINOv2 probe", "SenesFuseNet": "SenesFuseNet",
                  "AttentionMIL": "Attention-MIL"}
    per_seed = pd.read_csv(summ_dir / "pooled_metrics_per_seed.csv")
    boot = pd.read_csv(summ_dir / "group_bootstrap.csv").set_index("model")
    names = [paper_name[n] for n, _ in models_config if paper_name[n] in boot.index]
    x = np.arange(len(names))
    width = 0.35
    mcc_pt = np.array([boot.loc[n, "mcc"] for n in names])
    mcc_err = np.array([[mcc_pt[i] - boot.loc[n, "ci_low"], boot.loc[n, "ci_high"] - mcc_pt[i]]
                        for i, n in enumerate(names)]).T
    pr_mean = np.array([per_seed[per_seed.model == n].pr_auc.mean() for n in names])
    pr_sd = np.array([per_seed[per_seed.model == n].pr_auc.std(ddof=1) for n in names])
    ax_b.bar(x - width/2, mcc_pt, width, yerr=mcc_err, label="MCC (95% group-bootstrap interval)",
             color="#3b5998", capsize=4, error_kw={"alpha": 0.7})
    for i, n in enumerate(names):
        v = per_seed[per_seed.model == n].mcc.values
        ax_b.scatter(np.full(len(v), x[i] - width/2), v, s=12, color="black", zorder=3,
                     label="MCC, individual seeds" if i == 0 else None)
    ax_b.bar(x + width/2, pr_mean, width, yerr=pr_sd, label="PR-AUC (mean ± SD over seeds)",
             color="#8b9dc3", capsize=4, error_kw={"alpha": 0.7})

    ax_b.set_ylabel("Metric Value", fontsize=10, fontweight="bold")
    ax_b.set_ylim(0, 1.05)
    ax_b.set_title("Cross-Validation Performance (5 seeds, pooled out-of-fold)", fontsize=12, fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax_b.legend(loc="lower left", fontsize=8.5)
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.5)
    _add_panel_tag(ax_b, "b")

    # Panel c: Combined ROC curves
    ax_c = fig.add_subplot(grid[1, 0])
    for i, (name, path) in enumerate(models_config):
        if not path.exists(): continue
        df = pd.read_csv(path)
        fpr, tpr, _ = roc_curve(df["true_label"], df["prob_senescent"])
        auc = roc_auc_score(df["true_label"], df["prob_senescent"])
        ax_c.plot(fpr, tpr, color=colors[i], lw=2, label=f"{name} (AUC={auc:.3f})")
        
    ax_c.plot([0, 1], [0, 1], "--", color="gray", alpha=0.7)
    ax_c.set_xlabel("False Positive Rate", fontsize=10, fontweight="bold")
    ax_c.set_ylabel("True Positive Rate", fontsize=10, fontweight="bold")
    ax_c.set_title("ROC Curves (OOF, seed 42)", fontsize=12, fontweight="bold")
    ax_c.legend(loc="lower right", fontsize=8.5, frameon=True, edgecolor="lightgray")
    ax_c.grid(True, linestyle="--", alpha=0.5)
    _add_panel_tag(ax_c, "c")

    fig.savefig(out_dir / "Figure6.png", dpi=TARGET_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    logger.info("Figure 6 saved.")


# =============================================================================
# FIGURE 7: Feature Importance Plot
# =============================================================================
def make_figure7(out_dir: Path):
    logger.info("Generating Figure 7 (Feature Importance)...")
    X, y, groups, feature_names = load_morphology_csv(cfg.MORPHOLOGY_OUTPUT / "combined_morphology_cellpose.csv")
    
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=cfg.SEED, n_jobs=-1)
    rf.fit(X, y)
    
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    top_n = 15
    top_indices = indices[:top_n]
    top_importances = importances[top_indices]
    top_names = [feature_names[i] for i in top_indices]
    
    clean_names = []
    for name in top_names:
        clean = name.replace("_", " ").replace("nan", "").strip()
        clean_names.append(clean)
        
    fig, ax = plt.subplots(figsize=(10, 6.0), facecolor="white")
    sns.barplot(x=top_importances, y=clean_names, hue=clean_names, palette="viridis", ax=ax, legend=False)
    ax.set_xlabel("Relative Importance (Gini)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Morphological / Textural Feature", fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    
    fig.savefig(out_dir / "Figure7.png", dpi=TARGET_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    logger.info("Figure 7 saved.")


# =============================================================================
# FIGURE 8: t-SNE Embedding Space Visualization
# =============================================================================
def make_figure8(out_dir: Path):
    logger.info("Generating Figure 8 (t-SNE Embedding)...")
    X, y, groups, feature_names = load_morphology_csv(cfg.MORPHOLOGY_OUTPUT / "combined_morphology_cellpose.csv")
    X_scaled = StandardScaler().fit_transform(X)
    
    import threadpoolctl
    class DummyLimits:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
    threadpoolctl.threadpool_limits = DummyLimits

    try:
        tsne = TSNE(n_components=2, perplexity=30, random_state=cfg.SEED, max_iter=1000)
    except TypeError:
        tsne = TSNE(n_components=2, perplexity=30, random_state=cfg.SEED, n_iter=1000)
    X_tsne = tsne.fit_transform(X_scaled)
    
    df_tsne = pd.DataFrame({
        "t-SNE 1": X_tsne[:, 0],
        "t-SNE 2": X_tsne[:, 1],
        "Class": pd.Series(y).map({0: "Control", 1: "Senescent"})
    })
    
    fig, ax = plt.subplots(figsize=(8, 6.5), facecolor="white")
    palette_map = {"Control": "#8bc34a", "Senescent": "#e91e63"}
    sns.scatterplot(
        x="t-SNE 1", y="t-SNE 2", hue="Class", style="Class", data=df_tsne,
        hue_order=["Control", "Senescent"], style_order=["Control", "Senescent"],
        palette=palette_map, alpha=0.7, edgecolors="none", s=50, ax=ax
    )
    ax.set_xlabel("t-SNE Coordinate 1", fontsize=11, fontweight="bold")
    ax.set_ylabel("t-SNE Coordinate 2", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", frameon=True, edgecolor="lightgray")
    
    fig.savefig(out_dir / "Figure8.png", dpi=TARGET_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    logger.info("Figure 8 saved.")


# =============================================================================
# FIGURE 9: Cross-Validation Fold Stability Bands
# =============================================================================
def make_figure9(out_dir: Path):
    logger.info("Generating Figure 9 (CV Fold Stability Bands)...")
    oof_csv = cfg.PROPOSED_OUTPUT / "MorphoFusionNet" / "oof_predictions.csv"
    if not oof_csv.exists():
        logger.warning("SenesFuseNet OOF csv missing. Skipping Figure 9.")
        return
        
    df_pred = pd.read_csv(oof_csv)
    X, y, groups, _, images = load_morphology_csv(
        cfg.MORPHOLOGY_OUTPUT / "combined_morphology_cellpose.csv", return_images=True)
    cv = make_cv()
    
    df_pred["stem"] = df_pred["image"].apply(lambda x: Path(x).stem)
    stem_to_fold = {}
    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y, groups)):
        for idx in val_idx:
            stem_to_fold[images[idx]] = fold_idx
            
    df_pred["fold"] = df_pred["stem"].map(stem_to_fold)
    
    mean_fpr = np.linspace(0, 1, 100)
    mean_recall = np.linspace(0, 1, 100)
    tprs, precs = [], []
    
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(15, 6), facecolor="white")
    
    for fold in range(cfg.NUM_FOLDS):
        df_fold = df_pred[df_pred["fold"] == fold]
        if len(df_fold) == 0: continue
        
        fpr, tpr, _ = roc_curve(df_fold["true_label"], df_fold["prob_senescent"])
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        
        prec, rec, _ = precision_recall_curve(df_fold["true_label"], df_fold["prob_senescent"])
        precs.append(np.interp(mean_recall, rec[::-1], prec[::-1]))
        
        ax_roc.plot(fpr, tpr, alpha=0.3, label=f"Fold {fold+1}")
        ax_pr.plot(rec, prec, alpha=0.3, label=f"Fold {fold+1}")
        
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    std_tpr = np.std(tprs, axis=0)
    tprs_upper = np.minimum(mean_tpr + std_tpr, 1.0)
    tprs_lower = np.maximum(mean_tpr - std_tpr, 0.0)
    
    ax_roc.plot(mean_fpr, mean_tpr, color="#e91e63", lw=2, label="Mean ROC")
    ax_roc.fill_between(mean_fpr, tprs_lower, tprs_upper, color="#e91e63", alpha=0.15, label="±1 SD")
    ax_roc.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5)
    ax_roc.set_title("SenesFuseNet ROC Fold Stability (seed 42)", fontsize=11, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate", fontsize=10, fontweight="bold")
    ax_roc.set_ylabel("True Positive Rate", fontsize=10, fontweight="bold")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(True, linestyle="--", alpha=0.4)
    _add_panel_tag(ax_roc, "a")
    
    mean_prec = np.mean(precs, axis=0)
    std_prec = np.std(precs, axis=0)
    precs_upper = np.minimum(mean_prec + std_prec, 1.0)
    precs_lower = np.maximum(mean_prec - std_prec, 0.0)
    
    ax_pr.plot(mean_recall, mean_prec, color="#2196f3", lw=2, label="Mean PR")
    ax_pr.fill_between(mean_recall, precs_lower, precs_upper, color="#2196f3", alpha=0.15, label="±1 SD")
    ax_pr.set_title("SenesFuseNet PR Fold Stability (seed 42)", fontsize=11, fontweight="bold")
    ax_pr.set_xlabel("Recall", fontsize=10, fontweight="bold")
    ax_pr.set_ylabel("Precision", fontsize=10, fontweight="bold")
    ax_pr.legend(loc="lower left")
    ax_pr.grid(True, linestyle="--", alpha=0.4)
    _add_panel_tag(ax_pr, "b")
    
    fig.savefig(out_dir / "Figure9.png", dpi=TARGET_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    logger.info("Figure 9 saved.")


# =============================================================================
# FIGURE 10: Detailed Architectural Schematics
# =============================================================================

def _gate_label() -> str:
    """Mean SenesFuseNet gate shares from the run outputs."""
    csv = cfg.PROPOSED_OUTPUT / "MorphoFusionNet" / "oof_predictions.csv"
    if not csv.exists():
        return "Modality Gating Weights"
    d = pd.read_csv(csv)
    return (f"Modality Gating Weights\nImage: {100 * d.gate_image.mean():.1f}%  |  "
            f"Morphology: {100 * d.gate_morph.mean():.1f}%")

def make_figure10(out_dir: Path):
    logger.info("Generating Figure 10 (Architectural Schematics)...")
    
    def add_box(ax, x, y, w, h, text, color, edge_color, fontsize=10, text_color="black"):
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.3",
                                     facecolor=color, edgecolor=edge_color, lw=2, zorder=2)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fontsize, 
                color=text_color, fontweight="bold", zorder=3, wrap=True)

    def draw_arrow(ax, x1, y1, x2, y2, color="#34495e", style="->"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, lw=2, color=color), zorder=1)

    try:
        ctrl_p = cfg.CONTROL_DIR / "HEALTHY CHOINDRO 10X 2.tif"
        img_c = cv2.imread(str(ctrl_p), cv2.IMREAD_GRAYSCALE)
        crop_c = img_c[img_c.shape[0]//2-250:img_c.shape[0]//2+250, img_c.shape[1]//2-250:img_c.shape[1]//2+250]
    except Exception:
        crop_c = np.zeros((500,500))
        
    fig = plt.figure(figsize=(22, 14.5), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 22)
    ax.set_ylim(-1.5, 14.0)
    ax.axis("off")
    
    # Left Column: SenesFuseNet
    box_panel1 = patches.FancyBboxPatch((0.5, 1.5), 10.0, 11.5, boxstyle="round,pad=0.2,rounding_size=0.3",
                                        facecolor="#f4f6f7", edgecolor="#bdc3c7", lw=2, zorder=0)
    ax.add_patch(box_panel1)
    ax.text(1.2, 12.3, "a", fontsize=20, fontweight="bold", color="#1a252f")
    ax.text(5.5, 12.2, "SenesFuseNet (Gated Multimodal Fusion)", ha="center", fontsize=15, fontweight="bold")
    
    add_box(ax, 4.0, 10.3, 3.0, 1.0, "Input Image Field\n(224x224x3)", "#ebedef", "#7f8c8d", 11)
    ax_img1 = fig.add_axes([0.13, 0.77, 0.07, 0.07])
    ax_img1.imshow(crop_c, cmap="gray")
    ax_img1.axis("off")
    
    draw_arrow(ax, 5.5, 10.3, 3.0, 9.6) 
    draw_arrow(ax, 5.5, 10.3, 8.0, 9.6) 
    
    # Image Stream
    add_box(ax, 1.0, 5.5, 4.0, 3.9, "", "#d6eaf8", "#2980b9")
    ax.text(3.0, 8.9, "Image Stream (DINOv2 ViT)", ha="center", fontsize=11, fontweight="bold", color="#154360")
    add_box(ax, 1.5, 7.8, 3.0, 0.8, "Patching & Tokenization", "#aed6f1", "#1b4f72")
    draw_arrow(ax, 3.0, 7.8, 3.0, 7.3)
    add_box(ax, 1.5, 6.5, 3.0, 0.8, "Transformer Backbone", "#85c1e9", "#1b4f72")
    draw_arrow(ax, 3.0, 6.5, 3.0, 6.0)
    add_box(ax, 1.5, 5.7, 3.0, 0.6, "CLS Token (384-d)", "#5dade2", "#1b4f72", 9)
    
    # Morph Stream
    add_box(ax, 6.0, 5.5, 4.0, 3.9, "", "#d5f5e3", "#27ae60")
    ax.text(8.0, 8.9, "Morphology Stream", ha="center", fontsize=11, fontweight="bold", color="#145a32")
    add_box(ax, 6.5, 7.8, 3.0, 0.8, "Cellpose cyto2\nSegmentation & Masking", "#a3e4d7", "#0e6655")
    draw_arrow(ax, 8.0, 7.8, 8.0, 7.3)
    add_box(ax, 6.5, 6.5, 3.0, 0.8, "Morphological Descriptors\n(14 Features Aggregated)", "#76d7c4", "#0e6655")
    draw_arrow(ax, 8.0, 6.5, 8.0, 6.0)
    add_box(ax, 6.5, 5.7, 3.0, 0.6, "MLP Projection (128-d)", "#48c9b0", "#0e6655", 9)
    
    # Gated Fusion
    draw_arrow(ax, 3.0, 5.5, 4.5, 4.5)
    draw_arrow(ax, 8.0, 5.5, 6.5, 4.5)
    add_box(ax, 2.3, 1.9, 6.4, 2.6, "", "#fadbd8", "#c0392b")
    ax.text(5.5, 4.15, "Gated Fusion Module", ha="center", fontsize=11, fontweight="bold", color="#78281f")
    add_box(ax, 2.7, 2.9, 5.6, 0.9, _gate_label(), "#f5b7b1", "#922b21", 9.5)
    draw_arrow(ax, 5.5, 2.9, 5.5, 2.5)
    add_box(ax, 2.7, 2.05, 5.6, 0.45, "Weighted Fusion (Eq. 1)", "#f1948a", "#922b21", 9)
    
    # Classifier Head
    draw_arrow(ax, 5.5, 1.9, 5.5, 1.4)
    add_box(ax, 3.5, 0.6, 4.0, 0.8, "Classifier Head\np(Senescence)", "#e8daef", "#8e44ad", 11)
    
    # Right Column: Attention-MIL
    box_panel2 = patches.FancyBboxPatch((11.5, 1.5), 10.0, 11.5, boxstyle="round,pad=0.2,rounding_size=0.3",
                                        facecolor="#f4f6f7", edgecolor="#bdc3c7", lw=2, zorder=0)
    ax.add_patch(box_panel2)
    ax.text(12.2, 12.3, "b", fontsize=20, fontweight="bold", color="#1a252f")
    ax.text(16.5, 12.2, "Attention-MIL (Multiple-Instance Learning)", ha="center", fontsize=15, fontweight="bold")
    
    add_box(ax, 15.0, 10.3, 3.0, 1.0, "Input Bag of Cells\n(N single cells)", "#ebedef", "#7f8c8d", 11)
    ax_img2 = fig.add_axes([0.62, 0.77, 0.07, 0.07])
    ax_img2.imshow(crop_c, cmap="gray")
    ax_img2.axis("off")
    
    draw_arrow(ax, 16.5, 10.3, 16.5, 9.6)
    
    # Instance Extractor
    add_box(ax, 12.8, 7.0, 7.4, 2.4, "", "#fcf3cf", "#f1c40f")
    ax.text(16.5, 8.95, "Instance Feature Extraction", ha="center", fontsize=11, fontweight="bold", color="#7d6608")
    for i in range(3):
        add_box(ax, 13.2 + i*1.4, 1.25, 1.0, 7.4, f"Cell {i+1}\n(14-d)", "#f9e79f", "#b7950b", 9)
    ax.text(17.8, 7.85, "...", fontsize=20, fontweight="bold", ha="center")
    add_box(ax, 18.3, 7.4, 1.4, 1.0, "Cell N\n(14-d)", "#f9e79f", "#b7950b", 9)
    draw_arrow(ax, 16.5, 7.0, 16.5, 6.3)
    
    # Gated Attention Pooling
    add_box(ax, 12.8, 3.0, 7.4, 3.1, "", "#fad7a1", "#e67e22")
    ax.text(16.5, 5.75, "Gated Attention Pooling (Eq. 2)", ha="center", fontsize=11, fontweight="bold", color="#7e5109")
    add_box(ax, 13.3, 4.6, 6.4, 0.8, "Attention Network (U & V)", "#f5cba7", "#ca6f1e", 10)
    draw_arrow(ax, 16.5, 4.6, 16.5, 4.2)
    add_box(ax, 13.3, 3.4, 6.4, 0.8, r"Softmax Attention Weights ($\alpha_1 ... \alpha_N$)", "#edbb99", "#ba4a00", 10)
    draw_arrow(ax, 16.5, 3.0, 16.5, 2.5)
    
    # Bag Representation & Head
    add_box(ax, 14.2, 1.75, 4.6, 0.7, "Weighted Bag Representation", "#e5e8e8", "#7f8c8d", 10)
    draw_arrow(ax, 16.5, 1.75, 16.5, 1.4)
    add_box(ax, 14.2, 0.6, 4.6, 0.8, "MIL Classifier & Burden\n(Eq. 3)", "#e8daef", "#8e44ad", 11)

    # Bottom Unifying Panel
    draw_arrow(ax, 5.5, 0.6, 5.5, -0.1)
    draw_arrow(ax, 16.5, 0.6, 16.5, -0.1)
    box_unified = patches.FancyBboxPatch((2.0, -1.2), 18.0, 1.1, boxstyle="round,pad=0.2,rounding_size=0.3",
                                        facecolor="#eaeded", edgecolor="#7f8c8d", lw=2, zorder=0)
    ax.add_patch(box_unified)
    ax.text(11.0, -0.65, "Parallel Model Evaluation & Benchmarking (grouped 5-fold CV, overlapping fields kept together, 5 repeats)", 
            ha="center", va="center", fontsize=11, fontweight="bold", color="#34495e")

    fig.savefig(out_dir / "Figure10.png", dpi=TARGET_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    logger.info("Figure 10 saved.")


# =============================================================================
# FIGURE 11: 6-Panel Cellpose Segmentation and Quality Control
# =============================================================================
def make_figure11(out_dir: Path):
    logger.info("Generating Figure 11 (6-Panel Cellpose QC)...")
    ctrl_path = cfg.CONTROL_DIR / "HEALTHY CHOINDRO 10X 2.tif"
    sen_path  = cfg.SENESCENT_DIR / "Image_984.tif"
    
    if not ctrl_path.exists() or not sen_path.exists():
        logger.warning(f"Dataset images for Figure 11 missing: {ctrl_path}, {sen_path}")
        return
        
    ctrl_rgb = cv2.cvtColor(cv2.imread(str(ctrl_path)), cv2.COLOR_BGR2RGB)
    sen_rgb  = cv2.cvtColor(cv2.imread(str(sen_path)), cv2.COLOR_BGR2RGB)

    logger.info("Running Cellpose cyto2 neural model on Control image...")
    ctrl_masks = _run_cellpose_model(ctrl_rgb)
    logger.info(f"  → {ctrl_masks.max()} instances detected in Control")
    
    logger.info("Running Cellpose cyto2 neural model on Senescent image...")
    sen_masks = _run_cellpose_model(sen_rgb)
    logger.info(f"  → {sen_masks.max()} instances detected in Senescent")

    ctrl_valid, ctrl_rej = _classify_cellpose_contours(ctrl_masks)
    sen_valid, sen_rej   = _classify_cellpose_contours(sen_masks)

    fig = plt.figure(figsize=(18, 11), facecolor="white")
    gs = gridspec.GridSpec(2, 3, wspace=0.05, hspace=0.12,
                           left=0.04, right=0.98, top=0.91, bottom=0.02)

    # Row labels
    fig.text(0.015, 0.70, "Control", fontsize=14, fontweight="bold", rotation=90, va="center", ha="center", color="#2e7d32")
    fig.text(0.015, 0.25, "Senescent", fontsize=14, fontweight="bold", rotation=90, va="center", ha="center", color="#c62828")

    # Column titles
    col_titles = ["Original Bright-Field", "Cellpose Instance Mask", "Size-Filtered Contour QC"]
    for j, title in enumerate(col_titles):
        fig.text(0.04 + (j * 0.315) + 0.155, 0.94, title, fontsize=13, fontweight="bold", ha="center", va="bottom")

    panels = [
        ("a", ctrl_rgb, None),
        ("b", _colored_mask_overlay(ctrl_rgb, ctrl_masks), None),
        ("c", _contour_overlay(ctrl_rgb, ctrl_valid, ctrl_rej), (ctrl_valid, ctrl_rej)),
        ("d", sen_rgb, None),
        ("e", _colored_mask_overlay(sen_rgb, sen_masks), None),
        ("f", _contour_overlay(sen_rgb, sen_valid, sen_rej), (sen_valid, sen_rej)),
    ]

    for idx, (label, img, contour_info) in enumerate(panels):
        row, col = divmod(idx, 3)
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(img)
        ax.axis("off")
        
        # Position subpanel tag outside at top-left of each image
        ax.text(0.01, 1.02, label, transform=ax.transAxes, fontsize=16, fontweight="bold",
                va="bottom", ha="left", color="#1a252f", fontfamily="sans-serif")

        if contour_info is not None:
            v, r = contour_info
            legend_els = [
                Line2D([0], [0], color="#00dc00", linewidth=2.5, label=f"Accepted  (n = {len(v)})"),
                Line2D([0], [0], color="#dc2828", linewidth=2.5, label=f"Rejected  (n = {len(r)})"),
            ]
            ax.legend(handles=legend_els, loc="lower left", fontsize=9, frameon=True,
                      facecolor="white", edgecolor="#999999", framealpha=0.92)

        if label in ("b", "e"):
            n_inst = ctrl_masks.max() if label == "b" else sen_masks.max()
            ax.text(0.98, 0.03, f"{n_inst} instances", transform=ax.transAxes, fontsize=10, fontweight="bold",
                    color="white", ha="right", va="bottom",
                    bbox=dict(facecolor="black", alpha=0.6, pad=3, edgecolor="none", boxstyle="round,pad=0.3"))

    fig.savefig(out_dir / "Figure11.png", dpi=TARGET_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    logger.info("Figure 11 saved.")


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Generate publication figures at 1000 DPI")
    parser.add_argument("--figures", nargs="+", type=int, default=list(range(1, 12)),
                        help="Figure numbers to generate (1-11). Default: all.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    
    paper_fig_dir = cfg.OUTPUT_DIR / "paper_figures"
    paper_fig_dir.mkdir(parents=True, exist_ok=True)
    
    builders = {
        1: make_figure1,
        2: make_figure2,
        3: make_figure3,
        4: make_figure4,
        5: make_figure5,
        6: make_figure6,
        7: make_figure7,
        8: make_figure8,
        9: make_figure9,
        10: make_figure10,
        11: make_figure11,
    }

    logger.info("=" * 80)
    logger.info(f"GENERATING FIGURES {args.figures} AT {TARGET_DPI} DPI")
    logger.info("=" * 80)

    for fig_num in args.figures:
        if fig_num in builders:
            builders[fig_num](paper_fig_dir)
    
    logger.info("=" * 80)
    logger.info(f"Publication figures saved to: {paper_fig_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
