"""
Cell segmentation and per-cell feature extraction (Cellpose cyto2).

Segments every image in Dataset/control and Dataset/senescence (cyto2, cell
diameter estimated per image by the cyto2 size model), keeps contours
with an area of 100-50,000 px², extracts the 14 shape and GLCM texture
descriptors per cell (common/segmentation.extract_cell_features), and writes

  Outputs/morphology/combined_morphology_cellpose.csv     one row per cell
  Outputs/Segmented_Images_Cellpose/<Control|Senescent>/<image>_overlay.png

The CSV is the input of every morphology-based model and of Attention-MIL;
the overlays are used by the attention-map figure.  Duplicate copies listed in
common/exclusions.py are segmented too and removed later by the data loaders.

Requires Cellpose 3.x (the cyto2 model):  pip install cellpose==3.1.0

Run from the folder that contains senescence_classifier/:
    python -m senescence_classifier.segment_cells
"""
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from senescence_classifier.common import config as cfg
from senescence_classifier.common.segmentation import extract_cell_features

logger = logging.getLogger("segment_cells")

FLOW_THRESHOLD = 0.6
CELLPROB_THRESHOLD = -1.0
MIN_AREA, MAX_AREA = 100, 50_000

OUT_CSV = cfg.MORPHOLOGY_OUTPUT / "combined_morphology_cellpose.csv"
OUT_IMG_DIR = cfg.OUTPUT_DIR / "Segmented_Images_Cellpose"


def run_pipeline():
    try:
        from cellpose import models
    except ImportError:
        sys.exit("Cellpose is not installed: pip install cellpose==3.1.0")
    import torch

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    use_gpu = torch.cuda.is_available()
    logger.info(f"Loading Cellpose model (cyto2 with its size model, GPU={use_gpu})...")
    # models.Cellpose (not CellposeModel) so that diameter=None estimates the cell
    # diameter of each image with the cyto2 size model, as for the paper's features
    model = models.Cellpose(gpu=use_gpu, model_type="cyto2")

    all_rows = []
    for label_name, img_dir in [("Control", cfg.CONTROL_DIR), ("Senescent", cfg.SENESCENT_DIR)]:
        (OUT_IMG_DIR / label_name).mkdir(parents=True, exist_ok=True)
        img_files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in cfg.IMG_EXTENSIONS)
        for img_path in img_files:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                logger.warning(f"Could not read {img_path.name}; skipped")
                continue
            img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            masks, _, _, _ = model.eval(img_rgb, diameter=None, channels=[0, 0],
                                     flow_threshold=FLOW_THRESHOLD,
                                     cellprob_threshold=CELLPROB_THRESHOLD)

            valid_contours = []
            for cell_id in np.unique(masks):
                if cell_id == 0:
                    continue
                single = np.zeros(masks.shape, dtype=np.uint8)
                single[masks == cell_id] = 255
                cnts, _ = cv2.findContours(single, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                valid_contours += [c for c in cnts if MIN_AREA <= cv2.contourArea(c) <= MAX_AREA]

            rows = []
            for i, cnt in enumerate(valid_contours, start=1):
                feats = extract_cell_features(cnt, img_gray)
                if feats is not None:
                    feats.update({"Cell_ID": i, "Image": img_path.stem, "Group": label_name})
                    rows.append(feats)
            all_rows += rows

            # contour overlay (read back by the attention-map figure to match cells to Cell_IDs)
            fig, ax = plt.subplots(figsize=(img_bgr.shape[1] / 100, img_bgr.shape[0] / 100), dpi=100)
            ax.imshow(img_rgb)
            color = "#00FF00" if label_name == "Control" else "#FF0000"
            for cnt in valid_contours:
                c = cnt.squeeze()
                if c.ndim == 2:
                    c = np.vstack((c, c[0]))
                    ax.plot(c[:, 0], c[:, 1], color=color, linewidth=1.5)
            ax.axis("off")
            plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
            plt.margins(0, 0)
            fig.savefig(OUT_IMG_DIR / label_name / f"{img_path.stem}_overlay.png",
                        dpi=600, bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            logger.info(f"{label_name}: {img_path.name}: {len(rows)} cells")

    pd.DataFrame(all_rows).to_csv(OUT_CSV, index=False)
    logger.info(f"Saved {len(all_rows)} cells to {OUT_CSV}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    run_pipeline()
