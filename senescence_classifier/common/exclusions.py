"""
Data-integrity rules applied to every model.

1. EXACT COPIES (control folder).  22 control files are byte-identical copies
   of only 8 distinct images.  Copies in different CV folds would put test
   images into training.  We keep the lowest-numbered file of each set and
   drop the other 14, leaving 82 unique control fields (478 images in total).

2. OVERLAPPING FIELDS.  Some fields were photographed more than once with
   partially overlapping views.  Overlapping image pairs were found by image
   registration (phase correlation, and keypoint matching with RANSAC), and
   each match was confirmed by normalized cross-correlation of the aligned
   images.  All images connected by an overlap share one CV group
   (``field_groups.csv``), so the same cells never appear on both the training
   and the test side of a split.  This gives 161 independent groups.

Run ``python -m senescence_classifier.common.exclusions`` from the folder that
contains senescence_classifier/ to re-check both rules against the image files.
"""
from __future__ import annotations

import csv
from pathlib import Path

# dropped copy -> kept original, with the shared MD5 of the file contents
DUPLICATE_COPIES = {
    # md5 1b92e267a8e06db02513860cc5da61e1
    "Image_10": "Image_7",
    # md5 0aaaf9258e2e42c83a7882232f8116da
    "Image_11": "Image_8",
    # md5 a17b5031717cd9a32d6b4801d3a897b4
    "Image_26": "Image_12",
    # md5 6be805e283a23c2fd584b6afd6892581
    "Image_25": "Image_22", "Image_69": "Image_22",
    # md5 d3f391bfaae38a73c2f42db7f777f6e3
    "Image_36": "Image_23", "Image_39": "Image_23",
    # md5 0d6e459bed63136d4df86e0885818511
    "Image_28": "Image_24", "Image_37": "Image_24", "Image_70": "Image_24",
    # md5 30ef0c218ff1ca2488d102d25b1b811f
    "Image_68": "Image_30", "Image_72": "Image_30",
    # md5 6ae965f71411b8279037efecb240f867
    "Image_61": "Image_38", "Image_71": "Image_38",
}

# image stem -> CV group for images that share cells with another image;
# every image not listed is its own group
_GROUPS_CSV = Path(__file__).with_name("field_groups.csv")


def _load_groups() -> dict[str, str]:
    with open(_GROUPS_CSV, newline="") as f:
        return {r["image"]: r["field_group"] for r in csv.DictReader(f)}


FIELD_GROUPS = _load_groups()


def excluded_stems() -> set[str]:
    """Image stems (file names without extension) left out of every model."""
    return set(DUPLICATE_COPIES)


def is_excluded(stem: str) -> bool:
    return str(stem).strip() in excluded_stems()


def field_group(stem: str) -> str:
    """CV group key: images that share cells share one group."""
    stem = str(stem).strip()
    return FIELD_GROUPS.get(stem, stem)


def _self_check() -> None:
    import hashlib
    from . import config as cfg

    def md5(stem, folder):
        p = next(folder.glob(stem + ".*"))
        return hashlib.md5(p.read_bytes()).hexdigest()

    for copy, kept in DUPLICATE_COPIES.items():
        assert md5(copy, cfg.CONTROL_DIR) == md5(kept, cfg.CONTROL_DIR), copy

    # no other exact copies anywhere in the kept data
    seen = {}
    for folder in (cfg.CONTROL_DIR, cfg.SENESCENT_DIR):
        for p in folder.iterdir():
            if p.suffix.lower() in cfg.IMG_EXTENSIONS and not is_excluded(p.stem):
                h = hashlib.md5(p.read_bytes()).hexdigest()
                assert h not in seen, f"undocumented copy: {p.name} = {seen[h]}"
                seen[h] = p.stem

    # every grouped image exists and is kept
    missing = set(FIELD_GROUPS) - set(seen.values())
    assert not missing, f"field_groups.csv lists images not in the kept data: {sorted(missing)[:5]}"
    n_groups = len({field_group(s) for s in seen.values()})
    # guard against a missing / outdated field_groups.csv
    expected = (478, 161)
    assert (len(seen), n_groups) == expected, (
        f"expected {expected[0]} images in {expected[1]} CV groups, found "
        f"{len(seen)} images in {n_groups} groups: field_groups.csv is missing or outdated")
    print(f"OK: {len(DUPLICATE_COPIES)} copies match their originals; "
          f"{len(seen)} unique images remain in {n_groups} CV groups "
          f"({len(FIELD_GROUPS)} images share a group with at least one other image).")


if __name__ == "__main__":
    _self_check()
