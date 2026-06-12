# BUSI Breast Lesion Segmentation (U-Net)

Fully automatic segmentation of breast ultrasound lesions, trained on the cleaned
BUSI dataset and evaluated against expert masks with DSC, IoU, and HD95.

The expert masks are the supervision signal, not the deliverable: the trained
model produces lesion masks on new images that have no expert annotation.

## Pipeline

```
Cleaned_BUSI/ (full images + masks)
   -> make_splits.py     CaseID-level train/val/test split, stratified by class
   -> train.py           U-Net training, BCE+Dice loss, best checkpoint by val Dice
   -> evaluate.py        DSC / IoU / HD95 on the held-out test set
```

| File | Role |
|------|------|
| `pipeline.py` | **end-to-end driver, run this** (split -> train -> evaluate) |
| `config.py` | paths and hyperparameters (edit `DATA_ROOT`) |
| `make_splits.py` | builds `splits.csv` (CaseID -> train/val/test) |
| `dataset.py` | loads full images, OR-combines multi-lesion masks, augments |
| `model.py` | standard U-Net |
| `losses.py` | BCE + soft Dice |
| `metrics.py` | DSC, IoU, HD95 |
| `summary.py` | formats and writes the aggregate summary |
| `train.py` | training loop (AMP, AdamW, plateau scheduler) |
| `evaluate.py` | per-case test metrics + aggregate |

Everything except `pipeline.py` is an importable module; you do not run them by hand.

## Setup

```bash
# RTX 5050 (Blackwell, sm_120) requires CUDA 12.8 wheels:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Run

One entry point, runs split -> train -> evaluate end to end:

```bash
python pipeline.py
```

Variants:

```bash
python pipeline.py --no-split --no-train   # re-evaluate using the saved checkpoint
python pipeline.py --summary-only          # rebuild the summary from the saved CSV, no model
```

All artifacts are written to `output/` next to the package, regardless of where
you launch python from:
`output/splits.csv`, `output/best_unet.pt`, `output/test_metrics.csv`, `output/test_summary.txt`.

## Data expectations

`DATA_ROOT` must contain `benign/` and `malignant/` subfolders (full cleaned
images plus their `*_mask*` files) and a `metadata.csv` with columns
`CaseID, Class, Image_filename, Mask_filename`. Segmentation trains on the full
images, not the GT-bbox crops, since a crop taken from the ground-truth mask
leaks lesion location.

## Metrics

- **DSC** (Dice): region overlap, `2|A and B| / (|A| + |B|)`.
- **IoU** (Jaccard): `|A and B| / |A or B|`, stricter than DSC.
- **HD95**: 95th-percentile boundary distance in pixels, catches contour errors
  that overlap metrics miss.

A clean CaseID-level run should land roughly in the 0.72 to 0.82 DSC range.
Numbers near 0.95+ usually indicate leakage rather than a better model.

## Generalization (recommended next step)

A model trained only on BUSI overfits its single source. To evidence
generalization, add an external test on BUS-UCLM or UDIAT and report the drop
honestly. That is the first thing a reviewer will probe.
