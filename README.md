# Breast Ultrasound Lesion Segmentation (U-Net)

Fully automatic segmentation of breast lesions in ultrasound images. A U-Net is
trained on the cleaned BUSI dataset using expert masks as supervision, then
evaluated against held-out expert masks with DSC, IoU, and HD95.

The expert masks are the teacher, not the product. Once trained, the model
produces a lesion mask for a new image on its own, with no expert annotation
required. Demonstrating that automatic capability is the goal of the pipeline.

## What the pipeline does, step by step

1. **Cleaning.** From the raw BUSI data, remove the images flagged as redundant
   or mislabeled (an external objection list), drop the `normal` class, and keep
   benign and malignant full images with their expert masks. Result: a
   deduplicated dataset plus a manifest.
2. **Split.** Build a CaseID-level train/validation/test split (70/15/15),
   stratified by class, so no case appears in more than one set.
3. **Targets.** For each image, merge all of its mask files into one binary
   lesion mask (some images contain more than one lesion).
4. **Preprocessing.** Resize image and mask to 256x256 and scale pixel values to
   the range 0 to 1.
5. **Augmentation (training only).** Apply horizontal flip, small shifts,
   scaling, rotation up to 15 degrees, and brightness/contrast jitter, identically
   to image and mask.
6. **Model.** A standard U-Net (encoder-decoder with skip connections), one input
   channel, one output channel.
7. **Loss.** A combination of binary cross-entropy and soft Dice, which handles
   the fact that lesions are small relative to the background.
8. **Training.** AdamW optimizer at learning rate 0.001, with a scheduler that
   lowers the rate when validation Dice stops improving, mixed precision for
   speed, up to 100 epochs, saving the checkpoint with the best validation Dice.
9. **Inference.** On the held-out test set, the model outputs a probability map
   that is thresholded at 0.5 into a binary mask. No expert input is used: this is
   fully automatic.
10. **Evaluation.** Per-case DSC, IoU, and HD95 against the expert masks, reported
    as median and standard deviation, saved to CSV and a summary file.

## Project structure

| File | Role |
|------|------|
| `pipeline.py` | the one file you run: split, train, evaluate end to end |
| `config.py` | paths and hyperparameters (edit `DATA_ROOT`) |
| `make_splits.py` | builds the CaseID split |
| `dataset.py` | loads images, merges masks, augments |
| `model.py` | U-Net |
| `losses.py` | BCE + soft Dice |
| `metrics.py` | DSC, IoU, HD95 |
| `summary.py` | formats the aggregate summary |
| `train.py` | training loop |
| `evaluate.py` | per-case test metrics |

Everything except `pipeline.py` is an importable module; you do not run them by
hand. All outputs are written to `output/` next to the code.

## Setup

```bash
# PyTorch for RTX 5050 (Blackwell, sm_120) needs CUDA 12.8 wheels:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Run

```bash
python pipeline.py                        # full run: split -> train -> evaluate
python pipeline.py --no-split --no-train  # re-evaluate using the saved checkpoint
python pipeline.py --summary-only         # rebuild the summary from the saved CSV, no model
```

Outputs: `output/splits.csv`, `output/best_unet.pt`, `output/test_metrics.csv`,
`output/test_summary.txt`.

## Key design choices

**Full images, not lesion crops.** Segmentation trains on the full cleaned
images. A separate cropped set (a tight box around the lesion) is not used here,
because that box is derived from the ground-truth mask, which would leak the
lesion location into the model and inflate the score.

**Deduplication and patient-level split.** BUSI contains duplicate images. They
are removed during cleaning, and the split groups by CaseID, so the same image
cannot appear in both training and test. This keeps the reported numbers honest.
A telltale sign of leakage is a Dice near 0.95 or above, which this pipeline
avoids.

**Merged masks.** Images with multiple lesions have several mask files. They are
combined into one binary target so no lesion is dropped.

**Augmentation, training only.** BUSI is small (about 400 training images), so a
U-Net overfits without augmentation. The transforms add realistic variation
(lesion position, probe angle, gain). Rotation is handled carefully: it is
applied to image and mask together, the mask uses nearest-neighbor interpolation
so it stays strictly binary, the exposed corners are filled with background
rather than mirrored content, and rotation is limited to 15 degrees because
ultrasound has a fixed top-to-bottom orientation.

**Loss.** Cross-entropy alone would favor predicting background everywhere, since
lesions occupy a small fraction of the image. Adding Dice loss directly rewards
overlap with the lesion.

**Learning rate and scheduler.** The learning rate (0.001) is the step size for
weight updates. `ReduceLROnPlateau` watches validation Dice and halves the rate
when it stops improving, letting the model take finer steps once progress stalls.

## Metrics

- **DSC** (Dice): region overlap, `2 * intersection / (area A + area B)`. The
  primary score.
- **IoU** (Jaccard): `intersection / union`. Always lower than DSC and stricter.
- **HD95**: the 95th-percentile boundary distance in pixels. It measures how far
  off the predicted contour is, catching errors that overlap scores miss. Lower
  is better.

Good-overlap bands (widely used heuristics, task-dependent):

| DSC | IoU (approx) | Interpretation |
|-----|--------------|----------------|
| > 0.90 | > 0.82 | excellent |
| 0.80 to 0.90 | 0.67 to 0.82 | strong |
| 0.70 to 0.80 | 0.54 to 0.67 | good, the common acceptable floor |
| 0.50 to 0.70 | 0.33 to 0.54 | moderate |
| < 0.50 | < 0.33 | poor / failure |

HD95 has no fixed "good" value because it scales with image size. At 256px,
single-digit pixels is tight, the teens are moderate, and tens to hundreds
indicate missed or badly displaced regions. For cross-study comparison it should
be converted to millimeters using the pixel spacing.

## Results (BUSI held-out test set, 59 cases)

| Metric | Median | Mean | Std |
|--------|--------|------|-----|
| DSC | 0.848 | 0.757 | 0.247 |
| IoU | 0.736 | 0.659 | 0.256 |
| HD95 (px) | 16.4 | 32.2 | 37.9 |

**What this shows.** On images the model never saw, its fully automatic masks
reach a median DSC of 0.85 and IoU of 0.74, which is strong overlap with expert
annotations. 63 percent of cases reach DSC at or above 0.80, and 29 percent
exceed 0.90. The level is credible rather than inflated: it sits just above the
published BUSI U-Net range of about 0.72 to 0.82 and well below the 0.95 or above
that signals leakage, which confirms the deduplication and split worked.

**How to read the spread.** The mean DSC (0.757) is lower than the median
(0.848), which means a minority of cases fail and pull the average down. About 13
percent of cases fall below 0.50 DSC, and 5 cases below 0.20 are essentially
missed lesions. The model is accurate for the typical case but not uniformly
reliable. HD95 reflects the same pattern: a median of 16 px but a maximum of
182 px coming from the failure cases.

## Limitations

- **In-domain only.** This is BUSI's own test set: one hospital, one scanner. It
  shows the model learned BUSI, not that it transfers to a different device.
- **A failure tail.** Roughly 1 in 8 cases segments poorly, likely small or
  low-contrast lesions.
- **Inconsistent boundaries**, as the wide HD95 spread shows.
- **Thin and partial.** 59 test cases and a single expert mask per image, so no
  inter-observer baseline and wide uncertainty.
- **Resolution.** Metrics are computed at 256px, not native resolution or
  millimeters.

## Next steps

- External validation on a second dataset (BUS-UCLM or UDIAT), reporting the
  performance drop. This is what turns "works on BUSI" into evidence of
  generalization.
- Inspect and characterize the failure cases.
- Add a benign-versus-malignant breakdown of the metrics.
