"""Central configuration. Edit DATA_ROOT to your environment, the rest derives."""
from pathlib import Path

# ----------------------------------------------------------------------
# Data: point this at the cleaned full-image folder from BUSI_cleaning.py
# (the folder that contains benign/ and malignant/ subfolders + metadata.csv)
# ----------------------------------------------------------------------
DATA_ROOT    = Path("/home/usama/BUSI_dataset/Cleaned_BUSI")
METADATA_CSV = DATA_ROOT / "metadata.csv"
CLASSES      = ["benign", "malignant"]

# ----------------------------------------------------------------------
# Image / model
# ----------------------------------------------------------------------
IMG_SIZE    = 256
IN_CHANNELS = 1
SEED        = 42

# ----------------------------------------------------------------------
# Split (by CaseID, stratified by class). BUSI has no patient IDs, so the
# CaseID from your manifest is the grouping unit (one image per case).
# ----------------------------------------------------------------------
VAL_FRAC  = 0.15
TEST_FRAC = 0.15

# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
BATCH_SIZE   = 8
EPOCHS       = 100
LR           = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS  = 4
THRESHOLD    = 0.5          # probability cutoff for the binary mask

# ----------------------------------------------------------------------
# Outputs: all artifacts go to ./output next to this package, regardless
# of the directory you launch python from.
# ----------------------------------------------------------------------
PKG_DIR    = Path(__file__).resolve().parent
OUTPUT_DIR = PKG_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS_PATH = OUTPUT_DIR / "splits.csv"
CKPT_PATH   = OUTPUT_DIR / "best_unet.pt"
RESULTS_CSV = OUTPUT_DIR / "test_metrics.csv"     # per-case DSC/IoU/HD95
SUMMARY_TXT = OUTPUT_DIR / "test_summary.txt"     # aggregate headline numbers
