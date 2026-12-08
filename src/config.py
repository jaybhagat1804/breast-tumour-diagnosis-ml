"""Shared project settings.

Every notebook and script imports paths and constants from here, so the whole
team uses the same split, the same random seed and the same column names.
Change a value here only after telling the team.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "wdbc.csv"
DOWNLOAD_LOG = DATA_DIR / "raw" / "download_log.json"
TRAIN_PATH = DATA_DIR / "processed" / "train.csv"
TEST_PATH = DATA_DIR / "processed" / "test.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------------- dataset
UCI_DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "breast-cancer-wisconsin/wdbc.data"
)
UCI_PAGE_URL = "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic"
DATASET_DOI = "10.24432/C5DW2B"
LICENSE = "CC BY 4.0"

# Expected size of the dataset; data.py checks the download against these.
EXPECTED_ROWS = 569
EXPECTED_MALIGNANT = 212
EXPECTED_BENIGN = 357

# 10 nuclear measurements, each reported as 3 statistics over the cells in one image:
#   mean  - mean value
#   se    - standard error
#   worst - mean of the three largest values
BASE_FEATURES = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]
STATS = ["mean", "se", "worst"]
FEATURES = [f"{f}_{s}" for s in STATS for f in BASE_FEATURES]   # UCI column order
MEAN_FEATURES = [f"{f}_mean" for f in BASE_FEATURES]
SE_FEATURES = [f"{f}_se" for f in BASE_FEATURES]
WORST_FEATURES = [f"{f}_worst" for f in BASE_FEATURES]

ID_COL = "id"
DIAGNOSIS_COL = "diagnosis"          # raw label: "M" or "B"
TARGET = "target"                    # 1 = malignant (positive class), 0 = benign
CLASS_NAMES = {0: "benign", 1: "malignant"}

# ---------------------------------------------------------------- experiment
RANDOM_STATE = 42
TEST_SIZE = 0.20      # frozen, stratified hold-out test set (114 rows)
CV_FOLDS = 5          # stratified k-fold on the training set for all model selection
