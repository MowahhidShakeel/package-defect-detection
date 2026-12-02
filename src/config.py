import json
import os
import sys
from pathlib import Path
import torch

# ==============================================================================
# 1. PATH CONFIGURATION
# ==============================================================================
REPO_ROOT = Path(os.environ.get("REPO_ROOT", r"C:\Mowahhid\Projects_Repo\package-defect-detection"))


# ------------------------------------------------------------------------------
# Which dataset, and whether defects are synthetic
#
# Every command accepts two extra options, read here so no script has to:
#
#     --dataset NAME     use datasets/NAME.json (default: tapal, which needs no file)
#     --no-synthetic     skip the synthetic defect generator and train on the
#                        dataset's own real defects instead
#
# The same can be set once per terminal with the environment variables
# DATASET=NAME and SYNTHETIC_DEFECTS=0.
# ------------------------------------------------------------------------------
def _take_option(flag: str, has_value: bool):
    if flag not in sys.argv:
        return None
    i = sys.argv.index(flag)
    value = sys.argv[i + 1] if has_value and i + 1 < len(sys.argv) else True
    del sys.argv[i:i + (2 if has_value else 1)]
    return value


_name = _take_option("--dataset", True)
if _name:
    os.environ["DATASET"] = str(_name)            # worker processes inherit the environment
if _take_option("--no-synthetic", False):
    os.environ["SYNTHETIC_DEFECTS"] = "0"

DATASET = os.environ.get("DATASET", "tapal")
SYNTHETIC = os.environ.get("SYNTHETIC_DEFECTS", "1") != "0"
PROFILE = {}                                       # settings of a dataset other than Tapal
if DATASET != "tapal":
    _file = REPO_ROOT / "datasets" / f"{DATASET}.json"
    if not _file.exists():
        raise SystemExit(f"Unknown dataset '{DATASET}': {_file} does not exist.")
    PROFILE = json.loads(_file.read_text())
elif not SYNTHETIC:
    raise SystemExit("--no-synthetic needs a dataset with marked real defects. The Tapal set has none to train on.")

# Everything a run reads and writes lives under these three folders. Tapal
# keeps the folders it always had; any other dataset gets its own subfolder,
# and training on real defects (--no-synthetic) a separate one again.
RUN_NAME = DATASET if SYNTHETIC else f"{DATASET}_real"
_sub = (lambda p: p) if DATASET == "tapal" else (lambda p: p / RUN_NAME)

# Raw camera images (not in the repository)
DATASET_DIR = REPO_ROOT / "dataset" / "Tapal Images_17-03-2023" / "10g Boxes_15-03-2023"
TAPAL_OK_RAW_DIR = DATASET_DIR / "OK"
TAPAL_NOT_OK_RAW_DIR = DATASET_DIR / "NG"

DATA_DIR = _sub(REPO_ROOT / "data")
RAW_FILTERED_DIR = DATA_DIR / "tapal_filtered"
YOLO_DATASET_DIR = DATA_DIR / "yolo_print_region"
EXPDATE_DIR = DATA_DIR / "expdate"
IMPACT_DIR = DATA_DIR / "impact_words"

CROPS_DIR = DATA_DIR / "crops_normalized"       # Stage 2 outputs (64px height, grayscale)
SYNTHETIC_DIR = DATA_DIR / "synthetic_benchmark" # 6 defect types x 3 severities + masks

WEIGHTS_DIR = _sub(REPO_ROOT / "weights")
RESULTS_DIR = _sub(REPO_ROOT / "results")
HEATMAPS_DIR = RESULTS_DIR / "heatmaps"

if DATASET == "tapal":
    for d in [DATA_DIR, RAW_FILTERED_DIR, YOLO_DATASET_DIR, EXPDATE_DIR, IMPACT_DIR,
              CROPS_DIR, SYNTHETIC_DIR, WEIGHTS_DIR, RESULTS_DIR, HEATMAPS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
else:
    for d in [DATA_DIR, WEIGHTS_DIR, RESULTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    import multiprocessing
    if multiprocessing.current_process().name == "MainProcess":
        print(f"Dataset: {DATASET} | " + ("synthetic defects for training, real defects for testing only" if SYNTHETIC
                                          else "no synthetic defects: training on the dataset's own real defects"))

# ==============================================================================
# 2. PIPELINE HYPERPARAMETERS
# ==============================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def require_gpu() -> None:
    """Training and evaluation are meant to run on the GPU. Without one this
    stops with an explanation, so a run never crawls along on the CPU
    unnoticed. To run on the CPU on purpose, set the environment variable
    ALLOW_CPU=1."""
    if DEVICE == "cuda":
        print(f"Device: {torch.cuda.get_device_name(0)}")
        return
    if os.environ.get("ALLOW_CPU") == "1":
        print("Device: CPU (ALLOW_CPU=1). This will be slow.")
        return
    raise SystemExit("No GPU is available to PyTorch, so this would run on the CPU.\n"
                     "Run  python -m check_gpu  to see why and how to fix it.\n"
                     "To run on the CPU anyway, set ALLOW_CPU=1.")
SEED = 42

# Stage 0 & Stage 1 (YOLOv8n Locator)
STAGE0_IMG_SIZE = (640, 640)
YOLO_EPOCHS = 40
YOLO_BATCH_SIZE = 16
YOLO_TARGET_MAP50 = 0.95

# Stage 2 (Crop Normalisation)
NORM_HEIGHT = 64
NORM_MAX_WIDTH = 256  # Aspect ratio is preserved; right-padded to NORM_MAX_WIDTH for batching

# Synthetic Defect Taxonomy (Lu et al. 2021 / Pedersen et al. 2016)
DEFECT_TYPES = [
    "fade",
    "smudge",
    "broken_strokes",
    "missing_line",
    "character_swap",
    "spacing_shift",
]
SEVERITIES = [1, 2, 3]  # 1: Mild, 2: Medium, 3: Severe

# Stage 3b (ResNet-34 Embedding Verifier)
EMBEDDING_DIM = 128
TRIPLET_MARGIN = 0.5
PRETRAIN_EPOCHS = 15
FINETUNE_EPOCHS = 35
BATCH_SIZE = 32
LEARNING_RATE = 1e-4

# Stage 4 (Decision Threshold Target)
TARGET_FAR_VAL = 0.05  # Choose validation threshold for 95% specificity / 5% false reject on OK