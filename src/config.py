
from pathlib import Path
import random

import numpy as np
import torch


# =====================================
# Project Directories
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"


# =====================================
# Reproducibility
# =====================================

SEED = 42


def set_seed(seed=SEED):
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """Set random seeds for DataLoader workers."""

    worker_seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


# Initialize random seeds when importing config.
set_seed()


# =====================================
# Image Configuration
# =====================================

IMAGE_SIZE = 224

BATCH_SIZE = 16

NUM_WORKERS = 0


# =====================================
# Training Configuration
# =====================================

EPOCHS_FEATURE = 5

EPOCHS_FINETUNE = 5

BASELINE_EPOCHS = 8


# =====================================
# Dataset Classes
# =====================================

CLASS_NAMES = [
    "fresh_apple",
    "fresh_banana",
    "fresh_orange",
    "rotten_apple",
    "rotten_banana",
    "rotten_orange",
]

NUM_CLASSES = len(CLASS_NAMES)
