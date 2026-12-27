"""Project paths, constants, and deterministic seeding for Assignment 2."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PHIUSIIL_CSV = DATA_DIR / "phiusiil" / "PhiUSIIL_Phishing_URL_Dataset.csv"
HDFS_PREP_DIR = DATA_DIR / "hdfs" / "preprocessed"
HDFS_TRACES_CSV = HDFS_PREP_DIR / "Event_traces.csv"
HDFS_LABELS_CSV = HDFS_PREP_DIR / "anomaly_label.csv"
HDFS_TEMPLATES_CSV = HDFS_PREP_DIR / "HDFS.log_templates.csv"

MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
NOTEBOOKS_DIR = ROOT / "notebooks"
SCREENSHOTS_DIR = ROOT / "screenshots"
REPORT_DIR = ROOT / "report"

SEED = 42
HDFS_SAMPLE_SIZE = 150_000
TEAM_NAME = "Revenko_Zharmuhambetuly"


def set_seed(seed: int = SEED) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
