"""Part 1 (URL phishing) data loading, domain-grouped splitting, and char encoding."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import PHIUSIIL_CSV, SEED

PAD_IDX = 0
UNK_IDX = 1


def load_phiusiil(csv_path: Path = PHIUSIIL_CSV) -> pd.DataFrame:
    """Load PhiUSIIL CSV (URL, Domain, label) and invert label so 1 = phishing, 0 = legitimate."""
    df = pd.read_csv(csv_path, usecols=["URL", "Domain", "label"])
    df["URL"] = df["URL"].astype(str)
    df["Domain"] = df["Domain"].astype(str).str.strip().str.lower()
    # Original dataset: 1 = legitimate, 0 = phishing -> invert so 1 = phishing
    df["label"] = (1 - df["label"].astype(int)).astype(int)
    return df


def normalize_url(url: str) -> str:
    """Task 1 Step 5 format-check normalization:
    lower-case, remove leading http:// or https://, remove leading www., strip trailing /.
    """
    s = str(url).strip().lower()
    s = re.sub(r"^https?://", "", s)
    if s.startswith("www."):
        s = s[4:]
    s = s.rstrip("/")
    return s


def split_urls_by_domain(
    df: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70/15/15 domain-grouped split via GroupShuffleSplit with strict zero-domain-overlap assertions."""
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, df["label"], groups=df["Domain"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel, test_rel = next(gss2.split(temp_df, temp_df["label"], groups=temp_df["Domain"]))
    val_df = temp_df.iloc[val_rel].reset_index(drop=True)
    test_df = temp_df.iloc[test_rel].reset_index(drop=True)

    tr_dom = set(train_df["Domain"])
    va_dom = set(val_df["Domain"])
    te_dom = set(test_df["Domain"])
    assert len(tr_dom & va_dom) == 0, "Domain leakage between Train and Validation!"
    assert len(tr_dom & te_dom) == 0, "Domain leakage between Train and Test!"
    assert len(va_dom & te_dom) == 0, "Domain leakage between Validation and Test!"
    return train_df, val_df, test_df


def build_char_vocab(train_urls: Iterable[str]) -> dict[str, int]:
    """Build character vocabulary strictly from training URLs (0=PAD, 1=UNK)."""
    chars = sorted({ch for u in train_urls for ch in str(u)})
    vocab = {"<PAD>": PAD_IDX, "<UNK>": UNK_IDX}
    for i, ch in enumerate(chars, start=2):
        vocab[ch] = i
    return vocab


def encode_urls(urls: Iterable[str], vocab: dict[str, int], max_len: int) -> np.ndarray:
    """Encode URLs into fixed-length int64 matrix (N, max_len) with 0=PAD, 1=UNK."""
    assert max_len >= 5, "max_len must be >= 5 for Conv1d(kernel_size=5)"
    url_list = [str(u) for u in urls]
    arr = np.full((len(url_list), max_len), PAD_IDX, dtype=np.int64)
    for row_i, u in enumerate(url_list):
        limit = min(len(u), max_len)
        for col_j in range(limit):
            arr[row_i, col_j] = vocab.get(u[col_j], UNK_IDX)
    return arr
