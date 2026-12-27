"""Part 2 (HDFS log anomaly) data loading, stratified sampling, sequence encoding, and order test."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import HDFS_LABELS_CSV, HDFS_SAMPLE_SIZE, HDFS_TEMPLATES_CSV, HDFS_TRACES_CSV, SEED

PAD_IDX = 0
UNK_IDX = 1

_EVENT_ID_RE = re.compile(r"E\d+")


def parse_event_sequence(raw: object) -> list[str]:
    """Parse HDFS event list from either bracketed '[E5,E22,E5]' or whitespace 'E5 E22 E5' strings."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    text = str(raw).strip()
    if not text:
        return []
    found = _EVENT_ID_RE.findall(text)
    if found:
        return found
    # Fallback for generic whitespace/comma-separated tokens
    return [tok for tok in re.split(r"[\s,\[\]'\"]+", text) if tok]


def load_hdfs_templates(templates_csv: Path = HDFS_TEMPLATES_CSV) -> dict[str, str]:
    """Load EventId -> EventTemplate mapping from HDFS.log_templates.csv."""
    df = pd.read_csv(templates_csv)
    cols = {c.lower(): c for c in df.columns}
    id_col = cols.get("eventid", df.columns[0])
    tpl_col = cols.get("eventtemplate", df.columns[1])
    return dict(zip(df[id_col].astype(str).str.strip(), df[tpl_col].astype(str).str.strip()))


def load_hdfs_stratified_sample(
    traces_csv: Path = HDFS_TRACES_CSV,
    labels_csv: Path = HDFS_LABELS_CSV,
    n_samples: int = HDFS_SAMPLE_SIZE,
    seed: int = SEED,
) -> pd.DataFrame:
    """Join Event_traces.csv & anomaly_label.csv on BlockId and take stratified sample (seed=42)."""
    traces = pd.read_csv(traces_csv, usecols=["BlockId", "Features"])
    labels = pd.read_csv(labels_csv)
    df = traces.merge(labels, on="BlockId", how="inner")
    df["label"] = (df["Label"].astype(str).str.strip().str.lower() == "anomaly").astype(int)
    df = df[["BlockId", "Features", "label"]].copy()

    if len(df) > n_samples:
        df, _ = train_test_split(
            df,
            train_size=n_samples,
            stratify=df["label"],
            random_state=seed,
        )
        df = df.reset_index(drop=True)

    df["events_list"] = df["Features"].map(parse_event_sequence)
    df["events"] = df["events_list"].map(lambda ev: " ".join(ev))
    df["seq_len"] = df["events_list"].map(len)
    return df


def split_hdfs_by_block(
    df: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70/15/15 stratified split by BlockId (each row is a unique BlockId) with seen/unseen tagging."""
    assert df["BlockId"].is_unique, "Expected unique BlockId per row before splitting"
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    assert len(set(train_df["BlockId"]) & set(val_df["BlockId"])) == 0
    assert len(set(train_df["BlockId"]) & set(test_df["BlockId"])) == 0
    assert len(set(val_df["BlockId"]) & set(test_df["BlockId"])) == 0

    train_seq_set = set(train_df["events"])
    val_df["is_seen_in_train"] = val_df["events"].isin(train_seq_set)
    test_df["is_seen_in_train"] = test_df["events"].isin(train_seq_set)
    return train_df, val_df, test_df


def build_event_vocab(train_seqs: Iterable[Sequence[str]]) -> dict[str, int]:
    """Build event ID vocabulary strictly from training blocks (0=PAD, 1=UNK)."""
    def _sort_key(tok: str) -> tuple[int, str]:
        m = re.fullmatch(r"E(\d+)", tok)
        return (int(m.group(1)), tok) if m else (10**9, tok)

    events = sorted({tok for seq in train_seqs for tok in seq}, key=_sort_key)
    vocab = {"<PAD>": PAD_IDX, "<UNK>": UNK_IDX}
    for i, ev in enumerate(events, start=2):
        vocab[ev] = i
    return vocab


def encode_sequences(
    seqs: Iterable[Sequence[str]], vocab: dict[str, int], max_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Encode event sequences into (tokens[N, max_len], lengths[N]) ready for pack_padded_sequence."""
    seq_list = [list(s) for s in seqs]
    arr = np.full((len(seq_list), max_len), PAD_IDX, dtype=np.int64)
    lengths = np.ones(len(seq_list), dtype=np.int64)
    for row_i, seq in enumerate(seq_list):
        if not seq:
            arr[row_i, 0] = UNK_IDX
            lengths[row_i] = 1
            continue
        limit = min(len(seq), max_len)
        lengths[row_i] = limit
        for col_j in range(limit):
            arr[row_i, col_j] = vocab.get(seq[col_j], UNK_IDX)
    return arr, lengths


def build_event_count_matrix(
    seqs: Iterable[Sequence[str]], event_names: Sequence[str]
) -> np.ndarray:
    """Build dense event-count feature matrix using strictly training event vocabulary."""
    idx_map = {ev: i for i, ev in enumerate(event_names)}
    seq_list = [list(s) for s in seqs]
    mat = np.zeros((len(seq_list), len(event_names)), dtype=np.float32)
    for row_i, seq in enumerate(seq_list):
        for ev in seq:
            j = idx_map.get(ev)
            if j is not None:
                mat[row_i, j] += 1.0
    return mat


def shuffle_sequences(seqs: Iterable[Sequence[str]], seed: int = SEED) -> list[list[str]]:
    """Order test: randomly permute event order inside each sequence while keeping counts identical."""
    rng = np.random.default_rng(seed)
    out: list[list[str]] = []
    for seq in seqs:
        s = list(seq)
        if len(s) > 1:
            perm = rng.permutation(len(s))
            s = [s[i] for i in perm]
        out.append(s)
    return out
