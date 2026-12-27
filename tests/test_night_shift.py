"""Automated anti-leakage, architecture, and CLI tests for Assignment 2."""

from __future__ import annotations

from collections import Counter
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from night_shift.logs import (
    build_event_count_matrix,
    build_event_vocab,
    encode_sequences,
    parse_event_sequence,
    shuffle_sequences,
    split_hdfs_by_block,
)
from night_shift.metrics import compute_metrics, select_max_f1_threshold
from night_shift.models import CharURLCNN, HDFSLogLSTM, count_trainable_params
from night_shift.urls import (
    PAD_IDX,
    UNK_IDX,
    build_char_vocab,
    encode_urls,
    load_phiusiil,
    normalize_url,
    split_urls_by_domain,
)


def test_phiusiil_label_inversion_and_normalization(tmp_path: Path):
    csv_path = tmp_path / "mini.csv"
    pd.DataFrame(
        {
            "URL": ["https://www.Example.com/", "http://phish-login.xyz/auth/"],
            "Domain": ["Example.com", "phish-login.xyz"],
            "label": [1, 0],  # raw PhiUSIIL: 1=legit, 0=phishing
        }
    ).to_csv(csv_path, index=False)

    df = load_phiusiil(csv_path)
    assert list(df["label"]) == [0, 1]  # inverted: 0=legit, 1=phishing
    assert normalize_url("HTTPS://WWW.Example.com/Login/") == "example.com/login"
    assert normalize_url("http://sub.site.org/") == "sub.site.org"


def test_split_urls_by_domain_has_zero_domain_overlap():
    rows = []
    for d in range(40):
        for k in range(3):
            rows.append({"URL": f"https://dom{d}.example/p{k}", "Domain": f"dom{d}.example", "label": d % 2})
    df = pd.DataFrame(rows)
    tr, va, te = split_urls_by_domain(df, seed=42)
    assert len(tr) + len(va) + len(te) == len(df)
    assert len(set(tr["Domain"]) & set(va["Domain"])) == 0
    assert len(set(tr["Domain"]) & set(te["Domain"])) == 0
    assert len(set(va["Domain"]) & set(te["Domain"])) == 0


def test_char_vocab_encoding_and_cnn_forward():
    vocab = build_char_vocab(["https://abc.com", "http://xyz.org"])
    assert vocab["<PAD>"] == PAD_IDX and vocab["<UNK>"] == UNK_IDX
    # Unseen character '#' must map to UNK_IDX
    mat = encode_urls(["https://abc.com#1", ""], vocab, max_len=12)
    assert mat.shape == (2, 12)
    assert mat[1].sum() == 0  # empty URL padded safely for Conv1d(k=5)
    assert UNK_IDX in encode_urls(["###"], vocab, max_len=6)[0]

    model = CharURLCNN(vocab_size=len(vocab), embed_dim=32, num_filters=128, kernel_size=5, dropout=0.3)
    assert count_trainable_params(model) == len(vocab) * 32 + (32 * 128 * 5 + 128) + (128 * 1 + 1)
    model.eval()
    logits = model(torch.tensor(mat, dtype=torch.long))
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()


def test_hdfs_event_parsing_splitting_shuffling_and_lstm_pack_padded():
    assert parse_event_sequence("[E5,E22,E5,E11,E9]") == ["E5", "E22", "E5", "E11", "E9"]
    assert parse_event_sequence("E5 E22 E5 E11 E9") == ["E5", "E22", "E5", "E11", "E9"]
    assert parse_event_sequence("") == []

    rows = []
    for i in range(60):
        seq = ["E5", "E22", "E5", "E11"] if i < 50 else ["E5", "E22", f"E{100+i}", "E9"]
        rows.append(
            {
                "BlockId": f"blk_{i}",
                "Features": f"[{','.join(seq)}]",
                "label": 0 if i < 50 else 1,
                "events_list": seq,
                "events": " ".join(seq),
                "seq_len": len(seq),
            }
        )
    df = pd.DataFrame(rows)
    tr, va, te = split_hdfs_by_block(df, seed=42)
    assert len(set(tr["BlockId"]) & set(te["BlockId"])) == 0
    assert "is_seen_in_train" in te.columns
    assert te["is_seen_in_train"].any() and (~te["is_seen_in_train"]).any()

    # Order test must keep exact counts per sequence
    seqs = [["E5", "E22", "E5", "E11", "E9", "E26"]] * 5
    shuffled = shuffle_sequences(seqs, seed=42)
    for orig, shuf in zip(seqs, shuffled):
        assert Counter(orig) == Counter(shuf)

    # pack_padded_sequence invariance: changing tail padding value after length must not change output
    vocab = build_event_vocab(tr["events_list"])
    mat_counts = build_event_count_matrix(te["events_list"], [k for k in vocab if k not in ("<PAD>", "<UNK>")])
    assert mat_counts.shape[0] == len(te)

    toks, lens = encode_sequences([["E5", "E22", "E11"], []], vocab, max_len=8)
    assert list(lens) == [3, 1]
    lstm = HDFSLogLSTM(vocab_size=len(vocab), embed_dim=16, hidden_dim=64)
    lstm.eval()
    x1 = torch.tensor(toks, dtype=torch.long)
    x2 = x1.clone()
    x2[0, 3:] = 1  # corrupt positions beyond true length=3
    l_t = torch.tensor(lens, dtype=torch.long)
    with torch.no_grad():
        out1 = lstm(x1, l_t)
        out2 = lstm(x2, l_t)
    assert torch.allclose(out1[0], out2[0], atol=1e-6), "pack_padded_sequence should ignore padded tail!"


def test_validation_max_f1_threshold_and_metrics():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.20, 0.40, 0.55, 0.80, 0.95])
    best = select_max_f1_threshold(y_true, y_prob)
    assert best["f1"] == 1.0 and best["fpr"] == 0.0 and best["pr_auc"] == 1.0
    m = compute_metrics(y_true, y_prob, best["threshold"])
    assert m["tp"] == 3 and m["fp"] == 0 and m["fn"] == 0 and m["tn"] == 4


def test_predict_cli_works_on_url_and_events_csvs(tmp_path: Path):
    import subprocess

    models_dir = ROOT / "models"
    if not (models_dir / "char_cnn.pt").exists() or not (models_dir / "hdfs_lstm.pt").exists():
        return

    # 1. URL CSV test (including very short/empty edge case)
    url_in = tmp_path / "urls.csv"
    url_out = tmp_path / "urls_out.csv"
    pd.DataFrame({"url": ["https://www.example-safe.org", "http://bad.test/a/b/", ""]}).to_csv(url_in, index=False)
    subprocess.run(
        [sys.executable, str(ROOT / "predict.py"), str(url_in), str(url_out)],
        check=True,
    )
    df_u = pd.read_csv(url_out)
    assert {"url", "score", "alert"}.issubset(df_u.columns)
    assert len(df_u) == 3
    assert ((df_u["score"] >= 0.0) & (df_u["score"] <= 1.0)).all()
    assert set(df_u["alert"].unique()).issubset({0, 1})

    # 2. HDFS events CSV test (space-separated, bracketed, and empty edge case)
    log_in = tmp_path / "logs.csv"
    log_out = tmp_path / "logs_out.csv"
    pd.DataFrame(
        {
            "BlockId": ["b1", "b2", "b3"],
            "events": ["E5 E22 E5 E5 E11 E9 E26", "[E5,E22,E7,E25]", ""],
        }
    ).to_csv(log_in, index=False)
    subprocess.run(
        [sys.executable, str(ROOT / "predict.py"), "--input", str(log_in), "--output", str(log_out)],
        check=True,
    )
    df_l = pd.read_csv(log_out)
    assert {"BlockId", "events", "score", "alert"}.issubset(df_l.columns)
    assert len(df_l) == 3
    assert ((df_l["score"] >= 0.0) & (df_l["score"] <= 1.0)).all()
    assert set(df_l["alert"].unique()).issubset({0, 1})
