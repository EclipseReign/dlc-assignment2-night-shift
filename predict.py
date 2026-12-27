#!/usr/bin/env python3
"""Assignment 2 (Task 5) — Handover CLI Detector (`predict.py`).

Scores a CSV file containing either a `url` column (phishing URL detection via
Char-CNN or TF-IDF baseline) or an `events` column (HDFS log anomaly detection
via LSTM or Event-Count baseline), loads the saved checkpoint and locked
validation threshold, and writes the same rows with two new columns:
  - `score` (probability in [0, 1])
  - `alert` (binary 0 or 1 at the locked validation threshold)

Usage examples (supports both positional and flag arguments for live defence):
  python predict.py redteam_urls.csv outputs/redteam_predictions.csv
  python predict.py --input outputs/hdfs_sample20.csv --output outputs/hdfs_sample20_predictions.csv
  python predict.py new_hidden_cases.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from night_shift.logs import build_event_count_matrix, encode_sequences, parse_event_sequence
from night_shift.models import CharURLCNN, HDFSLogLSTM
from night_shift.urls import encode_urls


def _find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


@torch.no_grad()
def score_urls_cnn(urls: pd.Series, ckpt_path: Path, batch_size: int = 512) -> tuple[np.ndarray, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = CharURLCNN(
        vocab_size=len(ckpt["vocab"]),
        embed_dim=int(ckpt.get("embed_dim", 32)),
        num_filters=int(ckpt.get("num_filters", 128)),
        kernel_size=int(ckpt.get("kernel_size", 5)),
        dropout=float(ckpt.get("dropout", 0.3)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    x_np = encode_urls(urls.fillna("").astype(str).tolist(), ckpt["vocab"], int(ckpt["max_len"]))
    probs: list[np.ndarray] = []
    for start in range(0, len(x_np), batch_size):
        xb = torch.from_numpy(x_np[start : start + batch_size]).to(device)
        logits = model(xb)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    scores = np.concatenate(probs) if probs else np.array([], dtype=np.float32)
    return scores.astype(float), float(ckpt["threshold"])


def score_urls_tfidf(urls: pd.Series, bundle_path: Path) -> tuple[np.ndarray, float]:
    bundle = joblib.load(bundle_path)
    X = bundle["vectorizer"].transform(urls.fillna("").astype(str))
    scores = bundle["classifier"].predict_proba(X)[:, 1]
    return scores.astype(float), float(bundle["threshold"])


@torch.no_grad()
def score_logs_lstm(events_col: pd.Series, ckpt_path: Path, batch_size: int = 512) -> tuple[np.ndarray, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = HDFSLogLSTM(
        vocab_size=len(ckpt["vocab"]),
        embed_dim=int(ckpt.get("embed_dim", 16)),
        hidden_dim=int(ckpt.get("hidden_dim", 64)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    parsed = [parse_event_sequence(val) for val in events_col.tolist()]
    x_np, len_np = encode_sequences(parsed, ckpt["vocab"], int(ckpt["max_len"]))
    probs: list[np.ndarray] = []
    for start in range(0, len(x_np), batch_size):
        xb = torch.from_numpy(x_np[start : start + batch_size]).to(device)
        lb = torch.from_numpy(len_np[start : start + batch_size])
        logits = model(xb, lb)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    scores = np.concatenate(probs) if probs else np.array([], dtype=np.float32)
    return scores.astype(float), float(ckpt["threshold"])


def score_logs_count(events_col: pd.Series, bundle_path: Path) -> tuple[np.ndarray, float]:
    bundle = joblib.load(bundle_path)
    parsed = [parse_event_sequence(val) for val in events_col.tolist()]
    X = build_event_count_matrix(parsed, bundle["event_names"])
    scores = bundle["classifier"].predict_proba(X)[:, 1]
    return scores.astype(float), float(bundle["threshold"])


def predict_csv(
    input_path: Path,
    output_path: Path | None = None,
    models_dir: Path | None = None,
    model_choice: str = "auto",
) -> tuple[pd.DataFrame, Path, dict]:
    models_root = models_dir or (ROOT / "models")
    df = pd.read_csv(input_path)

    url_col = _find_column(df, ("url",))
    events_col = _find_column(df, ("events", "features", "event_sequence"))

    if url_col is not None and model_choice in ("auto", "cnn", "tfidf"):
        detector = "tfidf" if model_choice == "tfidf" else "cnn"
        if detector == "cnn":
            scores, tau = score_urls_cnn(df[url_col], models_root / "char_cnn.pt")
        else:
            scores, tau = score_urls_tfidf(df[url_col], models_root / "tfidf_logreg_baseline.joblib")
        task = "url_phishing"
    elif events_col is not None and model_choice in ("auto", "lstm", "count"):
        detector = "count" if model_choice == "count" else "lstm"
        if detector == "lstm":
            scores, tau = score_logs_lstm(df[events_col], models_root / "hdfs_lstm.pt")
        else:
            scores, tau = score_logs_count(df[events_col], models_root / "hdfs_count_logreg.joblib")
        task = "hdfs_log_anomaly"
    else:
        raise ValueError(
            f"Input CSV must contain a 'url' or 'events' column (found columns: {list(df.columns)})"
        )

    out_df = df.copy()
    out_df["score"] = np.round(scores, 6)
    out_df["alert"] = (scores >= tau).astype(int)

    if output_path is None:
        output_path = input_path.with_name(f"{input_path.stem}_predictions.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)

    meta = {
        "task": task,
        "detector": detector,
        "threshold": tau,
        "rows": int(len(out_df)),
        "alerts": int(out_df["alert"].sum()),
        "alert_rate_pct": round(100.0 * float(out_df["alert"].mean()), 2) if len(out_df) else 0.0,
    }
    return out_df, output_path, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Operation Night Shift CLI detector: scores CSV with 'url' or 'events' column."
    )
    parser.add_argument("input_pos", nargs="?", help="Path to input CSV (with 'url' or 'events' column)")
    parser.add_argument("output_pos", nargs="?", help="Optional path to output CSV")
    parser.add_argument("-i", "--input", dest="input_opt", help="Path to input CSV")
    parser.add_argument("-o", "--output", dest="output_opt", help="Path to output CSV")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=ROOT / "models",
        help="Directory containing saved model checkpoints (default: ./models)",
    )
    parser.add_argument(
        "--model",
        choices=["auto", "cnn", "tfidf", "lstm", "count"],
        default="auto",
        help="Detector override (default: auto -> cnn for URLs, lstm for log events)",
    )
    args = parser.parse_args(argv)

    in_str = args.input_opt or args.input_pos
    out_str = args.output_opt or args.output_pos
    if not in_str:
        parser.error("Please provide an input CSV path (positional or --input).")

    in_path = Path(in_str)
    out_path = Path(out_str) if out_str else None
    out_df, saved_path, meta = predict_csv(in_path, out_path, models_dir=args.models_dir, model_choice=args.model)

    print(
        f"[predict.py] task={meta['task']} | model={meta['detector']} | threshold={meta['threshold']:.4f} | "
        f"rows={meta['rows']} | alerts={meta['alerts']} ({meta['alert_rate_pct']:.2f}%)"
    )
    print(f"[predict.py] Saved predictions -> {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
