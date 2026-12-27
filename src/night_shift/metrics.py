"""Validation threshold selection (max F1) and test evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve


def select_max_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Choose operating threshold strictly on validation set to maximize positive F1."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns len(prec) == len(thresholds) + 1
    p = prec[:-1]
    r = rec[:-1]
    denom = p + r
    f1 = np.where(denom > 0, 2.0 * p * r / denom, 0.0)
    best_idx = int(np.argmax(f1))
    best_th = float(thresholds[best_idx])
    res = compute_metrics(y_true, y_prob, best_th)
    return res


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute PR-AUC, F1, precision, recall, FPR, and confusion matrix counts."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_samples": int(len(y_true)),
        "n_positives": int(y_true.sum()),
    }
