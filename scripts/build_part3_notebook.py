"""Generate Notebook 05_handover.ipynb for Assignment 2 Part 3 (Task 5: Handover & CISO Brief)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def _code(text: str, tag: str | None = None) -> dict:
    meta = {"tags": [tag]} if tag else {}
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def _notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (insider_dlc)",
                "language": "python",
                "name": "insider_dlc",
            },
            "language_info": {"name": "python", "version": "3.12.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_nb05() -> Path:
    cells = [
        _md(
            """# Assignment 2 — Notebook 05: SOC Handover Tool (`predict.py`), Forecast & CISO Brief (Task 5)

**Course:** Deep Learning in Cybersecurity (DLC), Weeks 3–4  
**Team:** Denis Revenko (`242425`) & Alibek Zharmuhambetuly (`242063`) — Group CS-2410  
**Aim:** Verify `predict.py` end-to-end on both URL and HDFS log CSVs, save handover predictions, forecast production behavior per 10,000 inputs, and deliver a concise 100–150 word CISO brief."""
        ),
        _code(
            """# [Screenshot T5-1] Steps 1 & 2: Run predict.py on redteam_urls.csv and 20 random Test HDFS blocks
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent

OUTPUTS_DIR = ROOT / "outputs"
MODELS_DIR = ROOT / "models"

# 1. Run predict.py on redteam_urls.csv
cmd_url = [
    sys.executable,
    str(ROOT / "predict.py"),
    str(ROOT / "redteam_urls.csv"),
    str(OUTPUTS_DIR / "redteam_predictions.csv"),
]
res_url = subprocess.run(cmd_url, capture_output=True, text=True, check=True)
print("=== Command 1: predict.py on redteam_urls.csv ===")
print(res_url.stdout.strip())

# 2. Run predict.py on 20 random HDFS blocks from held-out Test split
cmd_log = [
    sys.executable,
    str(ROOT / "predict.py"),
    "--input",
    str(OUTPUTS_DIR / "hdfs_sample20.csv"),
    "--output",
    str(OUTPUTS_DIR / "hdfs_sample20_predictions.csv"),
]
res_log = subprocess.run(cmd_log, capture_output=True, text=True, check=True)
print("\\n=== Command 2: predict.py on 20 random HDFS test blocks ===")
print(res_log.stdout.strip())

pd.set_option("display.max_colwidth", 65)
pd.set_option("display.width", 140)
print("\\n--- First 6 rows of outputs/redteam_predictions.csv ---")
rt_pred = pd.read_csv(OUTPUTS_DIR / "redteam_predictions.csv")
display(rt_pred.head(6))

print("\\n--- First 6 rows of outputs/hdfs_sample20_predictions.csv ---")
log_pred = pd.read_csv(OUTPUTS_DIR / "hdfs_sample20_predictions.csv")
display(log_pred.head(6))

# Check total saved model footprint (< 50 MB requirement)
model_sizes = {p.name: round(p.stat().st_size / 1e6, 3) for p in sorted(MODELS_DIR.iterdir()) if p.is_file()}
total_mb = round(sum(model_sizes.values()), 3)
print(f"\\nSaved model checkpoints ({total_mb:.3f} MB total, limit < 50 MB): {model_sizes}")
assert total_mb < 50.0""",
            tag="screenshot_T5_1",
        ),
        _code(
            """# Steps 3 & 4: Quantitative Production Forecast & 100-150 Word CISO Brief
t1 = json.loads((OUTPUTS_DIR / "task1_metrics.json").read_text(encoding="utf-8"))
t2 = json.loads((OUTPUTS_DIR / "task2_metrics.json").read_text(encoding="utf-8"))
t3 = json.loads((OUTPUTS_DIR / "task3_metrics.json").read_text(encoding="utf-8"))
t4 = json.loads((OUTPUTS_DIR / "task4_metrics.json").read_text(encoding="utf-8"))

cnn_t = t2["cnn_test_metrics"]
lstm_all = t4["lstm_test_all"]
lstm_uns = t4["lstm_test_unseen"]

# Compute exact Test-based alert rates per 10,000 inputs
url_test_alerts_per_10k = round(10_000 * (cnn_t["tp"] + cnn_t["fp"]) / cnn_t["n_samples"], 1)
url_test_fp_per_10k_legit = round(10_000 * cnn_t["fpr"], 1)
url_norm_fp_per_10k_legit = round(10_000 * t1["norm_val_metrics"]["fpr"], 1)

hdfs_test_alerts_per_10k = round(10_000 * (lstm_all["tp"] + lstm_all["fp"]) / lstm_all["n_samples"], 1)
hdfs_test_fp_per_10k_norm = round(10_000 * lstm_all["fpr"], 1)
hdfs_unseen_fp_per_10k_norm = round(10_000 * lstm_uns["fpr"], 1)

forecast_df = pd.DataFrame(
    [
        {
            "Detector / Traffic Regime": "Char-CNN — Unseen Domains (PhiUSIIL-like 42% phish)",
            "Expected PR-AUC": f"{cnn_t['pr_auc']:.4f}",
            "Expected Alerts / 10k": f"~{int(round(url_test_alerts_per_10k)):,} (~{int(round(url_test_fp_per_10k_legit))} FPs/10k legit)",
            "Justification": f"Held-out unseen-domain Test PR-AUC={cnn_t['pr_auc']:.4f}, Recall={cnn_t['recall']:.4f}, FPR={cnn_t['fpr']*100:.3f}%.",
        },
        {
            "Detector / Traffic Regime": "Char-CNN — Live University Mail (~1% phish, deep paths)",
            "Expected PR-AUC": "0.85–0.94",
            "Expected Alerts / 10k": f"~420–1,000+ (mostly FPs on non-www. links)",
            "Justification": f"Task 1 format check dropped Val PR-AUC by {t1['format_check_pr_auc_delta']:.4f} (FPR={t1['norm_val_metrics']['fpr']*100:.2f}%); Task 3 triggered 5/5 false alarms.",
        },
        {
            "Detector / Traffic Regime": "HDFS LSTM(64) — New Cluster Log Blocks (2.9% anom)",
            "Expected PR-AUC": f"{lstm_all['pr_auc']:.3f} ({lstm_uns['pr_auc']:.3f} unseen)",
            "Expected Alerts / 10k": f"~{int(round(hdfs_test_alerts_per_10k))} (~{int(round(hdfs_test_fp_per_10k_norm))} FPs/10k normal)",
            "Justification": f"Held-out Test PR-AUC={lstm_all['pr_auc']:.4f} (all) / {lstm_uns['pr_auc']:.4f} (unseen), FPR={lstm_all['fpr']*100:.3f}%.",
        },
    ]
)
display(forecast_df)

ciso_brief = (
    "We recommend deploying the HDFS LSTM log anomaly detector immediately for automated cluster alerting, "
    "paired with the event-count logistic regression baseline as a low-cost shadow check for early-sequence "
    "faults. On unseen HDFS blocks, the LSTM achieves 0.988 PR-AUC (0.961 on novel sequences) and generates "
    "roughly 290 alerts per 10,000 blocks with only ~6 false alarms per 10,000 normal blocks. Conversely, keep "
    "the character-level URL CNN in shadow monitoring rather than inline mail blocking. Although it yields ~3 "
    "false alarms per 10,000 PhiUSIIL-style homepage links (0.03% FPR), Task 3 red-teaming exposed a critical "
    "shortcut dependency on https://www. root formatting—causing 5/5 phishing evasions and 5/5 legitimate "
    "deep-link false alarms, projecting 420+ false alarms per 10,000 corporate emails. Next step: normalize "
    "URL prefixes and retrain on real university mail logs plus HTTPS phishing examples before inline rollout."
)
word_count = len(ciso_brief.split())
print(f"\\n=== CISO BRIEF ({word_count} words; required: 100-150) ===")
print(ciso_brief)
assert 100 <= word_count <= 150, f"CISO brief must be 100-150 words, got {word_count}"

# Ground-truth sanity check on the 20 random test blocks
s20_gt = pd.read_csv(OUTPUTS_DIR / "hdfs_sample20_with_labels.csv").merge(
    log_pred[["BlockId", "score", "alert"]], on="BlockId"
)
s20_correct = int((s20_gt["label"] == s20_gt["alert"]).sum())
print(f"\\nSanity check on 20 random Test blocks: {s20_correct}/20 exact matches (anomalies in sample: {int(s20_gt['label'].sum())}, alerts raised: {int(s20_gt['alert'].sum())})")

task5_out = {
    "model_sizes_mb": model_sizes,
    "total_models_mb": total_mb,
    "url_test_alerts_per_10k": url_test_alerts_per_10k,
    "url_test_fp_per_10k_legit": url_test_fp_per_10k_legit,
    "url_norm_fp_per_10k_legit": url_norm_fp_per_10k_legit,
    "hdfs_test_alerts_per_10k": hdfs_test_alerts_per_10k,
    "hdfs_test_fp_per_10k_norm": hdfs_test_fp_per_10k_norm,
    "hdfs_unseen_fp_per_10k_norm": hdfs_unseen_fp_per_10k_norm,
    "sample20_exact_matches": s20_correct,
    "sample20_true_anomalies": int(s20_gt["label"].sum()),
    "sample20_alerts": int(s20_gt["alert"].sum()),
    "ciso_brief": ciso_brief,
    "ciso_brief_words": word_count,
}
(OUTPUTS_DIR / "task5_metrics.json").write_text(json.dumps(task5_out, indent=2), encoding="utf-8")"""
        ),
        _md(
            """### Task 5 Question — Why Could Detectors Perform Worse on Real Traffic Even With a Correct Split?
Even with zero domain or block leakage between Train and Test, both splits come from the **same historical collection distribution**:
1. **Collection & formatting bias (URLs):** PhiUSIIL legitimate URLs are 100% `https://www.` homepages, whereas real university email traffic contains non-`www.` subdomains, query strings, cloud document links, and URL shorteners—causing sharp false-positive inflation and trivial attacker evasion under HTTPS.
2. **Base-rate & concept drift:** Live email phishing prevalence is much lower (~0.1–1% vs. 42.8% in PhiUSIIL), which collapses Precision at fixed FPR, while attackers continuously rotate TLDs, templates, and homoglyphs.
3. **System & schema evolution (HDFS):** Hadoop upgrades, new hardware failure modes, or changed log templates introduce unseen event IDs (`<UNK>`) and novel order patterns outside the training distribution."""
        ),
    ]
    out = NB_DIR / "05_handover.ipynb"
    out.write_text(json.dumps(_notebook(cells), indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(f"Built {build_nb05()}")
