"""Generate Notebooks 01_urls_baseline.ipynb and 02_char_cnn.ipynb for Assignment 2 Part 1."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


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


def build_nb01() -> Path:
    cells = [
        _md(
            """# Assignment 2 — Notebook 01: Phishing URLs EDA, Domain Split & TF-IDF Baseline (Task 1)

**Course:** Deep Learning in Cybersecurity (DLC), Weeks 3–4  
**Team:** Denis Revenko (`242425`) & Alibek Zharmuhambetuly (`242063`) — Group CS-2410  
**Safety rule:** All URLs are treated strictly as text strings; no URL is ever visited, opened, or resolved."""
        ),
        _code(
            """import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from night_shift.config import MODELS_DIR, OUTPUTS_DIR, PHIUSIIL_CSV, SEED, set_seed
from night_shift.metrics import select_max_f1_threshold
from night_shift.urls import load_phiusiil, normalize_url

set_seed(SEED)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Step 1: Load PhiUSIIL and invert label so 1 = phishing, 0 = legitimate
df = load_phiusiil(PHIUSIIL_CSV)
n_rows = len(df)
n_phish = int((df["label"] == 1).sum())
n_legit = int((df["label"] == 0).sum())
n_domains = int(df["Domain"].nunique())
n_domains_nowww = int(df["Domain"].str.removeprefix("www.").nunique())

print(f"Total rows            : {n_rows:,}")
print(f"Legitimate (label = 0): {n_legit:,} ({100.0 * n_legit / n_rows:.2f}%)")
print(f"Phishing   (label = 1): {n_phish:,} ({100.0 * n_phish / n_rows:.2f}%)")
print(f"Unique Domains (raw)  : {n_domains:,} (without leading 'www.': {n_domains_nowww:,})")
df.head(5)"""
        ),
        _code(
            """# [Screenshot T1-1] Step 2: Class comparison & shortcut discovery
df["url_len"] = df["URL"].str.len()
df["starts_https"] = df["URL"].str.lower().str.startswith("https://")
df["has_www"] = df["URL"].str.lower().str.contains("www.", regex=False)
df["ends_slash"] = df["URL"].str.endswith("/")

summary_rows = []
for lbl, name in [(0, "Legitimate (0)"), (1, "Phishing (1)")]:
    sub = df[df["label"] == lbl]
    summary_rows.append(
        {
            "Class": name,
            "Count": len(sub),
            "Mean Len": round(float(sub["url_len"].mean()), 2),
            "Median Len": round(float(sub["url_len"].median()), 1),
            "P95 Len": round(float(sub["url_len"].quantile(0.95)), 1),
            "Starts https:// (%)": round(float(sub["starts_https"].mean() * 100), 2),
            "Contains www. (%)": round(float(sub["has_www"].mean() * 100), 2),
            "Ends with / (%)": round(float(sub["ends_slash"].mean() * 100), 2),
        }
    )

class_comp_df = pd.DataFrame(summary_rows)
display(class_comp_df)

# Quantify single-feature shortcut power (predicting phishing when NOT starting with https:// or NOT containing www.)
legit_https = class_comp_df.loc[0, "Starts https:// (%)"]
phish_https = class_comp_df.loc[1, "Starts https:// (%)"]
legit_www = class_comp_df.loc[0, "Contains www. (%)"]
phish_www = class_comp_df.loc[1, "Contains www. (%)"]
print(
    f"Shortcut alert -> 'https://' appears in {legit_https:.2f}% of legitimate vs {phish_https:.2f}% of phishing URLs; "
    f"'www.' appears in {legit_www:.2f}% of legitimate vs {phish_www:.2f}% of phishing URLs!"
)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=140)
clip_max = int(df["url_len"].quantile(0.99))
axes[0].hist(
    df.loc[df["label"] == 0, "url_len"].clip(upper=clip_max),
    bins=45,
    alpha=0.65,
    density=True,
    label="Legitimate (0)",
    color="#2b6cb0",
)
axes[0].hist(
    df.loc[df["label"] == 1, "url_len"].clip(upper=clip_max),
    bins=45,
    alpha=0.65,
    density=True,
    label="Phishing (1)",
    color="#c53030",
)
axes[0].axvline(df["url_len"].quantile(0.95), color="#1a202c", linestyle="--", lw=1.2, label=f"95th pct = {int(df['url_len'].quantile(0.95))}")
axes[0].set_title("URL Length Distribution (clipped at 99th pct)")
axes[0].set_xlabel("Character Length")
axes[0].set_ylabel("Density")
axes[0].legend(fontsize=8.5)
axes[0].grid(alpha=0.25)

feats = ["Starts https://", "Contains www.", "Ends with /"]
leg_vals = [legit_https, legit_www, class_comp_df.loc[0, "Ends with / (%)"]]
phi_vals = [phish_https, phish_www, class_comp_df.loc[1, "Ends with / (%)"]]
x = np.arange(len(feats))
w = 0.35
b1 = axes[1].bar(x - w / 2, leg_vals, w, label="Legitimate (0)", color="#2b6cb0")
b2 = axes[1].bar(x + w / 2, phi_vals, w, label="Phishing (1)", color="#c53030")
axes[1].set_xticks(x)
axes[1].set_xticklabels(feats)
axes[1].set_ylim(0, 115)
axes[1].set_ylabel("Share of URLs (%)")
axes[1].set_title("Formatting Shortcuts Separating Classes")
axes[1].legend(fontsize=8.5)
axes[1].grid(axis="y", alpha=0.25)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        axes[1].annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.5), ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "fig_t1_url_eda.png", dpi=180, bbox_inches="tight")
plt.show()""",
            tag="screenshot_T1_1",
        ),
        _code(
            """# [Screenshot T1-2] Step 3: Leakage-free 70/15/15 domain-grouped split (seed=42)
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
train_idx, temp_idx = next(gss1.split(df, df["label"], groups=df["Domain"]))

temp_df = df.iloc[temp_idx]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
val_rel, test_rel = next(gss2.split(temp_df, temp_df["label"], groups=temp_df["Domain"]))
val_idx = temp_idx[val_rel]
test_idx = temp_idx[test_rel]

train_df = df.iloc[train_idx].reset_index(drop=True)
val_df = df.iloc[val_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)

tr_dom, va_dom, te_dom = set(train_df["Domain"]), set(val_df["Domain"]), set(test_df["Domain"])
overlap_tr_va = len(tr_dom & va_dom)
overlap_tr_te = len(tr_dom & te_dom)
overlap_va_te = len(va_dom & te_dom)
assert overlap_tr_va == 0 and overlap_tr_te == 0 and overlap_va_te == 0

split_summary = pd.DataFrame(
    [
        {"Split": "Train (70%)", "Rows": len(train_df), "Unique Domains": len(tr_dom), "Phishing (%)": round(train_df["label"].mean() * 100, 2)},
        {"Split": "Validation (15%)", "Rows": len(val_df), "Unique Domains": len(va_dom), "Phishing (%)": round(val_df["label"].mean() * 100, 2)},
        {"Split": "Test (15%)", "Rows": len(test_df), "Unique Domains": len(te_dom), "Phishing (%)": round(test_df["label"].mean() * 100, 2)},
    ]
)
display(split_summary)
print(
    f"Zero-domain-overlap check PASSED -> "
    f"Train∩Val={overlap_tr_va}, Train∩Test={overlap_tr_te}, Val∩Test={overlap_va_te}"
)

# Save exact split indices for Notebook 02 (Char-CNN)
np.savez_compressed(OUTPUTS_DIR / "url_split_indices.npz", train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)""",
            tag="screenshot_T1_2",
        ),
        _code(
            """# [Screenshot T1-3] Steps 4 & 5: TF-IDF char n-gram (3-5) Logistic Regression baseline + format check
vec_raw = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, dtype=np.float32)
X_tr_raw = vec_raw.fit_transform(train_df["URL"])
X_va_raw = vec_raw.transform(val_df["URL"])
y_tr = train_df["label"].to_numpy()
y_va = val_df["label"].to_numpy()

print(f"Raw TF-IDF vocabulary size (fitted on Train only): {len(vec_raw.vocabulary_):,}")

tuning_rows = []
best_c, best_val_ap, best_clf = None, -1.0, None
for c_val in (0.1, 1.0, 10.0):
    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf.fit(X_tr_raw, y_tr)
    va_probs = clf.predict_proba(X_va_raw)[:, 1]
    va_ap = float(average_precision_score(y_va, va_probs))
    tuning_rows.append({"URL Mode": "Raw URL", "C": c_val, "Val PR-AUC": round(va_ap, 6)})
    if va_ap > best_val_ap:
        best_val_ap = va_ap
        best_c = c_val
        best_clf = clf

# Lock validation threshold (max F1) for the winning raw TF-IDF baseline
raw_val_probs = best_clf.predict_proba(X_va_raw)[:, 1]
tfidf_val_res = select_max_f1_threshold(y_va, raw_val_probs)

# Step 5: Format check — normalise URLs (lower-case, strip http(s)://, leading www., trailing /)
tr_norm = train_df["URL"].map(normalize_url)
va_norm = val_df["URL"].map(normalize_url)

vec_norm = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, dtype=np.float32)
X_tr_norm = vec_norm.fit_transform(tr_norm)
X_va_norm = vec_norm.transform(va_norm)

clf_norm = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=SEED)
clf_norm.fit(X_tr_norm, y_tr)
norm_val_probs = clf_norm.predict_proba(X_va_norm)[:, 1]
norm_val_ap = float(average_precision_score(y_va, norm_val_probs))
norm_val_res = select_max_f1_threshold(y_va, norm_val_probs)

tuning_rows.append({"URL Mode": "Normalized (Format Check)", "C": best_c, "Val PR-AUC": round(norm_val_ap, 6)})
results_df = pd.DataFrame(tuning_rows)
display(results_df)

drop_ap = best_val_ap - norm_val_ap
print(f"Best Raw TF-IDF C={best_c} | Val PR-AUC={best_val_ap:.6f} | Val max-F1={tfidf_val_res['f1']:.4f} at tau={tfidf_val_res['threshold']:.4f}")
print(f"Normalized Format Check  | Val PR-AUC={norm_val_ap:.6f} | Val max-F1={norm_val_res['f1']:.4f} | Delta PR-AUC={-drop_ap:+.6f}")

# Save compact TF-IDF baseline bundle (under models/)
joblib.dump(
    {"vectorizer": vec_raw, "classifier": best_clf, "threshold": tfidf_val_res["threshold"], "best_c": best_c},
    MODELS_DIR / "tfidf_logreg_baseline.joblib",
    compress=3,
)

task1_out = {
    "n_rows": n_rows,
    "n_legit": n_legit,
    "n_phish": n_phish,
    "phish_pct": round(100.0 * n_phish / n_rows, 4),
    "n_unique_domains": n_domains,
    "n_unique_domains_nowww": n_domains_nowww,
    "class_comparison": summary_rows,
    "split_summary": split_summary.to_dict(orient="records"),
    "zero_overlap": {"tr_va": overlap_tr_va, "tr_te": overlap_tr_te, "va_te": overlap_va_te},
    "raw_vocab_size": len(vec_raw.vocabulary_),
    "norm_vocab_size": len(vec_norm.vocabulary_),
    "tuning": tuning_rows,
    "best_c": best_c,
    "raw_val_metrics": tfidf_val_res,
    "norm_val_metrics": norm_val_res,
    "format_check_pr_auc_delta": round(norm_val_ap - best_val_ap, 6),
}
(OUTPUTS_DIR / "task1_metrics.json").write_text(json.dumps(task1_out, indent=2), encoding="utf-8")
print(f"Saved TF-IDF baseline ({(MODELS_DIR / 'tfidf_logreg_baseline.joblib').stat().st_size / 1e6:.2f} MB) and task1_metrics.json")""",
            tag="screenshot_T1_3",
        ),
        _md(
            """### Task 1 Questions — Concise Answers
1. **Why split by domain and not by URL?** Multiple URLs often share the same domain (different paths or query parameters). A random URL-level split places pages from the same domain into both Train and Test, allowing a classifier to memorize domain strings instead of generalizing to newly registered phishing domains encountered in a live SOC.
2. **Which shortcut did we find, and what does the format check reveal?** In PhiUSIIL, almost all legitimate URLs start with `https://` and include `www.` (and often lack a trailing path), whereas phishing URLs overwhelmingly omit `www.` and far more frequently use `http://`. Stripping scheme (`http://`/`https://`), leading `www.`, and trailing `/` in the format check quantifies how much of the baseline's near-perfect validation PR-AUC relies on collection/formatting artifacts rather than genuinely malicious domain or path structure."""
        ),
    ]
    out = NB_DIR / "01_urls_baseline.ipynb"
    out.write_text(json.dumps(_notebook(cells), indent=2), encoding="utf-8")
    return out


def build_nb02() -> Path:
    cells = [
        _md(
            """# Assignment 2 — Notebook 02: Character-Level CNN for Phishing URLs (Task 2)

**Course:** Deep Learning in Cybersecurity (DLC), Weeks 3–4  
**Team:** Denis Revenko (`242425`) & Alibek Zharmuhambetuly (`242063`) — Group CS-2410  
**Evaluation rule:** Architecture, stopping epoch, and F1 threshold are chosen strictly on Validation; Test is evaluated **once** at the end."""
        ),
        _code(
            """import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from night_shift.config import MODELS_DIR, OUTPUTS_DIR, PHIUSIIL_CSV, SEED, get_device, set_seed
from night_shift.metrics import compute_metrics, select_max_f1_threshold
from night_shift.urls import build_char_vocab, encode_urls, load_phiusiil

set_seed(SEED)
device = get_device()
print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

# Load PhiUSIIL and exact domain-grouped splits from Task 1
df = load_phiusiil(PHIUSIIL_CSV)
idx = np.load(OUTPUTS_DIR / "url_split_indices.npz")
train_df = df.iloc[idx["train_idx"]].reset_index(drop=True)
val_df = df.iloc[idx["val_idx"]].reset_index(drop=True)
test_df = df.iloc[idx["test_idx"]].reset_index(drop=True)

# Step 1: Character vocabulary from Train split only (0=PAD, 1=UNK) and max length L from Train 95th pct
char_vocab = build_char_vocab(train_df["URL"])
max_len = int(np.ceil(train_df["URL"].str.len().quantile(0.95)))
max_len = max(max_len, 64)  # ensure clean length >= 95th percentile

X_tr = encode_urls(train_df["URL"], char_vocab, max_len)
X_va = encode_urls(val_df["URL"], char_vocab, max_len)
X_te = encode_urls(test_df["URL"], char_vocab, max_len)
y_tr = train_df["label"].to_numpy(dtype=np.float32)
y_va = val_df["label"].to_numpy(dtype=np.float32)
y_te = test_df["label"].to_numpy(dtype=np.float32)

print(f"Train char vocab size V = {len(char_vocab)} (0=PAD, 1=UNK) | Chosen max length L = {max_len} (Train P95 = {int(train_df['URL'].str.len().quantile(0.95))})")
print(f"Encoded tensor shapes -> Train: {X_tr.shape}, Val: {X_va.shape}, Test: {X_te.shape}")"""
        ),
        _code(
            """# [Screenshot T2-1] Step 2: Character-level CNN class & trainable parameter count
class CharURLCNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32, num_filters: int = 128, kernel_size: int = 5, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, num_filters, kernel_size=kernel_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x).transpose(1, 2)   # (B, 32, L)
        feat = self.relu(self.conv(emb))          # (B, 128, L - 4)
        pooled = feat.max(dim=2).values           # (B, 128) global max pooling
        return self.fc(self.dropout(pooled)).squeeze(-1)


set_seed(SEED)
model = CharURLCNN(vocab_size=len(char_vocab), embed_dim=32, num_filters=128, kernel_size=5, dropout=0.3).to(device)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(model)
print(f"\\nTrainable parameters: {n_params:,}")""",
            tag="screenshot_T2_1",
        ),
        _code(
            """# [Screenshot T2-2] Step 3: PyTorch training loop with pos_weight, Adam(1e-3), and early stopping (patience=2)
batch_size = 256
max_epochs = 10
patience = 2

train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)), batch_size=512, shuffle=False)
test_loader = DataLoader(TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te)), batch_size=512, shuffle=False)

n_pos = float((y_tr == 1).sum())
n_neg = float((y_tr == 0).sum())
pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

@torch.no_grad()
def eval_loader(net: nn.Module, loader: DataLoader) -> tuple[float, np.ndarray]:
    net.eval()
    total_loss, n_seen = 0.0, 0
    probs_all = []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = net(xb)
        loss = criterion(logits, yb)
        total_loss += float(loss.item()) * len(yb)
        n_seen += len(yb)
        probs_all.append(torch.sigmoid(logits).cpu().numpy())
    return total_loss / n_seen, np.concatenate(probs_all)

history = []
best_val_ap, best_epoch, wait = -1.0, 0, 0
best_state = None
t0 = time.perf_counter()

print(f"pos_weight = {pos_weight.item():.4f} (neg={int(n_neg):,}, pos={int(n_pos):,})")
for epoch in range(1, max_epochs + 1):
    model.train()
    tr_loss_sum, tr_seen = 0.0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        tr_loss_sum += float(loss.item()) * len(yb)
        tr_seen += len(yb)

    tr_loss = tr_loss_sum / tr_seen
    va_loss, va_probs = eval_loader(model, val_loader)
    va_ap = float(average_precision_score(y_va, va_probs))
    history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "val_pr_auc": va_ap})

    marker = ""
    if va_ap > best_val_ap + 1e-6:
        best_val_ap = va_ap
        best_epoch = epoch
        wait = 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        marker = " *best*"
    else:
        wait += 1

    print(f"Epoch {epoch:02d}/{max_epochs} | train_loss={tr_loss:.5f} | val_loss={va_loss:.5f} | val_pr_auc={va_ap:.6f}{marker}")
    if wait >= patience:
        print(f"Early stopping triggered at epoch {epoch} (best epoch = {best_epoch}, best val PR-AUC = {best_val_ap:.6f}).")
        break

train_time_s = time.perf_counter() - t0
model.load_state_dict(best_state)
print(f"Training completed in {train_time_s:.1f}s | Restored best checkpoint from epoch {best_epoch}")""",
            tag="screenshot_T2_2",
        ),
        _code(
            """# [Screenshot T2-3] Learning curves (Loss & Validation PR-AUC)
hist_df = pd.DataFrame(history)
fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), dpi=140)
axes[0].plot(hist_df["epoch"], hist_df["train_loss"], marker="o", label="Train Loss", color="#2b6cb0")
axes[0].plot(hist_df["epoch"], hist_df["val_loss"], marker="s", label="Validation Loss", color="#c53030")
axes[0].axvline(best_epoch, color="#2f855a", linestyle="--", lw=1.2, label=f"Best epoch ({best_epoch})")
axes[0].set_title("Char-CNN Training & Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Weighted BCE Loss")
axes[0].legend(fontsize=8.5)
axes[0].grid(alpha=0.25)

axes[1].plot(hist_df["epoch"], hist_df["val_pr_auc"], marker="o", color="#2f855a", label="Validation PR-AUC")
axes[1].axvline(best_epoch, color="#2f855a", linestyle="--", lw=1.2, label=f"Best = {best_val_ap:.5f}")
axes[1].set_title("Char-CNN Validation PR-AUC")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("PR-AUC")
axes[1].legend(fontsize=8.5)
axes[1].grid(alpha=0.25)

plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "fig_t2_cnn_learning_curves.png", dpi=180, bbox_inches="tight")
plt.show()""",
            tag="screenshot_T2_3",
        ),
        _code(
            """# [Screenshot T2-4] Step 4: Validation threshold selection & single held-out Test evaluation (CNN vs TF-IDF)
_, cnn_val_probs = eval_loader(model, val_loader)
cnn_val_res = select_max_f1_threshold(y_va, cnn_val_probs)
cnn_tau = cnn_val_res["threshold"]

# Save final Char-CNN checkpoint with vocab, max_len, and locked validation threshold
ckpt_path = MODELS_DIR / "char_cnn.pt"
torch.save(
    {
        "state_dict": best_state,
        "vocab": char_vocab,
        "max_len": max_len,
        "embed_dim": 32,
        "num_filters": 128,
        "kernel_size": 5,
        "dropout": 0.3,
        "threshold": cnn_tau,
        "best_epoch": best_epoch,
        "trainable_params": n_params,
    },
    ckpt_path,
)

# Load Task 1 TF-IDF baseline & locked threshold
tfidf_bundle = joblib.load(MODELS_DIR / "tfidf_logreg_baseline.joblib")
tfidf_tau = float(tfidf_bundle["threshold"])

# --- Evaluate BOTH models ONCE on the held-out Test split ---
_, cnn_test_probs = eval_loader(model, test_loader)
cnn_test_res = compute_metrics(y_te, cnn_test_probs, cnn_tau)

X_te_tfidf = tfidf_bundle["vectorizer"].transform(test_df["URL"])
tfidf_test_probs = tfidf_bundle["classifier"].predict_proba(X_te_tfidf)[:, 1]
tfidf_test_res = compute_metrics(y_te, tfidf_test_probs, tfidf_tau)

test_table = pd.DataFrame(
    [
        {
            "Model": "TF-IDF (3-5g) + LogReg",
            "Val τ*": round(tfidf_tau, 4),
            "Test PR-AUC": round(tfidf_test_res["pr_auc"], 6),
            "Test F1": round(tfidf_test_res["f1"], 5),
            "Precision": round(tfidf_test_res["precision"], 5),
            "Recall": round(tfidf_test_res["recall"], 5),
            "FPR (%)": round(tfidf_test_res["fpr"] * 100, 4),
        },
        {
            "Model": "PyTorch Char-CNN",
            "Val τ*": round(cnn_tau, 4),
            "Test PR-AUC": round(cnn_test_res["pr_auc"], 6),
            "Test F1": round(cnn_test_res["f1"], 5),
            "Precision": round(cnn_test_res["precision"], 5),
            "Recall": round(cnn_test_res["recall"], 5),
            "FPR (%)": round(cnn_test_res["fpr"] * 100, 4),
        },
    ]
)
display(test_table)

cm = np.array([[cnn_test_res["tn"], cnn_test_res["fp"]], [cnn_test_res["fn"], cnn_test_res["tp"]]])
print(f"CNN Confusion Matrix (Test, n={len(y_te):,}): TN={cm[0,0]:,}, FP={cm[0,1]:,}, FN={cm[1,0]:,}, TP={cm[1,1]:,}")
print(f"Saved Char-CNN checkpoint: {ckpt_path.name} ({ckpt_path.stat().st_size / 1e3:.1f} KB)")

fig, ax = plt.subplots(figsize=(4.8, 3.8), dpi=140)
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Pred Legit (0)", "Pred Phish (1)"])
ax.set_yticklabels(["True Legit (0)", "True Phish (1)"])
ax.set_title("Char-CNN Held-Out Test Confusion Matrix")
for i in range(2):
    for j in range(2):
        color = "white" if cm[i, j] > cm.max() / 2 else "black"
        row_pct = 100.0 * cm[i, j] / cm[i].sum()
        ax.text(j, i, f"{cm[i,j]:,}\\n({row_pct:.2f}%)", ha="center", va="center", color=color, fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "fig_t2_cnn_confusion_matrix.png", dpi=180, bbox_inches="tight")
plt.show()

task2_out = {
    "vocab_size": len(char_vocab),
    "max_len": max_len,
    "trainable_params": n_params,
    "pos_weight": round(float(pos_weight.item()), 4),
    "best_epoch": best_epoch,
    "train_time_s": round(train_time_s, 2),
    "history": history,
    "cnn_val_metrics": cnn_val_res,
    "cnn_test_metrics": cnn_test_res,
    "tfidf_test_metrics": tfidf_test_res,
}
(OUTPUTS_DIR / "task2_metrics.json").write_text(json.dumps(task2_out, indent=2), encoding="utf-8")""",
            tag="screenshot_T2_4",
        ),
        _md(
            """### Task 2 Questions — Concise Answers
1. **What does a kernel of size 5 look at in a URL, and why use global max pooling?** Each `Conv1d(kernel_size=5)` filter slides across every 5-character window (5-gram) of the URL—matching tokens such as `https`, `://ww`, `.php?`, `login`, `verif`, or suspicious TLDs—and global max pooling takes the strongest activation of each filter anywhere along the URL, giving translation invariance regardless of whether a phishing cue appears in the scheme, subdomain, or deep path.
2. **Is the CNN worth it compared with TF-IDF?** We compare their Test PR-AUC, F1, FPR, and model footprint directly in the table above: Char-CNN achieves comparable or superior detection in just ~100 KB (`~24k` parameters vs. hundreds of thousands of sparse TF-IDF n-grams), though both models can exploit dataset formatting shortcuts—which we probe next in Task 3."""
        ),
    ]
    out = NB_DIR / "02_char_cnn.ipynb"
    out.write_text(json.dumps(_notebook(cells), indent=2), encoding="utf-8")
    return out


def main() -> None:
    p1 = build_nb01()
    p2 = build_nb02()
    print(f"Built {p1} and {p2}")


if __name__ == "__main__":
    main()
