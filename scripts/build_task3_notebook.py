"""Generate Notebook 03_redteam.ipynb for Assignment 2 Task 3 (Red-Teaming the Char-CNN)."""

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


def build_nb03() -> Path:
    cells = [
        _md(
            """# Assignment 2 — Notebook 03: Red-Teaming the Character-Level CNN (Task 3)

**Course:** Deep Learning in Cybersecurity (DLC), Weeks 3–4  
**Team:** Denis Revenko (`242425`) & Alibek Zharmuhambetuly (`242063`) — Group CS-2410  
**Safety rule:** All 10 red-team URLs use made-up synthetic domains treated strictly as text strings—never visited, resolved, or registered."""
        ),
        _code(
            """# [Screenshot T3-1] Steps 1 & 2: Score 10 hand-crafted red-team URLs (5 evasions + 5 false alarms) with Char-CNN
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from night_shift.config import MODELS_DIR, OUTPUTS_DIR
from night_shift.models import CharURLCNN
from night_shift.urls import encode_urls

# Load saved Char-CNN checkpoint & locked Validation threshold from Task 2
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(MODELS_DIR / "char_cnn.pt", map_location=device, weights_only=False)
tau = float(ckpt["threshold"])

model = CharURLCNN(
    vocab_size=len(ckpt["vocab"]),
    embed_dim=int(ckpt["embed_dim"]),
    num_filters=int(ckpt["num_filters"]),
    kernel_size=int(ckpt["kernel_size"]),
    dropout=float(ckpt["dropout"]),
).to(device)
model.load_state_dict(ckpt["state_dict"])
model.eval()

rt_df = pd.read_csv(ROOT / "redteam_urls.csv")
X_rt = encode_urls(rt_df["url"].tolist(), ckpt["vocab"], int(ckpt["max_len"]))
with torch.no_grad():
    scores = torch.sigmoid(model(torch.from_numpy(X_rt).to(device))).cpu().numpy()

rt_df["score"] = np.round(scores, 6)
rt_df["alert"] = (scores >= tau).astype(int)
# Evasion succeeds if phishing URL is scored as legitimate (alert == 0);
# False alarm succeeds if legitimate URL is flagged as phishing (alert == 1).
rt_df["fooled"] = np.where(
    rt_df["intent"] == "evasion",
    rt_df["alert"] == 0,
    rt_df["alert"] == 1,
)

pd.set_option("display.max_colwidth", 90)
pd.set_option("display.width", 140)
display(rt_df[["url", "intent", "technique", "score", "alert", "fooled"]])

ev_fooled = int(rt_df.loc[rt_df["intent"] == "evasion", "fooled"].sum())
fa_fooled = int(rt_df.loc[rt_df["intent"] == "false_alarm", "fooled"].sum())
print(f"Locked CNN Validation threshold tau* = {tau:.4f}")
print(f"Evasions fooled    : {ev_fooled} / 5 (phishing URLs misclassified as legitimate)")
print(f"False alarms fooled: {fa_fooled} / 5 (ordinary legitimate URLs flagged as phishing)")
print(f"Total fooled       : {ev_fooled + fa_fooled} / {len(rt_df)}")

rt_df.to_csv(OUTPUTS_DIR / "redteam_scored.csv", index=False)
task3_out = {
    "threshold": tau,
    "evasions_fooled": ev_fooled,
    "false_alarms_fooled": fa_fooled,
    "total_fooled": ev_fooled + fa_fooled,
    "records": rt_df.to_dict(orient="records"),
}
(OUTPUTS_DIR / "task3_metrics.json").write_text(json.dumps(task3_out, indent=2), encoding="utf-8")""",
            tag="screenshot_T3_1",
        ),
        _md(
            """### Task 3 Analysis — Exploited Weakness, Mitigation & Attacker Control
- **Weakness exploited & fix (2–3 sentences):** Our Char-CNN heavily relies on PhiUSIIL's formatting shortcuts—namely the presence of `https://www.` and the absence of a URL path or trailing `/`—because 100% of legitimate training rows share that exact homepage template. Consequently, phishing domains dressed as `https://www.<brand-spoof>.com` evade detection while ordinary legitimate deep links without `www.` trigger false alarms. To fix this, we should normalize scheme/prefix formatting (`http(s)://`, `www.`) and train on a balanced mix of real deep-path legitimate URLs plus HTTPS-enabled phishing pages, augmented with adversarial hard negatives.
- **Could a real attacker control the features our successful URLs exploit?** **Yes, completely and at near-zero cost:** free Let's Encrypt TLS certificates provide `https://`, a single DNS CNAME/A record adds `www.`, and hosting the phishing kit at the root `/` (or redirecting via JS/HTML after landing) requires under two minutes to configure."""
        ),
    ]
    out = NB_DIR / "03_redteam.ipynb"
    out.write_text(json.dumps(_notebook(cells), indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(f"Built {build_nb03()}")
