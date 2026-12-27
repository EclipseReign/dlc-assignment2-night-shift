# Assignment 2: Operation Night Shift — CNN for Phishing URLs & LSTM for HDFS Log Anomalies

**Course:** Deep Learning in Cybersecurity (DLC), Weeks 3–4 — Astana IT University (Fall, 2026)  
**Team (`Revenko_Zharmuhambetuly`):** Denis Revenko (`242425`) & Alibek Zharmuhambetuly (`242063`), Group CS-2410  
**Report:** [`report/DLC_A2_Revenko_Zharmuhambetuly_report.pdf`](report/DLC_A2_Revenko_Zharmuhambetuly_report.pdf)

---

## 1. Key Verified Results (Seed = 42, Zero Leakage, Single Held-Out Test Pass)

### Case 1: Phishing URLs (PhiUSIIL — 235,795 URLs, 70/15/15 Domain-Disjoint Split)
| Model / Audit | Val PR-AUC | Test PR-AUC | Test F1 | Precision | Recall | Test FPR | Model Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF (3–5 char n-grams) + LogReg (`C=10`) — Raw | `0.99914` | `0.99950` | `0.99787` | `0.99939` | `0.99636` | `0.0447%` | `7.59 MB` |
| TF-IDF Format Check (normalized: stripped `http(s)://`, `www.`, `/`) | `0.94647` (`-0.0527`) | — | — | — | — | `4.20%` (Val) | — |
| **PyTorch `CharURLCNN`** (`23,073` params, `V=73, L=75`) | **`0.99924`** | `0.99932` | **`0.99824`** | **`0.99959`** | **`0.99690`** | **`0.0298%`** | **`0.096 MB`** |
| **Task 3 Red-Team (`redteam_urls.csv`, 10 synthetic URLs)** | — | — | **10/10 fooled** | `5/5` evasions (`0.003–0.013`) | `5/5` false alarms (`1.000`) | — | — |

### Case 2: HDFS Log Anomalies (Loghub `HDFS_v1` — 150,000 Stratified Blocks, 2.93% Anomalies)
| Model | Subset | Val τ* | Test PR-AUC | Test F1 | Precision | Recall | Test FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Event-Count + LogReg (`balanced`) | All Test (`n=22,500`) | `0.7035` | `0.94981` | `0.97914` | `0.9619` | `0.9970` | `0.1190%` |
| **PyTorch `HDFSLogLSTM`** (`21,553` params, `L=32`) | All Test (`n=22,500`) | `0.9869` | **`0.98844`** | `0.97409` | **`0.9786`** | `0.9697` | **`0.0641%`** |
| Event-Count + LogReg (`balanced`) | Unseen Seqs (`n=858`) | `0.7035` | `0.89007` | `0.94017` | `0.8967` | `0.9880` | `2.7496%` |
| **PyTorch `HDFSLogLSTM`** (`21,553` params, `L=32`) | Unseen Seqs (`n=858`) | `0.9869` | **`0.96109`** | `0.92121` | **`0.9325`** | `0.9102` | **`1.5919%`** |
| **Order Test (Shuffled Events, Same Counts)** | All Test (`n=22,500`) | `0.9869` | **`0.04071`** (`Δ=-0.9477`) | `0.08428` | `0.0447` | `0.7451` | `48.08%` |

- **Total saved model footprint (`models/`):** `7.78 MB` (well under the `50 MB` limit).

---

## 2. Where to Put the Datasets (Not Included in Submission ZIP / Repo)

Run the automated downloader (or place files manually at these exact paths):
```powershell
python scripts/download_datasets.py
```
Expected local paths:
- `data/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv` — from [UCI Dataset ID 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
- `data/hdfs/preprocessed/Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` — from [Zenodo Loghub HDFS_v1 (Record 8196385)](https://zenodo.org/records/8196385)

---

## 3. Exact Run Order

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Download datasets:**
   ```powershell
   python scripts/download_datasets.py
   ```
3. **Execute the unified notebook end-to-end (`Restart & Run All`):**
   - `notebooks/DLC_A2_Operation_Night_Shift.ipynb` — covers all 5 tasks sequentially:
     - **Part 1 — Task 1:** PhiUSIIL EDA, domain-disjoint split, TF-IDF baseline & format check
     - **Part 1 — Task 2:** PyTorch `CharURLCNN` training & single held-out Test benchmark
     - **Part 1 — Task 3:** 10 manual synthetic red-team URLs (`redteam_urls.csv`)
     - **Part 2 — Task 4:** HDFS 150k stratified sample, Count baseline vs. `HDFSLogLSTM`, order test & 3 template cases
     - **Part 3 — Task 5:** `predict.py` handover verification, production forecast & CISO brief
4. **Run automated anti-leakage & CLI unit tests:**
   ```powershell
   pytest -v
   ```

---

## 4. Live Oral Defence Handover Tool (`predict.py`)

Scores any CSV containing a `url` column (using `models/char_cnn.pt`) or an `events` column (using `models/hdfs_lstm.pt`) and appends `score` (`0..1`) and `alert` (`0`/`1`):
```powershell
# Score phishing URLs
python predict.py redteam_urls.csv outputs/redteam_predictions.csv

# Score HDFS log sequences
python predict.py --input outputs/hdfs_sample20.csv --output outputs/hdfs_sample20_predictions.csv

# Minimal single-argument invocation (writes <input_stem>_predictions.csv)
python predict.py hidden_case_file.csv
```
