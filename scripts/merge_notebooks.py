"""Merge all 5 Assignment 2 notebooks into a single unified end-to-end notebook:
`notebooks/DLC_A2_Operation_Night_Shift.ipynb`.

Preserves all screenshot tags (`screenshot_T1_1`..`screenshot_T5_1`) and ensures
clean sequential execution (`Restart & Run All`) from cell 1 to the end.
"""

from __future__ import annotations

import copy
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SOURCE_NOTEBOOKS = [
    ("01_urls_baseline.ipynb", "Part 1 — Task 1: Phishing URLs EDA, Domain-Disjoint Split & TF-IDF Baseline"),
    ("02_char_cnn.ipynb", "Part 1 — Task 2: Character-Level CNN in PyTorch"),
    ("03_redteam.ipynb", "Part 1 — Task 3: Red-Teaming the Character-Level CNN"),
    ("04_hdfs_rnn.ipynb", "Part 2 — Task 4: HDFS Log Sequence Anomaly Detection with LSTM"),
    ("05_handover.ipynb", "Part 3 — Task 5: SOC Handover (`predict.py`), Production Forecast & CISO Brief"),
]


def main() -> None:
    merged = nbformat.v4.new_notebook()
    merged.metadata = {
        "kernelspec": {
            "display_name": "Python 3 (insider_dlc)",
            "language": "python",
            "name": "insider_dlc",
        },
        "language_info": {"name": "python", "version": "3.12.10"},
    }

    merged.cells.append(
        nbformat.v4.new_markdown_cell(
            "# Assignment 2: Operation Night Shift — CNN for Phishing URLs & LSTM for HDFS Log Anomalies\n\n"
            "**Course:** Deep Learning in Cybersecurity (DLC), Weeks 3–4 — Astana IT University (Fall, 2026)  \n"
            "**Team (`Revenko_Zharmuhambetuly`):** Denis Revenko (`242425`) & Alibek Zharmuhambetuly (`242063`) — Group CS-2410  \n"
            "**Contents:** Unified end-to-end notebook covering all 5 tasks in order (Tasks 1–3: PhiUSIIL Phishing URLs + Char-CNN + Red-Team; "
            "Task 4: Loghub HDFS_v1 150k Stratified Sample + LSTM + Order Test; Task 5: `predict.py` Handover, Forecast & CISO Brief).  \n"
            "**Safety & Integrity Rules:** URLs are treated strictly as text strings (never visited or resolved); `seed = 42` throughout; "
            "all settings, vocabularies, epochs, and thresholds are selected exclusively on Validation; Test is evaluated once."
        )
    )

    for nb_name, section_title in SOURCE_NOTEBOOKS:
        nb_path = NB_DIR / nb_name
        nb = nbformat.read(nb_path, as_version=4)
        merged.cells.append(nbformat.v4.new_markdown_cell(f"---\n## {section_title}"))
        for idx, cell in enumerate(nb.cells):
            # Skip each individual notebook's redundant top H1 header cell
            if idx == 0 and cell.cell_type == "markdown" and cell.source.lstrip().startswith("# "):
                continue
            c = copy.deepcopy(cell)
            if c.cell_type == "code":
                c.execution_count = None
                c.outputs = []
            merged.cells.append(c)

    out_path = NB_DIR / "DLC_A2_Operation_Night_Shift.ipynb"
    nbformat.write(merged, out_path)
    n_code = sum(1 for c in merged.cells if c.cell_type == "code")
    n_md = sum(1 for c in merged.cells if c.cell_type == "markdown")
    print(f"Merged into {out_path} ({len(merged.cells)} cells: {n_md} markdown, {n_code} code)")


if __name__ == "__main__":
    main()
