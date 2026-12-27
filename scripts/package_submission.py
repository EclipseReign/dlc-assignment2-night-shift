"""Create and end-to-end verify the Moodle submission archive `DLC_A2_Revenko_Zharmuhambetuly.zip`.

Checks strictly against Assignment 2 Section 5.0:
  - Includes report PDF, all 5 executed notebooks, predict.py + src/, requirements.txt, README.md,
    saved models + thresholds (< 50 MB total), redteam_urls.csv & scored outputs.
  - Excludes ALL datasets (data/).
  - Extracts ZIP into a clean temp folder and runs `predict.py` on both URL and HDFS CSVs
    to prove standalone execution at the live oral defence.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEAM = "Revenko_Zharmuhambetuly"
ZIP_PATH = ROOT / f"DLC_A2_{TEAM}.zip"


def write_thresholds_json() -> Path:
    t1 = json.loads((ROOT / "outputs" / "task1_metrics.json").read_text(encoding="utf-8"))
    t2 = json.loads((ROOT / "outputs" / "task2_metrics.json").read_text(encoding="utf-8"))
    t4 = json.loads((ROOT / "outputs" / "task4_metrics.json").read_text(encoding="utf-8"))
    th = {
        "selection_policy": "Validation maximum positive F1 (seed=42; test split never used for tuning)",
        "url_tfidf_logreg": float(t1["raw_val_metrics"]["threshold"]),
        "url_char_cnn": float(t2["cnn_val_metrics"]["threshold"]),
        "hdfs_count_logreg": float(t4["count_val_metrics"]["threshold"]),
        "hdfs_lstm": float(t4["lstm_val_metrics"]["threshold"]),
    }
    out = ROOT / "models" / "thresholds.json"
    out.write_text(json.dumps(th, indent=2), encoding="utf-8")
    return out


def build_zip() -> Path:
    write_thresholds_json()

    include_files: list[tuple[Path, str]] = [
        # Report PDF right at archive root per Section 5.0
        (ROOT / "report" / f"DLC_A2_{TEAM}_report.pdf", f"DLC_A2_{TEAM}_report.pdf"),
        (ROOT / "README.md", "README.md"),
        (ROOT / "requirements.txt", "requirements.txt"),
        (ROOT / "predict.py", "predict.py"),
        (ROOT / "redteam_urls.csv", "redteam_urls.csv"),
    ]

    for rel_dir, patterns in [
        ("notebooks", ("0*.ipynb",)),
        ("src/night_shift", ("*.py",)),
        ("models", ("*.pt", "*.joblib", "*.json")),
        ("outputs", ("redteam_scored.csv", "redteam_predictions.csv", "hdfs_sample20.csv", "hdfs_sample20_predictions.csv", "task*_metrics.json", "fig_*.png")),
        ("tests", ("*.py",)),
    ]:
        base = ROOT / rel_dir
        for pat in patterns:
            for p in sorted(base.glob(pat)):
                if p.is_file():
                    include_files.append((p, p.relative_to(ROOT).as_posix()))

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arcname in include_files:
            assert not arcname.startswith("data/"), f"Dataset leak into ZIP: {arcname}"
            zf.write(src, arcname)

    # Verify contents & standalone execution from clean temp extraction
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = zf.namelist()
        assert not any("data/" in n or "PhiUSIIL" in n or "Event_traces" in n for n in names), "Dataset found in ZIP!"
        models_bytes = sum(zi.file_size for zi in zf.infolist() if zi.filename.startswith("models/"))
        models_mb = models_bytes / 1e6
        assert models_mb < 50.0, f"Models exceed 50 MB limit: {models_mb:.2f} MB"
        print(f"Created {ZIP_PATH.name} ({ZIP_PATH.stat().st_size / 1e6:.2f} MB compressed; {len(names)} files; models={models_mb:.3f} MB < 50 MB)")

        with tempfile.TemporaryDirectory() as td:
            zf.extractall(td)
            td_path = Path(td)
            # Standalone live test of predict.py from extracted Moodle archive!
            r1 = subprocess.run(
                [sys.executable, str(td_path / "predict.py"), str(td_path / "redteam_urls.csv"), str(td_path / "out_url.csv")],
                capture_output=True,
                text=True,
                check=True,
            )
            r2 = subprocess.run(
                [sys.executable, str(td_path / "predict.py"), "--input", str(td_path / "outputs" / "hdfs_sample20.csv"), "--output", str(td_path / "out_log.csv")],
                capture_output=True,
                text=True,
                check=True,
            )
            print("Standalone ZIP test 1:", r1.stdout.splitlines()[0])
            print("Standalone ZIP test 2:", r2.stdout.splitlines()[0])

    return ZIP_PATH


if __name__ == "__main__":
    build_zip()
