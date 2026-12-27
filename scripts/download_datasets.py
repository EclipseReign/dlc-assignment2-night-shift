"""Download and extract the exact Assignment 2 datasets (PhiUSIIL + Loghub HDFS_v1).

Only extracts the required CSVs:
  - data/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv
  - data/hdfs/preprocessed/Event_traces.csv
  - data/hdfs/preprocessed/anomaly_label.csv
  - data/hdfs/preprocessed/HDFS.log_templates.csv
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

PHIUSIIL_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
HDFS_URL = "https://zenodo.org/api/records/8196385/files/HDFS_v1.zip/content"


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already downloaded: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total and (done // (25 * 1024 * 1024)) != ((done - len(chunk)) // (25 * 1024 * 1024)):
                        print(f"  ... {done / 1e6:.1f} / {total / 1e6:.1f} MB")
    tmp.replace(dest)
    print(f"[done] {dest.name}: {dest.stat().st_size / 1e6:.2f} MB")
    return dest


def setup_phiusiil() -> Path:
    out_dir = DATA_DIR / "phiusiil"
    csv_path = out_dir / "PhiUSIIL_Phishing_URL_Dataset.csv"
    if csv_path.exists() and csv_path.stat().st_size > 10_000_000:
        print(f"[skip] {csv_path} already present ({csv_path.stat().st_size / 1e6:.2f} MB)")
        return csv_path

    zip_path = download_file(PHIUSIIL_URL, out_dir / "phiusiil.zip")
    with zipfile.ZipFile(zip_path) as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        print("PhiUSIIL zip CSV members:", csv_members)
        target = csv_members[0]
        with zf.open(target) as src, csv_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"[extracted] {csv_path} ({csv_path.stat().st_size / 1e6:.2f} MB)")
    return csv_path


def setup_hdfs() -> Path:
    out_dir = DATA_DIR / "hdfs"
    prep_dir = out_dir / "preprocessed"
    required = ("Event_traces.csv", "anomaly_label.csv", "HDFS.log_templates.csv")
    if all((prep_dir / name).exists() and (prep_dir / name).stat().st_size > 0 for name in required):
        print(f"[skip] HDFS preprocessed files already present in {prep_dir}")
        return prep_dir

    zip_path = download_file(HDFS_URL, out_dir / "HDFS_v1.zip")
    prep_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        print("HDFS_v1.zip entries:", names)
        for req in required:
            matches = [n for n in names if n.endswith(req)]
            if not matches:
                raise FileNotFoundError(f"Could not find {req} inside HDFS_v1.zip")
            dest = prep_dir / req
            with zf.open(matches[0]) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"[extracted] {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
    return prep_dir


def main() -> None:
    setup_phiusiil()
    setup_hdfs()
    print("All Assignment 2 datasets ready.")


if __name__ == "__main__":
    main()
