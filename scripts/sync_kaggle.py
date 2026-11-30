"""Skrip auto-sync dataset Komdigi dari Kaggle menggunakan kagglehub (Penanggung jawab: Ihqfal)."""
import shutil
import sys
from pathlib import Path

import kagglehub

from app.core.config import DATA_PATH
from app.core.data_loader import load_dataset
from app.ml.train import train_and_evaluate

KAGGLE_DATASET_SLUG = "ireddragonicy/indonesian-hoax-news-dataset"


def sync_from_kaggle(dataset_slug: str = KAGGLE_DATASET_SLUG, force: bool = True) -> Path:
    """Unduh dataset terbaru dari Kaggle via kagglehub dan salin ke data/komdigi_hoaks.csv."""
    downloaded_dir = Path(kagglehub.dataset_download(dataset_slug, force_download=force))
    source_csv = downloaded_dir / "komdigi_hoaks.csv"
    if not source_csv.exists():
        raise FileNotFoundError(f"komdigi_hoaks.csv tidak ditemukan di {downloaded_dir}")

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_csv, DATA_PATH)
    load_dataset.cache_clear()
    return DATA_PATH


if __name__ == "__main__":
    try:
        saved_path = sync_from_kaggle(force=True)
        metrics = train_and_evaluate()
        print(f"Sync & retrain sukses ({saved_path})! Rows={metrics['dataset_rows']}, Macro-F1={metrics['macro_f1']:.2%}")
    except Exception as exc:
        print(f"Gagal sync dari Kaggle: {exc}", file=sys.stderr)
        sys.exit(1)
