from functools import lru_cache
import pandas as pd
from app.core.config import DATA_PATH


@lru_cache(maxsize=1)
def load_dataset() -> pd.DataFrame:
    """Load and clean komdigi_hoaks.csv with standardized null fallbacks."""
    df = pd.read_csv(DATA_PATH)
    df["body_text"] = df["body_text"].fillna("").astype(str)
    df["title"] = df["title"].fillna("Tanpa Judul").astype(str)
    df["topics"] = df["topics"].fillna("Hoaks").astype(str)
    df["url"] = df["url"].fillna("#").astype(str)
    df["published_at"] = df["published_at"].fillna("").astype(str)
    df["view_count"] = pd.to_numeric(df["view_count"], errors="coerce").fillna(0).astype(int)

    # Fallback excerpt: first 200 chars of body_text when excerpt is null
    excerpt_series = df["excerpt"].fillna("").astype(str).str.strip()
    fallback_excerpt = df["body_text"].str.slice(0, 200).str.strip() + "..."
    df["excerpt_clean"] = excerpt_series.where(excerpt_series != "", fallback_excerpt)

    # Fallback image url: empty string if null (handled cleanly in UI)
    df["main_image_url"] = df["main_image_url"].fillna("").astype(str).str.strip()

    return df


def clear_dataset_cache() -> None:
    """Bersihkan cache dataset agar pembaruan CSV langsung terbaca."""
    load_dataset.cache_clear()

