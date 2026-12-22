"""Pipeline training & evaluasi model klasifikasi + similarity matcher."""
from datetime import datetime, timezone
import json
import re
import time
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.core.config import CLASSIFIER_PATH, MATCHER_PATH, METRICS_PATH, MODELS_DIR
from app.core.data_loader import load_dataset

INDONESIAN_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "pada", "dengan",
    "adalah", "sebagai", "oleh", "dalam", "tidak", "akan", "atau", "juga",
    "tersebut", "bisa", "ada", "sudah", "saat", "karena", "bahwa", "dapat",
    "telah", "lebih", "mereka", "kita", "kami", "anda", "saya", "dia", "ia",
    "hal", "seperti", "bagi", "namun", "tetapi", "tapi", "jika", "bila",
    "agar", "supaya", "masih", "belum", "hanya", "saja", "pun", "lagi",
    "atau", "serta", "maupun", "antara", "sebuah", "suatu", "para", "semua",
    "setiap", "seluruh", "secara", "melalui", "tentang", "atas", "bawah",
    "kepada", "terhadap", "hingga", "sampai", "sejak", "selama", "sebelum",
    "sesudah", "setelah", "ketika", "sedang", "pernah", "harus", "wajib",
}


def clean_text(text: str) -> str:
    """Bersihkan URL, tag HTML, angka berlebih, dan stopword Bahasa Indonesia."""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if len(t) > 2 and t not in INDONESIAN_STOPWORDS]
    return " ".join(tokens)


def train_and_save_stream(source_label: str = "Dataset Lokal (data/komdigi_hoaks.csv)"):
    """Generator training bertahap yang mengirim progress & cuplikan output tiap langkah."""
    t_start = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    yield {"type": "status", "stage": "acquisition", "message": f"Memuat dataset dari {source_label}..."}
    df = load_dataset()
    null_excerpt_count = int(df["excerpt"].isna().sum()) if "excerpt" in df.columns else 0
    sample_raw = [
        {
            "title": row["title"],
            "topic": row["topics"],
            "published_at": str(row["published_at"])[:10],
            "body_preview": row["body_text"][:110].strip() + "...",
        }
        for _, row in df.head(3).iterrows()
    ]
    acq_data = {
        "source": source_label,
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "samples": sample_raw,
    }
    yield {"type": "stage", "key": "acquisition", "data": acq_data}

    yield {"type": "status", "stage": "cleaning", "message": "Membersihkan teks, stopword, dan membangun kosakata TF-IDF..."}
    combined_raw = (df["title"] + " " + df["body_text"]).tolist()
    cleaned_texts = [clean_text(t) for t in combined_raw]
    labels = df["topics"].tolist()

    sample_cleaning = [
        {
            "before": combined_raw[i][:140].strip() + "...",
            "after": cleaned_texts[i][:140].strip() + "...",
        }
        for i in range(min(2, len(combined_raw)))
    ]

    X_train, X_test, y_train, y_test = train_test_split(
        cleaned_texts, labels, test_size=0.2, stratify=labels, random_state=42
    )
    tfidf_vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)
    X_train_vec = tfidf_vectorizer.fit_transform(X_train)
    vocab_size = len(tfidf_vectorizer.vocabulary_)

    cln_data = {
        "null_excerpt_filled": null_excerpt_count,
        "stopwords_removed": len(INDONESIAN_STOPWORDS),
        "vocab_size": vocab_size,
        "samples": sample_cleaning,
    }
    yield {"type": "stage", "key": "cleaning", "data": cln_data}

    yield {"type": "status", "stage": "training", "message": "Melatih model LogisticRegression (class_weight=balanced)..."}
    t_train_start = time.perf_counter()
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, C=2.0, random_state=42)
    clf.fit(X_train_vec, y_train)
    train_duration = round(time.perf_counter() - t_train_start, 2)

    classifier_pipeline = Pipeline([
        ("tfidf", tfidf_vectorizer),
        ("clf", clf),
    ])

    trn_data = {
        "train_size": len(X_train),
        "test_size": len(X_test),
        "algorithm": "TF-IDF (1-2 gram) + LogisticRegression (class_weight=balanced)",
        "duration_sec": train_duration,
    }
    yield {"type": "stage", "key": "training", "data": trn_data}

    yield {"type": "status", "stage": "ready", "message": "Mengevaluasi model, membangun indeks similarity, dan menyimpan artefak..."}
    y_pred = classifier_pipeline.predict(X_test)
    classes = list(classifier_pipeline.classes_)
    report = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

    per_class = [
        {
            "topic": cls,
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in classes
    ]

    acc = round(float(accuracy_score(y_test, y_pred)), 4)
    macro_f1 = round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4)
    weighted_f1 = round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4)

    rdy_data = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "artifacts": [
            "models/hoax_classifier.joblib",
            "models/tfidf_matcher.joblib",
            "models/metrics.json",
        ],
        "status": f"Model siap digunakan di seluruh halaman website (total {round(time.perf_counter() - t_start, 2)}s)",
    }

    metrics = {
        "algorithm": "TF-IDF (1-2 gram) + LogisticRegression (class_weight=balanced)",
        "dataset_rows": int(len(df)),
        "trained_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "classes": classes,
        "per_class": per_class,
        "confusion_matrix": cm,
        "pipeline_stages": {
            "acquisition": acq_data,
            "cleaning": cln_data,
            "training": trn_data,
            "ready": rdy_data,
        },
    }

    # Bangun indeks TF-IDF untuk similarity search (judul+isi dan judul saja)
    matcher_vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    tfidf_matrix = matcher_vectorizer.fit_transform(cleaned_texts)
    cleaned_titles = [clean_text(re.sub(r"^\[.*?\]\s*", "", t)) for t in df["title"].tolist()]
    title_matrix = matcher_vectorizer.transform(cleaned_titles)

    articles_meta = [
        {
            "title": row["title"],
            "topic": row["topics"],
            "published_at": str(row["published_at"])[:10],
            "excerpt": row["excerpt_clean"],
            "url": row["url"],
        }
        for _, row in df.iterrows()
    ]

    joblib.dump(classifier_pipeline, CLASSIFIER_PATH)
    joblib.dump(
        {
            "vectorizer": matcher_vectorizer,
            "matrix": tfidf_matrix,
            "title_matrix": title_matrix,
            "articles": articles_meta,
        },
        MATCHER_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    yield {"type": "stage", "key": "ready", "data": rdy_data}
    yield {"type": "done", "metrics": metrics}


def train_and_save(source_label: str = "Dataset Lokal (data/komdigi_hoaks.csv)") -> dict:
    """Latih model klasifikasi dan simpan seluruh artefak ke folder models/."""
    final_metrics = {}
    for event in train_and_save_stream(source_label=source_label):
        if event["type"] == "done":
            final_metrics = event["metrics"]
    return final_metrics


if __name__ == "__main__":
    result = train_and_save()
    print(
        f"Training selesai! Rows={result['dataset_rows']}, "
        f"Accuracy={result['accuracy']:.2%}, Macro-F1={result['macro_f1']:.2%}"
    )
