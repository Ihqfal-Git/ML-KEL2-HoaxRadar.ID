"""Fungsi prediksi topik & cosine similarity matcher (Penanggung jawab: Zackri)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from app.core.config import CLASSIFIER_PATH, MATCHER_PATH
from app.ml.train import clean_text


@lru_cache(maxsize=1)
def _load_classifier():
    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Model classifier tidak ditemukan di {CLASSIFIER_PATH}. "
            "Jalankan 'python -m app.ml.train' terlebih dahulu."
        )
    return joblib.load(CLASSIFIER_PATH)


@lru_cache(maxsize=1)
def _load_matcher() -> dict[str, Any]:
    if not MATCHER_PATH.exists():
        raise FileNotFoundError(
            f"Model similarity matcher tidak ditemukan di {MATCHER_PATH}. "
            "Jalankan 'python -m app.ml.train' terlebih dahulu."
        )
    return joblib.load(MATCHER_PATH)


def clear_model_cache() -> None:
    """Bersihkan cache model di memori (dipanggil setelah retrain)."""
    _load_classifier.cache_clear()
    _load_matcher.cache_clear()


def _extract_trigger_keywords(
    classifier, cleaned_text: str, predicted_topic: str, top_k: int = 5
) -> list[str]:
    """Ambil 3-5 kata/frasa paling berpengaruh dari teks input untuk kelas prediksi."""
    if not cleaned_text:
        return []

    tfidf = classifier.named_steps["tfidf"]
    clf = classifier.named_steps["clf"]
    vec = tfidf.transform([cleaned_text])
    indices = vec.nonzero()[1]
    if len(indices) == 0:
        return [tok for tok in cleaned_text.split()[:top_k]]

    feature_names = tfidf.get_feature_names_out()
    weights = vec.data

    classes = list(clf.classes_)
    class_idx = classes.index(predicted_topic) if predicted_topic in classes else 0

    coef_vector = None
    calibrated = getattr(clf, "calibrated_classifiers_", None)
    if calibrated:
        coefs = []
        for cal in calibrated:
            est = getattr(cal, "estimator", None)
            if est is not None and hasattr(est, "coef_"):
                coef_mat = est.coef_
                if coef_mat.ndim == 2 and class_idx < coef_mat.shape[0]:
                    coefs.append(coef_mat[class_idx])
        if coefs:
            coef_vector = np.mean(coefs, axis=0)

    scored_terms: list[tuple[float, str]] = []
    for col_idx, tfidf_val in zip(indices, weights):
        term = str(feature_names[col_idx])
        if coef_vector is not None:
            class_boost = max(float(coef_vector[col_idx]), 0.0)
            score = float(tfidf_val) * (1.0 + class_boost)
        else:
            score = float(tfidf_val)
        scored_terms.append((score, term))

    scored_terms.sort(key=lambda item: item[0], reverse=True)

    keywords: list[str] = []
    for _, term in scored_terms:
        if term not in keywords:
            keywords.append(term)
        if len(keywords) >= top_k:
            break
    return keywords


def _find_similar_articles(matcher: dict[str, Any], cleaned_text: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Cari top_k artikel Klarifikasi Komdigi paling mirip via Cosine Similarity."""
    if not cleaned_text:
        return []

    query_vec = matcher["vectorizer"].transform([cleaned_text])
    scores = cosine_similarity(query_vec, matcher["matrix"]).ravel()
    top_indices = np.argsort(scores)[::-1][:top_k]

    articles = matcher["articles"]
    results: list[dict[str, Any]] = []
    for idx in top_indices:
        meta = articles[int(idx)]
        results.append(
            {
                "title": meta["title"],
                "topic": meta["topic"],
                "published_at": meta["published_at"],
                "similarity": round(float(scores[int(idx)] * 100), 1),
                "excerpt": meta["excerpt"],
                "url": meta["url"],
            }
        )
    return results


def predict_text(text: str) -> dict[str, Any]:
    """Prediksi kategori modus hoaks, kata pemicu, dan artikel Komdigi paling mirip."""
    raw_text = (text or "").strip()
    if len(raw_text) < 10:
        raise ValueError("Teks input terlalu pendek (minimal 10 karakter).")

    cleaned = clean_text(raw_text)
    if not cleaned:
        # Fallback minimal bila seluruh kata terhapus stopword/simbol
        cleaned = raw_text.lower()

    classifier = _load_classifier()
    matcher = _load_matcher()

    probs = classifier.predict_proba([cleaned])[0]
    classes = list(classifier.classes_)

    ranked = sorted(
        zip(classes, probs),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    predicted_topic = str(ranked[0][0])
    confidence = round(float(ranked[0][1] * 100), 1)
    top_topics = [
        {"topic": str(topic), "probability": round(float(prob * 100), 1)}
        for topic, prob in ranked[:3]
    ]

    trigger_keywords = _extract_trigger_keywords(classifier, cleaned, predicted_topic, top_k=5)
    similar_articles = _find_similar_articles(matcher, cleaned, top_k=3)

    return {
        "predicted_topic": predicted_topic,
        "confidence": confidence,
        "top_topics": top_topics,
        "trigger_keywords": trigger_keywords,
        "similar_articles": similar_articles,
    }
