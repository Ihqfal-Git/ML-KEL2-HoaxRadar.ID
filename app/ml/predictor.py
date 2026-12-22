"""Inferensi topik hoaks, kata kunci pemicu, dan cosine similarity matcher."""
from functools import lru_cache
import re
import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from app.core.config import CLASSIFIER_PATH, MATCHER_PATH
from app.ml.train import clean_text


@lru_cache(maxsize=1)
def _load_artifacts():
    if not CLASSIFIER_PATH.exists() or not MATCHER_PATH.exists():
        raise FileNotFoundError("Model belum dilatih. Jalankan python -m app.ml.train terlebih dahulu.")
    classifier = joblib.load(CLASSIFIER_PATH)
    matcher = joblib.load(MATCHER_PATH)
    return classifier, matcher


def reload_models() -> None:
    """Bersihkan cache model agar model baru setelah retrain langsung aktif."""
    _load_artifacts.cache_clear()


def _extract_trigger_keywords(classifier, cleaned: str, top_k: int = 5) -> list[str]:
    tfidf = classifier.named_steps["tfidf"]
    vec = tfidf.transform([cleaned])
    if vec.nnz == 0:
        return []
    feature_names = tfidf.get_feature_names_out()
    indices = vec.indices
    scores = vec.data
    top_order = np.argsort(scores)[::-1][:top_k]
    return [str(feature_names[indices[i]]) for i in top_order]


def predict_text(text: str) -> dict:
    """Prediksi topik hoaks, probabilitas Top 3, kata pemicu, dan 3 artikel mirip."""
    classifier, matcher = _load_artifacts()
    cleaned = clean_text(text)

    if not cleaned:
        cleaned = text.lower().strip()

    probs = classifier.predict_proba([cleaned])[0]
    classes = list(classifier.classes_)
    sorted_idx = np.argsort(probs)[::-1]

    top_topics = [
        {
            "topic": classes[i],
            "probability": round(float(probs[i]) * 100, 1),
        }
        for i in sorted_idx[:3]
    ]

    predicted_topic = top_topics[0]["topic"]
    confidence = top_topics[0]["probability"]
    trigger_keywords = _extract_trigger_keywords(classifier, cleaned, top_k=5)

    # Cosine similarity terhadap judul+isi maupun judul saja (ambil nilai tertinggi)
    cleaned_for_match = clean_text(re.sub(r"^\[.*?\]\s*", "", text)) or cleaned
    query_vec = matcher["vectorizer"].transform([cleaned_for_match])
    sims_full = cosine_similarity(query_vec, matcher["matrix"]).flatten()
    if "title_matrix" in matcher:
        sims_title = cosine_similarity(query_vec, matcher["title_matrix"]).flatten()
        sims = np.maximum(sims_full, sims_title)
    else:
        sims = sims_full
    sorted_sim_idx = np.argsort(sims)[::-1]

    def _build_article(idx: int) -> dict:
        art = matcher["articles"][idx]
        return {
            "title": art["title"],
            "topic": art["topic"],
            "published_at": art["published_at"],
            "similarity": round(float(sims[idx]) * 100, 1),
            "excerpt": art["excerpt"],
            "url": art["url"],
        }

    min_similarity_pct = 5.0
    similar_articles = []
    similar_by_topic: dict[str, list[dict]] = {cls: [] for cls in classes}

    for idx in sorted_sim_idx:
        sim_score = float(sims[idx]) * 100
        if sim_score < min_similarity_pct:
            break
        item = _build_article(int(idx))
        similar_articles.append(item)

        topic_name = item["topic"]
        if topic_name in similar_by_topic:
            similar_by_topic[topic_name].append(item)

    return {
        "predicted_topic": predicted_topic,
        "confidence": confidence,
        "top_topics": top_topics,
        "trigger_keywords": trigger_keywords,
        "similar_articles": similar_articles,
        "similar_by_topic": similar_by_topic,
    }
