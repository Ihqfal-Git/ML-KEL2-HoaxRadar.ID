"""Router Page 2: Arsip Klarifikasi (Penanggung jawab: Febri)."""

from __future__ import annotations

import html
import math
import re
import threading
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sklearn.feature_extraction.text import TfidfVectorizer

from app.core.config import TEMPLATES_DIR, TOPIC_BADGE_CLASSES
from app.core.data_loader import load_dataset

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Stopwords umum Bahasa Indonesia & frasa editorial rutin pada artikel Komdigi
_ARCHIVE_STOPWORDS = frozenset(
    {
        "ada", "adalah", "adanya", "agar", "akan", "akhir", "akhirnya", "aku",
        "antara", "apa", "apabila", "apakah", "atas", "atau", "awal", "bagai",
        "bagaimana", "bagi", "bagian", "bahkan", "bahwa", "baik", "bakal",
        "banyak", "bapak", "baru", "bawah", "beberapa", "begini", "begitu",
        "belum", "benar", "berada", "berapa", "berarti", "berbagai", "beri",
        "berikan", "berikut", "berikutnya", "berkata", "bersama", "besar",
        "biasa", "bila", "bisa", "boleh", "buat", "bukan", "bulan", "cara",
        "cukup", "cuma", "dalam", "dan", "dapat", "dari", "daripada", "datang",
        "demi", "demikian", "dengan", "depan", "di", "dia", "dibuat", "didapat",
        "digunakan", "dijelaskan", "dikatakan", "diketahui", "dilakukan",
        "dimaksud", "diminta", "dinyatakan", "disampaikan", "disebut",
        "disebutkan", "ditambahkan", "ditemukan", "diterima", "ditujukan",
        "diumumkan", "dua", "dulu", "empat", "enggak", "guna", "gunakan", "hal",
        "hampir", "hanya", "hari", "harus", "hingga", "ia", "ialah", "ibu",
        "ikut", "ingat", "ingin", "ini", "itu", "jadi", "jangan", "jauh",
        "jawab", "jelas", "jika", "jikalau", "juga", "jumlah", "justru", "kala",
        "kalau", "kalian", "kami", "kamu", "kan", "kapan", "karena", "kasus",
        "kata", "katanya", "ke", "kecil", "kedua", "keluar", "kembali",
        "kemudian", "kenapa", "kepada", "ketika", "khususnya", "kini", "kira",
        "kita", "kurang", "lagi", "lain", "lainnya", "lalu", "lama", "lanjut",
        "lebih", "lewat", "lima", "luar", "macam", "maka", "makin", "malah",
        "mampu", "mana", "masa", "masalah", "masih", "masing", "mau", "maupun",
        "melainkan", "melakukan", "melalui", "melihat", "memang", "memastikan",
        "memberi", "memberikan", "membuat", "memerlukan", "meminta", "memiliki",
        "memuat", "menambahkan", "mendapat", "mendapatkan", "mengajak",
        "mengaku", "mengalami", "mengambil", "mengatakan", "mengenai",
        "mengetahui", "menggunakan", "mengimbau", "mengingatkan", "mengunggah",
        "menjadi", "menjelaskan", "menuju", "menunjukkan", "menurut",
        "menyatakan", "menyebut", "menyebutkan", "mereka", "merupakan", "meski",
        "meskipun", "minta", "mirip", "misalnya", "mulai", "mungkin", "nah",
        "naik", "namun", "nanti", "oleh", "pada", "padahal", "pak", "paling",
        "panjang", "para", "pasti", "per", "perlu", "pernah", "pertama",
        "pihak", "pihaknya", "pukul", "pula", "pun", "punya", "saat", "saatnya",
        "saja", "saling", "sama", "sambil", "sampai", "sana", "sangat", "satu",
        "saya", "sebab", "sebagai", "sebagaimana", "sebagian", "sebaiknya",
        "sebanyak", "sebelum", "sebelumnya", "sebenarnya", "sebuah", "sebut",
        "secara", "sedang", "sedangkan", "sedikit", "segala", "segera",
        "sehingga", "sejak", "sejumlah", "sekadar", "sekali", "sekarang",
        "sekitar", "selain", "selalu", "selama", "selanjutnya", "seluruh",
        "semakin", "sementara", "sempat", "semua", "sendiri", "seolah",
        "seorang", "sepanjang", "seperti", "sering", "serta", "sesuai",
        "setelah", "setiap", "siap", "siapa", "sini", "soal", "suatu", "sudah",
        "supaya", "tadi", "tahu", "tahun", "tak", "tambah", "tampak", "tanpa",
        "tanya", "tapi", "telah", "tempat", "tengah", "tentang", "tentu",
        "tepat", "terakhir", "terdapat", "terdiri", "terhadap", "terjadi",
        "terkait", "terlalu", "terlihat", "termasuk", "ternyata", "tersebut",
        "tertentu", "terus", "terutama", "tetap", "tetapi", "tiap", "tidak",
        "tiga", "tinggi", "turut", "ujar", "ujarnya", "umum", "umumnya",
        "ungkap", "untuk", "usai", "waktu", "walau", "walaupun", "yaitu",
        "yakni", "yang",
        # Boilerplate editorial arsip klarifikasi Komdigi
        "komdigi", "kominfo", "hoaks", "klarifikasi", "disinformasi",
        "misinformasi", "penjelasan", "faktanya", "fakta", "dilansir",
        "beredar", "klaim", "unggahan", "informasi", "artikel", "situs",
        "laman", "resmi", "narasi", "konten", "publik", "masyarakat",
        "indonesia", "cek", "mengenai",
    }
)

_BRACKET_TAG_RE = re.compile(
    r"\[(?:hoaks|disinformasi|misinformasi|penipuan|klarifikasi)\]",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")

_CACHE_LOCK = threading.Lock()
_ARCHIVE_CACHE: dict[str, Any] = {}


def _clean_for_keywords(text: str) -> str:
    """Bersihkan teks untuk ekstraksi kata kunci pemicu yang relevan."""
    if not text:
        return ""
    cleaned = html.unescape(str(text))
    cleaned = _BRACKET_TAG_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MENTION_RE.sub(" ", cleaned)
    cleaned = cleaned.lower()
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    tokens = [
        tok for tok in cleaned.split()
        if len(tok) > 2 and tok not in _ARCHIVE_STOPWORDS
    ]
    return " ".join(tokens)


def _format_id(value: Any) -> str:
    """Konversi ID artikel menjadi string bersih tanpa akhiran '.0'."""
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def _get_archive_index(df: pd.DataFrame) -> dict[str, Any]:
    """Bangun dan cache DataFrame terurut + indeks TF-IDF sesuai instance load_dataset()."""
    cached = _ARCHIVE_CACHE.get("bundle")
    if cached is not None and cached["source_df"] is df:
        return cached

    with _CACHE_LOCK:
        cached = _ARCHIVE_CACHE.get("bundle")
        if cached is not None and cached["source_df"] is df:
            return cached

        sort_keys = pd.to_datetime(df["published_at"], errors="coerce")
        order = sort_keys.sort_values(ascending=False, na_position="last").index
        sorted_df = df.loc[order].reset_index(drop=True)

        search_blob = (
            sorted_df["title"].fillna("")
            + " "
            + sorted_df["excerpt_clean"].fillna("")
            + " "
            + sorted_df["body_text"].fillna("")
        ).str.lower()

        docs = [
            _clean_for_keywords(f"{title} {title} {body}")
            for title, body in zip(sorted_df["title"], sorted_df["body_text"])
        ]

        matrix = None
        feature_names = None
        if any(docs):
            try:
                vectorizer = TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=2 if len(sorted_df) >= 10 else 1,
                    sublinear_tf=True,
                )
                matrix = vectorizer.fit_transform(docs)
                feature_names = vectorizer.get_feature_names_out()
            except ValueError:
                matrix = None
                feature_names = None

        bundle = {
            "source_df": df,
            "sorted_df": sorted_df,
            "search_blob": search_blob,
            "docs": docs,
            "matrix": matrix,
            "feature_names": feature_names,
        }
        _ARCHIVE_CACHE["bundle"] = bundle
        return bundle


def _extract_reason_keywords(
    index_bundle: dict[str, Any],
    row_pos: int,
    top_k: int = 4,
) -> list[str]:
    """Ambil maksimal top_k kata kunci pemicu khas untuk artikel pada posisi row_pos."""
    matrix = index_bundle["matrix"]
    feature_names = index_bundle["feature_names"]
    keywords: list[str] = []
    used_words: set[str] = set()

    if matrix is not None and feature_names is not None:
        row_vec = matrix[row_pos]
        indices = row_vec.nonzero()[1]
        if len(indices) > 0:
            order = np.argsort(row_vec.data)[::-1]
            ranked_terms = [str(feature_names[indices[i]]) for i in order]

            for term in ranked_terms:
                term_words = set(term.split())
                if term_words & used_words:
                    continue
                keywords.append(term)
                used_words.update(term_words)
                if len(keywords) >= top_k:
                    return keywords

            for term in ranked_terms:
                if term not in keywords:
                    keywords.append(term)
                if len(keywords) >= top_k:
                    return keywords

    # Fallback jika kosakata TF-IDF kosong/terlalu sedikit
    doc_tokens = index_bundle["docs"][row_pos].split()
    for tok in doc_tokens:
        if tok not in keywords:
            keywords.append(tok)
        if len(keywords) >= top_k:
            break
    return keywords


@router.get("/arsip", response_class=HTMLResponse)
async def page_arsip(request: Request):
    """Render halaman Page 2: Arsip Klarifikasi Komdigi."""
    return templates.TemplateResponse(
        request=request,
        name="arsip.html",
        context={
            "active_page": "arsip",
            "topics": list(TOPIC_BADGE_CLASSES.keys()),
        },
    )


@router.get("/api/arsip")
async def api_arsip(
    q: str = Query(default="", description="Kata kunci pencarian judul atau isi klarifikasi"),
    topic: str = Query(default="", description="Filter kategori topik klarifikasi"),
    page: int = Query(default=1, ge=1, description="Nomor halaman"),
    limit: int = Query(default=12, ge=1, le=60, description="Jumlah kartu per halaman"),
):
    """Ambil daftar arsip klarifikasi dengan pencarian, filter topik, dan paginasi."""
    df = load_dataset()
    bundle = _get_archive_index(df)
    sorted_df = bundle["sorted_df"]
    search_blob = bundle["search_blob"]

    mask = pd.Series(True, index=sorted_df.index)

    topic_clean = topic.strip()
    if topic_clean and topic_clean.lower() not in {"all", "semua"}:
        mask &= sorted_df["topics"].str.lower() == topic_clean.lower()

    q_clean = q.strip().lower()
    if q_clean:
        for token in q_clean.split():
            mask &= search_blob.str.contains(token, regex=False)

    matched_positions = np.flatnonzero(mask.to_numpy())
    total = int(len(matched_positions))
    total_pages = math.ceil(total / limit) if total > 0 else 0

    start = (page - 1) * limit
    end = start + limit
    page_positions = matched_positions[start:end]

    items: list[dict[str, Any]] = []
    for pos in page_positions:
        row_pos = int(pos)
        row = sorted_df.iloc[row_pos]
        items.append(
            {
                "id": _format_id(row.get("id", "")),
                "title": str(row["title"]),
                "topic": str(row["topics"]),
                "published_at": str(row["published_at"]).strip()[:10],
                "main_image_url": str(row["main_image_url"]),
                "excerpt": str(row["excerpt_clean"]),
                "reason_keywords": _extract_reason_keywords(bundle, row_pos, top_k=4),
                "url": str(row["url"]),
            }
        )

    return {
        "items": items,
        "total": total,
        "page": page,
        "total_pages": total_pages,
    }
