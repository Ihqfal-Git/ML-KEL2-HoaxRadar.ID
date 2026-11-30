"""Skrip training model ML & evaluasi (Penanggung jawab: Zackri)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import html
import json
import re
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.core.config import CLASSIFIER_PATH, MATCHER_PATH, METRICS_PATH, MODELS_DIR
from app.core.data_loader import load_dataset

CANONICAL_CLASSES = [
    "Hoaks",
    "Penipuan",
    "Pejabat Publik",
    "Masyarakat Digital",
    "Program/Kebijakan",
    "Kesehatan",
]

INDONESIAN_STOPWORDS = frozenset(
    {
        "ada", "adalah", "adanya", "adapun", "agak", "agar", "akan", "akankah",
        "akhir", "akhiri", "akhirnya", "aku", "akulah", "amat", "anda", "andalah",
        "antar", "antara", "antaranya", "apa", "apaan", "apabila", "apakah",
        "apalagi", "apatah", "artinya", "asal", "asalkan", "atas", "atau",
        "ataukah", "ataupun", "awal", "awalnya", "bagai", "bagaikan", "bagaimana",
        "bagaimanakah", "bagaimanapun", "bagi", "bagian", "bahkan", "bahwa",
        "bahwasanya", "baik", "bakal", "bakalan", "balik", "banyak", "bapak",
        "baru", "bawah", "beberapa", "begini", "beginian", "beginikah",
        "beginilah", "begitu", "begitukah", "begitulah", "begitupun", "bekerja",
        "belakang", "belakangan", "belum", "belumlah", "benar", "benarkah",
        "benarlah", "berada", "berakhir", "berakhirlah", "berakhirnya", "berapa",
        "berapakah", "berapalah", "berapapun", "berarti", "berawal", "berbagai",
        "berdatangan", "beri", "berikan", "berikut", "berikutnya", "berjumlah",
        "berkali", "berkata", "berkehendak", "berkeinginan", "berkenaan",
        "berlainan", "berlalu", "berlangsung", "berlebihan", "bermacam",
        "bermaksud", "bermula", "bersama", "bersiap", "bertanya", "berturut",
        "bertutur", "berujar", "berupa", "besar", "betul", "betulkah", "biasa",
        "biasanya", "bila", "bilakah", "bisa", "bisakah", "boleh", "bolehkah",
        "bolehlah", "buat", "bukan", "bukankah", "bukanlah", "bukannya", "bulan",
        "bung", "cara", "caranya", "cukup", "cukupkah", "cukuplah", "cuma",
        "dahulu", "dalam", "dan", "dapat", "dari", "daripada", "datang", "dekat",
        "demi", "demikian", "demikianlah", "dengan", "depan", "di", "dia",
        "diakhiri", "diakhirinya", "dialah", "diantara", "diantaranya", "diberi",
        "diberikan", "diberikannya", "dibuat", "dibuatnya", "didapat",
        "didatangkan", "digunakan", "diibaratkan", "diibaratkannya", "diingat",
        "diingatkan", "diinginkan", "dijawab", "dijelaskan", "dijelaskannya",
        "dikarenakan", "dikatakan", "dikatakannya", "dikerjakan", "diketahui",
        "diketahuinya", "dikira", "dilakukan", "dilalui", "dilihat", "dimaksud",
        "dimaksudkan", "dimaksudkannya", "dimaksudnya", "diminta", "dimintai",
        "dimisalkan", "dimulai", "dimulailah", "dimulainya", "dimungkinkan",
        "dini", "dipastikan", "diperbuat", "diperbuatnya", "dipergunakan",
        "diperkirakan", "diperlihatkan", "diperlukan", "diperlukannya",
        "dipersoalkan", "dipertanyakan", "dipunyai", "diri", "dirinya",
        "disampaikan", "disebut", "disebutkan", "disebutkannya", "disini",
        "disinilah", "ditambahkan", "ditandaskan", "ditanya", "ditanyai",
        "ditanyakan", "ditegaskan", "ditujukan", "ditunjuk", "ditunjuki",
        "ditunjukkan", "ditunjukkannya", "ditunjuknya", "dituturkan",
        "dituturkannya", "diucapkan", "diucapkannya", "diungkapkan", "dong",
        "dua", "dulu", "empat", "enggak", "enggaknya", "entah", "entahlah",
        "guna", "gunakan", "hal", "hampir", "hanya", "hanyalah", "hari",
        "harus", "haruslah", "harusnya", "hendak", "hendaklah", "hendaknya",
        "hingga", "ia", "ialah", "ibarat", "ibaratkan", "ibaratnya", "ibu",
        "ikut", "ingat", "ingin", "inginkah", "inginkan", "ini", "inikah",
        "inilah", "itu", "itukah", "itulah", "jadi", "jadilah", "jadinya",
        "jangan", "jangankan", "janganlah", "jauh", "jawab", "jawaban",
        "jawabnya", "jelas", "jelaskan", "jelaslah", "jelasnya", "jika",
        "jikalau", "juga", "jumlah", "jumlahnya", "justru", "kala", "kalau",
        "kalaulah", "kalaupun", "kalian", "kami", "kamilah", "kamu", "kamulah",
        "kan", "kapan", "kapankah", "kapanpun", "karena", "karenanya", "kasus",
        "kata", "katakan", "katakanlah", "katanya", "ke", "keadaan", "kebetulan",
        "kecil", "kedua", "keduanya", "keinginan", "kelak", "kelihatan",
        "kelihatannya", "keluar", "kembali", "kemudian", "kemungkinan",
        "kemungkinannya", "kenapa", "kepada", "kepadanya", "kesampaian",
        "keseluruhan", "keseluruhannya", "keterlaluan", "ketika", "khususnya",
        "kini", "kinilah", "kira", "kiranya", "kita", "kitalah", "kok", "kurang",
        "lagi", "lagian", "lah", "lain", "lainnya", "lalu", "lama", "lamanya",
        "lanjut", "lanjutnya", "lebih", "lewat", "lima", "luar", "macam",
        "maka", "makanya", "makin", "malah", "malahan", "mampu", "mampukah",
        "mana", "manakala", "manalagi", "masa", "masalah", "masalahnya",
        "masih", "masihkah", "masing", "mau", "maupun", "melainkan",
        "melakukan", "melalui", "melihat", "melihatnya", "memang", "memastikan",
        "memberi", "memberikan", "membuat", "memerlukan", "memihak", "meminta",
        "memintakan", "memisalkan", "memperbuat", "mempergunakan",
        "memperkirakan", "memperlihatkan", "mempersiapkan", "mempersoalkan",
        "mempertanyakan", "mempunyai", "memulai", "memungkinkan", "menaiki",
        "menambahkan", "menandaskan", "menanti", "menantikan", "menanya",
        "menanyai", "menanyakan", "mendapat", "mendapatkan", "mendatang",
        "mendatangi", "mendatangkan", "menegaskan", "mengakhiri", "mengapa",
        "mengatakan", "mengatakannya", "mengenai", "mengerjakan", "mengetahui",
        "menggunakan", "menghendaki", "mengibaratkan", "mengibaratkannya",
        "mengingat", "mengingatkan", "menginginkan", "mengira", "mengucapkan",
        "mengucapkannya", "mengungkapkan", "menjadi", "menjawab", "menjelaskan",
        "menuju", "menunjuk", "menunjuki", "menunjukkan", "menunjuknya",
        "menurut", "menuturkan", "menyampaikan", "menyangkut", "menyatakan",
        "menyebutkan", "menyeluruh", "menyiapkan", "merasa", "mereka",
        "merekalah", "merupakan", "meski", "meskipun", "meyakini", "meyakinkan",
        "minta", "mirip", "misal", "misalkan", "misalnya", "mula", "mulai",
        "mulailah", "mulanya", "mungkin", "mungkinkah", "nah", "naik", "namun",
        "nanti", "nantinya", "nyaris", "nyatanya", "oleh", "olehnya", "pada",
        "padahal", "padanya", "pak", "paling", "panjang", "pantas", "para",
        "pasti", "pastilah", "penting", "pentingnya", "per", "percuma", "perlu",
        "perlukah", "perlunya", "pernah", "persoalan", "pertama", "pertanyaan",
        "pertanyakan", "pihak", "pihaknya", "pukul", "pula", "pun", "punya",
        "rasa", "rasanya", "rata", "rupanya", "saat", "saatnya", "saja",
        "sajalah", "saling", "sama", "sambil", "sampai", "sampaikan", "sana",
        "sangat", "sangatlah", "satu", "saya", "sayalah", "se", "sebab",
        "sebabnya", "sebagai", "sebagaimana", "sebagainya", "sebagian",
        "sebaik", "sebaiknya", "sebaliknya", "sebanyak", "sebegini", "sebegitu",
        "sebelum", "sebelumnya", "sebenarnya", "seberapa", "sebesar",
        "sebetulnya", "sebisanya", "sebuah", "sebut", "sebutlah", "sebutnya",
        "secara", "secukupnya", "sedang", "sedangkan", "sedemikian", "sedikit",
        "sedikitnya", "seenaknya", "segala", "segalanya", "segera", "seharusnya",
        "sehingga", "seingat", "sejak", "sejauh", "sejenak", "sejumlah",
        "sekadar", "sekadarnya", "sekali", "sekalian", "sekaligus", "sekalipun",
        "sekarang", "sekecil", "seketika", "sekiranya", "sekitar", "sekitarnya",
        "sekurang", "sekurangnya", "sela", "selain", "selaku", "selalu",
        "selama", "selamanya", "selanjutnya", "seluruh", "seluruhnya",
        "semacam", "semakin", "semampu", "semampunya", "semasa", "semasih",
        "semata", "semaunya", "sementara", "semisal", "semisalnya", "sempat",
        "semua", "semuanya", "semula", "sendiri", "sendirian", "sendirinya",
        "seolah", "seorang", "sepanjang", "sepantasnya", "sepantasnyalah",
        "seperlunya", "seperti", "sepertinya", "sepihak", "sering", "seringnya",
        "serta", "serupa", "sesaat", "sesama", "sesampai", "sesegera",
        "sesekali", "seseorang", "sesuatu", "sesuatunya", "sesudah",
        "sesudahnya", "setelah", "setempat", "setengah", "seterusnya", "setiap",
        "setiba", "setibanya", "setidaknya", "setinggi", "seusai", "sewaktu",
        "siap", "siapa", "siapakah", "siapapun", "sini", "sinilah", "soal",
        "soalnya", "suatu", "sudah", "sudahkah", "sudahlah", "supaya", "tadi",
        "tadinya", "tahu", "tahun", "tak", "tambah", "tambahnya", "tampak",
        "tampaknya", "tandas", "tandasnya", "tanpa", "tanya", "tanyakan",
        "tanyanya", "tapi", "tegas", "tegasnya", "telah", "tempat", "tengah",
        "tentang", "tentu", "tentulah", "tentunya", "tepat", "terakhir",
        "terasa", "terbanyak", "terdahulu", "terdapat", "terdiri", "terhadap",
        "terhadapnya", "teringat", "terjadi", "terjadilah", "terjadinya",
        "terkira", "terlalu", "terlebih", "terlihat", "termasuk", "ternyata",
        "tersampaikan", "tersebut", "tersebutlah", "tertentu", "tertuju",
        "terus", "terutama", "tetap", "tetapi", "tiap", "tiba", "tidak",
        "tidakkah", "tidaklah", "tiga", "tinggi", "toh", "tunjuk", "turut",
        "tutur", "tuturnya", "ucap", "ucapnya", "ujar", "ujarnya", "umum",
        "umumnya", "ungkap", "ungkapnya", "untuk", "usah", "usai", "waduh",
        "wah", "wahai", "waktu", "waktunya", "walau", "walaupun", "wong",
        "yaitu", "yakin", "yakni", "yang",
        # Editorial boilerplate artikel klarifikasi Komdigi
        "penjelasan", "faktanya", "dilansir", "beredar", "klaim", "tersebut",
        "unggahan", "informasi", "artikel", "situs", "laman", "resmi",
    }
)

_BRACKET_TAG_RE = re.compile(r"\[(?:hoaks|disinformasi|misinformasi|penipuan|klarifikasi)\]", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Bersihkan teks Bahasa Indonesia: unescape HTML, hapus tag/URL/angka, dan stopwords."""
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
    tokens = [tok for tok in cleaned.split() if len(tok) > 1 and tok not in INDONESIAN_STOPWORDS]
    return " ".join(tokens)


def _ordered_classes(present_labels: set[str]) -> list[str]:
    ordered = [label for label in CANONICAL_CLASSES if label in present_labels]
    extras = sorted(present_labels - set(ordered))
    return ordered + extras


def train_and_evaluate() -> dict[str, Any]:
    """Latih classifier + similarity matcher dari CSV Komdigi dan simpan ke models/."""
    load_dataset.cache_clear()
    df = load_dataset().copy()

    # Beri bobot judul 2x agar inti topik lebih dominan dibanding boilerplate isi artikel
    combined_raw = (
        df["title"].fillna("") + " " + df["title"].fillna("") + " " + df["body_text"].fillna("")
    ).tolist()
    cleaned_docs = [clean_text(doc) for doc in combined_raw]
    labels = df["topics"].astype(str).tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        cleaned_docs,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    # Bobot kelas sqrt-dampened agar CalibratedClassifierCV tidak menghapus kelas minoritas
    counts = Counter(y_train)
    n_total = len(y_train)
    n_classes = len(counts)
    sample_weights = np.array(
        [(n_total / (n_classes * counts[lbl])) ** 0.5 for lbl in y_train],
        dtype=np.float64,
    )

    classifier = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=15000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                CalibratedClassifierCV(
                    estimator=LinearSVC(class_weight="balanced", C=0.5, random_state=42),
                    cv=5,
                    method="sigmoid",
                ),
            ),
        ]
    )
    classifier.fit(X_train, y_train, clf__sample_weight=sample_weights)

    y_pred = classifier.predict(X_test)
    classes = _ordered_classes(set(labels))

    accuracy = round(float(accuracy_score(y_test, y_pred)), 4)
    macro_f1 = round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4)
    weighted_f1 = round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4)

    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_test, y_pred, labels=classes, zero_division=0
    )
    per_class = [
        {
            "topic": topic,
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for topic, p, r, f, s in zip(classes, precisions, recalls, f1s, supports)
    ]
    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

    matcher_vectorizer = TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    doc_matrix = matcher_vectorizer.fit_transform(cleaned_docs)

    articles_meta = [
        {
            "title": str(row.title),
            "topic": str(row.topics),
            "published_at": str(row.published_at)[:10],
            "excerpt": str(row.excerpt_clean),
            "url": str(row.url),
        }
        for row in df.itertuples(index=False)
    ]

    matcher_bundle = {
        "vectorizer": matcher_vectorizer,
        "matrix": doc_matrix,
        "articles": articles_meta,
    }

    metrics = {
        "algorithm": "TF-IDF + Calibrated LinearSVC (class_weight=balanced)",
        "dataset_rows": int(len(df)),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "classes": classes,
        "per_class": per_class,
        "confusion_matrix": cm,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, CLASSIFIER_PATH, compress=3)
    joblib.dump(matcher_bundle, MATCHER_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    return metrics


if __name__ == "__main__":
    result = train_and_evaluate()
    print(
        f"Training selesai: rows={result['dataset_rows']}, "
        f"accuracy={result['accuracy']}, macro_f1={result['macro_f1']}, "
        f"weighted_f1={result['weighted_f1']}"
    )
