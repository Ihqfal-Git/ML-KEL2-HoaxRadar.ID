from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = BASE_DIR / "data" / "komdigi_hoaks.csv"
MODELS_DIR = BASE_DIR / "models"
CLASSIFIER_PATH = MODELS_DIR / "hoax_classifier.joblib"
MATCHER_PATH = MODELS_DIR / "tfidf_matcher.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
TEMPLATES_DIR = BASE_DIR / "app" / "templates"

TOPIC_BADGE_CLASSES = {
    "Hoaks": "bg-red-50 text-red-700 border border-red-200",
    "Penipuan": "bg-amber-50 text-amber-700 border border-amber-200",
    "Pejabat Publik": "bg-blue-50 text-blue-700 border border-blue-200",
    "Masyarakat Digital": "bg-teal-50 text-teal-700 border border-teal-200",
    "Program/Kebijakan": "bg-slate-100 text-slate-700 border border-slate-200",
    "Kesehatan": "bg-emerald-50 text-emerald-700 border border-emerald-200",
}

DEFAULT_BADGE_CLASS = "bg-zinc-100 text-zinc-700 border border-zinc-200"

