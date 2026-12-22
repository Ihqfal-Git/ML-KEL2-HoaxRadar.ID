"""Router Page 2: Arsip Klarifikasi Komdigi."""
import math
import re
from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.core.config import TEMPLATES_DIR, TOPIC_BADGE_CLASSES
from app.core.data_loader import load_dataset
from app.ml.train import INDONESIAN_STOPWORDS

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _extract_reason_keywords(title: str, limit: int = 4) -> list[str]:
    words = re.findall(r"[a-zA-Z]{4,}", title.lower())
    keywords = []
    for w in words:
        if w not in INDONESIAN_STOPWORDS and w not in keywords:
            keywords.append(w)
        if len(keywords) >= limit:
            break
    return keywords


@router.get("/arsip", response_class=HTMLResponse)
async def page_arsip(request: Request):
    topics = list(TOPIC_BADGE_CLASSES.keys())
    return templates.TemplateResponse(
        request=request,
        name="arsip.html",
        context={"active_page": "arsip", "topics": topics},
    )


@router.get("/api/arsip")
async def api_arsip(
    q: str = Query(default="", description="Kata kunci pencarian"),
    topic: str = Query(default="", description="Filter kategori topik"),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=12, ge=1, le=50),
):
    df = load_dataset()

    filtered = df
    if topic and topic != "Semua":
        filtered = filtered[filtered["topics"] == topic]

    q_clean = q.strip()
    if q_clean:
        mask = (
            filtered["title"].str.contains(q_clean, case=False, na=False, regex=False)
            | filtered["body_text"].str.contains(q_clean, case=False, na=False, regex=False)
        )
        filtered = filtered[mask]

    filtered = filtered.sort_values(by="published_at", ascending=False)
    total = int(len(filtered))
    total_pages = max(1, math.ceil(total / limit))
    start = (page - 1) * limit
    page_df = filtered.iloc[start : start + limit]

    items = [
        {
            "id": str(row["id"]),
            "title": row["title"],
            "topic": row["topics"],
            "published_at": str(row["published_at"])[:10],
            "main_image_url": row["main_image_url"],
            "excerpt": row["excerpt_clean"],
            "reason_keywords": _extract_reason_keywords(row["title"]),
            "url": row["url"],
        }
        for _, row in page_df.iterrows()
    ]

    return {
        "items": items,
        "total": total,
        "page": page,
        "total_pages": total_pages,
    }
