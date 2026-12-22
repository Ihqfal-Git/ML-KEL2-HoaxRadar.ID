"""Router Page 3: Tren & Statistik Hoaks."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import pandas as pd

from app.core.config import TEMPLATES_DIR
from app.core.data_loader import load_dataset

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@router.get("/tren", response_class=HTMLResponse)
async def page_tren(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="tren.html",
        context={"active_page": "tren"},
    )


@router.get("/api/tren")
async def api_tren():
    df = load_dataset().copy()

    # Summary KPIs
    total_articles = int(len(df))
    topic_counts = df["topics"].value_counts()
    top_topic = str(topic_counts.index[0]) if len(topic_counts) > 0 else "-"
    top_topic_pct = round((int(topic_counts.iloc[0]) / total_articles) * 100, 1) if total_articles > 0 else 0

    dates = pd.to_datetime(df["published_at"], errors="coerce").dropna()
    date_range = f"{dates.min().year} – {dates.max().year}" if len(dates) > 0 else "-"

    # Parse published_at once
    parsed_dates = pd.to_datetime(df["published_at"], errors="coerce")
    valid_df = df[parsed_dates.notna()].copy()
    valid_df["dt"] = parsed_dates[parsed_dates.notna()]

    # 1. Semua (Dari Awal - bulanan penuh)
    valid_df["month"] = valid_df["dt"].dt.to_period("M").astype(str)
    monthly_all_series = valid_df.groupby("month").size().sort_index()
    monthly_trend = [{"label": str(m), "month": str(m), "count": int(c)} for m, c in monthly_all_series.items()]

    # 2. Per Tahun
    valid_df["year"] = valid_df["dt"].dt.year.astype(str)
    yearly_series = valid_df.groupby("year").size().sort_index()
    yearly_trend = [{"label": str(y), "count": int(c)} for y, c in yearly_series.items()]

    # 3. Per Bulan (12 bulan terakhir)
    monthly_recent = monthly_trend[-12:]

    # 4. Per Minggu (16 minggu terakhir)
    valid_df["week"] = valid_df["dt"].dt.to_period("W").apply(lambda p: p.start_time.strftime("%Y-%m-%d"))
    weekly_series = valid_df.groupby("week").size().sort_index().tail(16)
    weekly_trend = [{"label": str(w), "count": int(c)} for w, c in weekly_series.items()]

    # Topic distribution
    topic_distribution = [{"topic": str(t), "count": int(c)} for t, c in topic_counts.items()]

    # Top 5 most viewed articles
    top_df = df.sort_values(by="view_count", ascending=False).head(5)
    top_viewed = [
        {
            "title": row["title"],
            "topic": row["topics"],
            "view_count": int(row["view_count"]),
            "published_at": str(row["published_at"])[:10],
            "url": row["url"],
        }
        for _, row in top_df.iterrows()
    ]

    return {
        "summary": {
            "total_articles": total_articles,
            "top_topic": f"{top_topic} ({top_topic_pct}%)",
            "date_range": date_range,
        },
        "monthly_trend": monthly_trend,
        "trend_views": {
            "all": monthly_trend,
            "yearly": yearly_trend,
            "monthly": monthly_recent,
            "weekly": weekly_trend,
        },
        "topic_distribution": topic_distribution,
        "top_viewed": top_viewed,
    }
