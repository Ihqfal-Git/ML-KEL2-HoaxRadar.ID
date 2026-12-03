"""Router Page 4: Performa Model & Manajemen Dataset (Penanggung jawab: Ihqfal)."""
import json
import pandas as pd
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.core.config import DATA_PATH, METRICS_PATH, TEMPLATES_DIR
from app.core.data_loader import load_dataset
from app.ml.predictor import clear_model_cache
from app.ml.train import train_and_evaluate
from scripts.sync_kaggle import sync_from_kaggle

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

REQUIRED_COLUMNS = {"title", "body_text", "topics", "url", "published_at", "view_count", "excerpt", "main_image_url"}


@router.get("/model", response_class=HTMLResponse)
async def page_model_info(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="model_info.html",
        context={"active_page": "model"},
    )


@router.get("/api/model-info")
async def api_model_info():
    if not METRICS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="File metrics.json belum tersedia. Jalankan training terlebih dahulu.",
        )
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@router.post("/api/retrain")
async def api_retrain():
    load_dataset.cache_clear()
    metrics = train_and_evaluate()
    clear_model_cache()
    return metrics


@router.post("/api/sync-kaggle")
async def api_sync_kaggle():
    try:
        sync_from_kaggle(force=True)
        load_dataset.cache_clear()
        metrics = train_and_evaluate()
        clear_model_cache()
        return metrics
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal sinkronisasi dari Kaggle: {exc}") from exc


@router.post("/api/upload-dataset")
async def api_upload_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="File harus berformat .csv.")

    raw_bytes = await file.read()
    tmp_path = DATA_PATH.with_suffix(".tmp.csv")
    tmp_path.write_bytes(raw_bytes)

    try:
        df_check = pd.read_csv(tmp_path, nrows=5)
        missing = REQUIRED_COLUMNS - set(df_check.columns)
        if missing:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail=f"Kolom wajib tidak lengkap di CSV: {', '.join(sorted(missing))}",
            )
        tmp_path.replace(DATA_PATH)
    except HTTPException:
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"CSV tidak valid: {exc}") from exc

    load_dataset.cache_clear()
    metrics = train_and_evaluate()
    clear_model_cache()
    return metrics
