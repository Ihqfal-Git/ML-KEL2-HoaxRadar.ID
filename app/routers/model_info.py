"""Router Page 4: Performa Model & Manajemen Dataset."""
import json
import pandas as pd
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from app.core.config import DATA_PATH, METRICS_PATH, TEMPLATES_DIR
from app.core.data_loader import clear_dataset_cache
from app.ml.predictor import reload_models
from app.ml.train import train_and_save, train_and_save_stream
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


@router.post("/api/retrain-stream")
async def api_retrain_stream():
    def event_stream():
        try:
            clear_dataset_cache()
            for event in train_and_save_stream(source_label="Dataset Lokal (data/komdigi_hoaks.csv)"):
                if event["type"] == "done":
                    reload_models()
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "detail": str(exc)}, ensure_ascii=False) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@router.post("/api/sync-kaggle-stream")
async def api_sync_kaggle_stream():
    def event_stream():
        try:
            yield json.dumps({
                "type": "status",
                "stage": "acquisition",
                "message": "Mengunduh dataset terbaru dari Kaggle (kagglehub)...",
            }, ensure_ascii=False) + "\n"
            sync_from_kaggle(force=True)
            for event in train_and_save_stream(source_label="Kaggle (ireddragonicy/indonesian-hoax-news-dataset)"):
                if event["type"] == "done":
                    reload_models()
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "detail": f"Gagal sinkronisasi dari Kaggle: {exc}"}, ensure_ascii=False) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@router.post("/api/retrain")
async def api_retrain():
    clear_dataset_cache()
    metrics = train_and_save(source_label="Dataset Lokal (data/komdigi_hoaks.csv)")
    reload_models()
    return metrics


@router.post("/api/sync-kaggle")
async def api_sync_kaggle():
    try:
        sync_from_kaggle(force=True)
        metrics = train_and_save(source_label="Kaggle (ireddragonicy/indonesian-hoax-news-dataset)")
        reload_models()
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

    clear_dataset_cache()
    metrics = train_and_save(source_label=f"Upload CSV ({file.filename})")
    reload_models()
    return metrics
