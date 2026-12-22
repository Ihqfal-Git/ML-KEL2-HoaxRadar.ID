"""Router Page 1: Cek Fakta AI."""
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.core.config import TEMPLATES_DIR
from app.ml.predictor import predict_text

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class CheckFactRequest(BaseModel):
    text: str


@router.get("/", response_class=HTMLResponse)
async def page_cek_fakta(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="cek_fakta.html",
        context={"active_page": "cek_fakta"},
    )


@router.post("/api/cek-fakta")
async def api_cek_fakta(payload: CheckFactRequest):
    text = (payload.text or "").strip()
    if len(text) < 10:
        raise HTTPException(
            status_code=400,
            detail="Teks terlalu pendek. Masukkan minimal 10 karakter agar model dapat menganalisis.",
        )
    try:
        return predict_text(text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
