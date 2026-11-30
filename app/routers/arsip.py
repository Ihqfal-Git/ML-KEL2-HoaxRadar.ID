"""Router Page 2: Arsip Klarifikasi (Penanggung jawab: Febri)."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from app.core.config import TEMPLATES_DIR

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@router.get("/arsip", response_class=HTMLResponse)
async def page_arsip(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="arsip.html",
        context={"active_page": "arsip"},
    )

