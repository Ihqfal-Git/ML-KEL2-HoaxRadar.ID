"""Router Page 3: Tren & Statistik (Penanggung jawab: Qalbi)."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from app.core.config import TEMPLATES_DIR

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@router.get("/tren", response_class=HTMLResponse)
async def page_tren(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="tren.html",
        context={"active_page": "tren"},
    )

