"""Router Page 1: Cek Fakta AI (Penanggung jawab: Zackri)."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from app.core.config import TEMPLATES_DIR

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@router.get("/", response_class=HTMLResponse)
async def page_cek_fakta(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="cek_fakta.html",
        context={"active_page": "cek_fakta"},
    )

