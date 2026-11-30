"""Router Page 4: Model & Dataset (Penanggung jawab: Ihqfal)."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from app.core.config import TEMPLATES_DIR

router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@router.get("/model", response_class=HTMLResponse)
async def page_model_info(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="model_info.html",
        context={"active_page": "model"},
    )

