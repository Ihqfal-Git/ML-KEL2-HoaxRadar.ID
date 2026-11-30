from fastapi import FastAPI
from app.routers import cek_fakta, arsip, tren, model_info

app = FastAPI(
    title="HoaxRadar ID",
    description="Platform deteksi modus hoaks & arsip klarifikasi Komdigi (Kelompok 2).",
    version="0.1.0",
)

app.include_router(cek_fakta.router)
app.include_router(arsip.router)
app.include_router(tren.router)
app.include_router(model_info.router)

