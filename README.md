# HoaxRadar ID — Kelompok 2 (Machine Learning)

Platform deteksi modus hoaks & arsip klarifikasi resmi berbasis dataset `komdigi_hoaks.csv` (4.260 artikel, 6 kategori `topics`).

## Tim Pengembang
* **Zackri** — ML Core (`train.py`, `predictor.py`) & Page 1 (`Cek Fakta AI`)
* **Febri** — Base Layout (`base.html`, `main.py`, `data_loader.py`) & Page 2 (`Arsip Klarifikasi`)
* **Qalbi** — Data Analytics & Page 3 (`Tren & Statistik`)
* **Ihqfal** — Evaluasi, Auto-Update (`sync_kaggle.py`), Page 4 (`Model & Dataset`) & Git Integrator

## Setup Lokal
```bash
git clone https://github.com/Ihqfal-Git/ML-KEL2-HoaxRadar.ID.git
cd ML-KEL2-HoaxRadar.ID
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Buka `http://127.0.0.1:8000` di browser.
