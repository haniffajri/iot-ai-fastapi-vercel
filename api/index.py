import os
import tempfile
from typing import Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from supabase import Client, create_client

app = FastAPI(title="Vercel FastAPI IoT-AI Hybrid")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
MODEL_BUCKET = os.environ.get("MODEL_BUCKET", "ml-models")

supabase: Optional[Client] = (
    create_client(SUPABASE_URL, SUPABASE_KEY)
    if SUPABASE_URL and SUPABASE_KEY
    else None
)

_models = {
    "kondisi": None,
    "air": None,
    "uv": None,
}


class PredictRequest(BaseModel):
    nilaiPH: Optional[float] = None
    TeganganSensor: Optional[float] = None
    kadar_air: Optional[float] = None
    uv_index: Optional[float] = None


def _require_supabase() -> Client:
    if supabase is None:
        raise HTTPException(
            status_code=500,
            detail="SUPABASE_URL atau SUPABASE_SERVICE_ROLE_KEY belum diatur.",
        )
    return supabase


def _load_from_storage(filename: str):
    sb = _require_supabase()
    local_path = os.path.join(tempfile.gettempdir(), filename)
    blob = sb.storage.from_(MODEL_BUCKET).download(filename)
    with open(local_path, "wb") as f:
        f.write(blob)
    return joblib.load(local_path)


def _ensure_models(force: bool = False):
    if force or _models["kondisi"] is None:
        _models["kondisi"] = _load_from_storage("model_klasifikasi_ph.pkl")
    if force or _models["air"] is None:
        _models["air"] = _load_from_storage("model_kebutuhan_air.pkl")
    if force or _models["uv"] is None:
        try:
            _models["uv"] = _load_from_storage("model_durasi_uv.pkl")
        except Exception:
            _models["uv"] = None


def _latest_valid_log() -> dict:
    sb = _require_supabase()
    res = (
        sb.table("soil_ph_logs")
        .select("*")
        .eq("is_validated", True)
        .gte("nilaiPH", 0)
        .lte("nilaiPH", 14)
        .order("recorded_at", desc=True)
        .limit(1)
        .execute()
    )
    if not res.data:
        raise HTTPException(
            status_code=404,
            detail="Belum ada log valid (is_validated=true, pH 0-14) di soil_ph_logs.",
        )
    return res.data[0]


@app.get("/health")
def health():
    return {"status": "ok", "runtime": "vercel-serverless"}


@app.post("/reload-model")
def reload_model():
    try:
        _ensure_models(force=True)
        return {"status": "Model berhasil di-reload dari Supabase Storage"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
def predict(payload: Optional[PredictRequest] = None):
    latest = _latest_valid_log()

    ph = payload.nilaiPH if (payload and payload.nilaiPH is not None) else float(latest["nilaiPH"])
    volt = (
        payload.TeganganSensor
        if (payload and payload.TeganganSensor is not None)
        else float(latest["TeganganSensor"])
    )
    moisture = (
        payload.kadar_air
        if (payload and payload.kadar_air is not None)
        else float(latest.get("kadar_air", 50))
    )
    uv = (
        payload.uv_index
        if (payload and payload.uv_index is not None)
        else float(latest.get("uv_index", 4))
    )

    X = np.array([[ph, volt, moisture, uv]])

    try:
        _ensure_models(force=False)
        kondisi = str(_models["kondisi"].predict(X)[0])
        air_ml = max(0, int(round(float(_models["air"].predict(X)[0]))))
        uv_sec = (
            max(0, int(round(float(_models["uv"].predict(X)[0]))))
            if _models["uv"] is not None
            else (300 if uv < 3 else 0)
        )
    except Exception:
        if ph < 5.8:
            kondisi = "Asam"
        elif ph <= 7.2:
            kondisi = "Optimal"
        else:
            kondisi = "Basa"
        air_ml = 150 if moisture < 40 else 0
        uv_sec = 300 if uv < 3 else 0

    return {
        "recorded_at": latest.get("recorded_at"),
        "nilaiPH": ph,
        "TeganganSensor": volt,
        "kadar_air": moisture,
        "uv_index": uv,
        "kondisi": kondisi,
        "kebutuhanAir_ml": air_ml,
        "aksi_pompa": "Nyalakan Pompa" if air_ml > 0 else "Matikan Pompa",
        "durasi_uv_detik": uv_sec,
        "aksi_uv": "Nyalakan UV" if uv_sec > 0 else "Matikan UV",
    }
