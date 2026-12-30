import os
import tempfile
from pathlib import Path
from typing import Optional

import httpx
import joblib
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="IoT-AI Hybrid Soil Monitoring API")

MODEL_FILENAME = "model_klasifikasi_ph.pkl"
MODEL_CACHE_PATH = Path(tempfile.gettempdir()) / MODEL_FILENAME
MODEL_BUNDLE: Optional[dict] = None


class SensorPayload(BaseModel):
    device_id: str = Field(default="esp32-01")
    soil_ph: float = Field(..., ge=0, le=14)
    moisture: float = Field(..., ge=0, le=100)
    uv_index: float = Field(..., ge=0)


def _supabase_headers() -> dict:
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    return {"apikey": key, "Authorization": f"Bearer {key}"}


def load_model_from_supabase() -> dict:
    global MODEL_BUNDLE
    supabase_url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    if not supabase_url or not os.environ.get("SUPABASE_SERVICE_ROLE_KEY"):
        raise RuntimeError("SUPABASE_URL atau SUPABASE_SERVICE_ROLE_KEY belum diatur.")

    url = f"{supabase_url}/storage/v1/object/authenticated/models/{MODEL_FILENAME}"
    with httpx.Client(timeout=30) as client:
        resp = client.get(url, headers=_supabase_headers())
        if resp.status_code != 200:
            raise RuntimeError(f"Gagal mengunduh {MODEL_FILENAME} ({resp.status_code}): {resp.text[:200]}")

    MODEL_CACHE_PATH.write_bytes(resp.content)
    bundle = joblib.load(MODEL_CACHE_PATH)
    MODEL_BUNDLE = bundle
    return bundle


def call_gemini_summary(payload: SensorPayload, water_ml: int, uv_min: int) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return "Ringkasan fallback: memakai estimasi model hybrid."

    prompt = (
        f"Data sensor: pH={payload.soil_ph}, kelembaban={payload.moisture}%, UV={payload.uv_index}. "
        f"Rekomendasi: air={water_ml} mL, UV={uv_min} menit. "
        "Buat ringkasan status tanaman & tindakan singkat (maks 2 kalimat, Bahasa Indonesia)."
    )
    models = ["gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-2.5-flash-lite"]
    with httpx.Client(timeout=20) as client:
        for m in models:
            endpoint = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{m}:generateContent?key={api_key}"
            )
            r = client.post(endpoint, json={"contents": [{"parts": [{"text": prompt}]}]})
            if r.status_code == 200:
                data = r.json()
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    return "Ringkasan fallback: model Gemini tidak merespons, tetap ikuti output ML."


@app.get("/")
def root():
    return {"status": "ok", "service": "iot-ai-hybrid"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": MODEL_BUNDLE is not None,
        "model_version": MODEL_BUNDLE.get("version") if isinstance(MODEL_BUNDLE, dict) else None,
    }


@app.post("/reload-model")
def reload_model(authorization: Optional[str] = Header(default=None)):
    expected = os.environ.get("ADMIN_RELOAD_TOKEN", "")
    if not expected or authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized")
    bundle = load_model_from_supabase()
    return {"status": "reloaded", "version": bundle.get("version", "hybrid-v1")}


@app.post("/predict")
def predict(payload: SensorPayload):
    global MODEL_BUNDLE
    if MODEL_BUNDLE is None and MODEL_CACHE_PATH.exists():
        MODEL_BUNDLE = joblib.load(MODEL_CACHE_PATH)

    if MODEL_BUNDLE is None:
        water_ml = 250 if payload.moisture < 40 else 0
        uv_min = 15 if payload.uv_index < 3 else 0
        source = "heuristic-fallback"
    else:
        clf = MODEL_BUNDLE["model"]
        pred = clf.predict([[payload.soil_ph, payload.moisture, payload.uv_index]])[0]
        water_ml = max(0, int(round(float(pred[0]))))
        uv_min = max(0, int(round(float(pred[1]))))
        source = MODEL_BUNDLE.get("version", "hybrid-v1")

    pump_on = water_ml > 0
    uv_on = uv_min > 0

    supabase_url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    if supabase_url:
        try:
            with httpx.Client(timeout=10) as client:
                client.post(
                    f"{supabase_url}/rest/v1/soil_ph_logs",
                    headers={**_supabase_headers(), "Content-Type": "application/json"},
                    json={
                        "device_id": payload.device_id,
                        "soil_ph": payload.soil_ph,
                        "moisture": payload.moisture,
                        "uv_index": payload.uv_index,
                        "pump_on": pump_on,
                        "uv_on": uv_on,
                    },
                )
        except Exception:
            pass

    ai_summary = call_gemini_summary(payload, water_ml, uv_min)
    return {
        "device_id": payload.device_id,
        "model_source": source,
        "pump_on": pump_on,
        "kebutuhan_air_ml": water_ml,
        "water_ml": water_ml,
        "uv_on": uv_on,
        "recommended_uv_min": uv_min,
        "uv_minutes": uv_min,
        "ai_summary": ai_summary,
    }
