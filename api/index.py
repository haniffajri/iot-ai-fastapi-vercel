import io, os, joblib, httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="IoT-AI Hybrid API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = None
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ADMIN_TOKEN = os.environ.get("ADMIN_RELOAD_TOKEN", "").strip()

class SensorPayload(BaseModel):
    device_id: str = "esp32-01"
    ph: float
    moisture: float
    uv: float

async def load_model() -> bool:
    global MODEL
    if not SUPABASE_URL or not SUPABASE_KEY:
        return False
    headers = {"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}"}
    urls = [
        f"{SUPABASE_URL}/storage/v1/object/authenticated/models/model.pkl",
        f"{SUPABASE_URL}/storage/v1/object/models/model.pkl",
    ]
    async with httpx.AsyncClient(timeout=30) as client:
        for url in urls:
            r = await client.get(url, headers=headers)
            if r.status_code == 200:
                MODEL = joblib.load(io.BytesIO(r.content))
                return True
    return False

@app.get("/")
@app.get("/api")
@app.get("/api/health")
@app.get("/health")
async def health(request: Request):
    routes = sorted({getattr(r, "path", "") for r in app.routes})
    return {
        "ok": True,
        "received_path": str(request.url.path),
        "model_loaded": MODEL is not None,
        "routes": routes,
    }

@app.post("/api/reload-model")
@app.post("/reload-model")
async def reload_model(x_admin_token: str = Header(default="")):
    if not ADMIN_TOKEN or x_admin_token != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return {"reloaded": await load_model()}

@app.post("/api/predict")
@app.post("/predict")
async def predict(payload: SensorPayload):
    if MODEL is None:
        await load_model()

    if MODEL is not None:
        pred = MODEL.predict([[payload.ph, payload.moisture, payload.uv]])[0]
        water_ml = max(0, int(round(pred[0])))
        uv_sec = max(0, int(round(pred[1])))
    else:
        water_ml = 250 if payload.moisture < 40 else 0
        uv_sec = 300 if payload.uv < 3 else 0

    pump_on, uv_on = water_ml > 0, uv_sec > 0
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal",
    }
    async with httpx.AsyncClient(timeout=20) as client:
        await client.post(
            f"{SUPABASE_URL}/rest/v1/soil_ph_logs",
            headers=headers,
            json={**payload.model_dump(), "pump_on": pump_on, "uv_on": uv_on},
        )
    return {"pump_on": pump_on, "water_ml": water_ml, "uv_on": uv_on, "uv_duration_sec": uv_sec}
