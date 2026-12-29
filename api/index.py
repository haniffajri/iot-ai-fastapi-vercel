import io, os, joblib, httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MODEL = None
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
ADMIN_TOKEN = os.environ.get("ADMIN_RELOAD_TOKEN", "")

class SensorPayload(BaseModel):
    device_id: str = "esp32-01"
    ph: float
    moisture: float
    uv: float

async def load_model() -> bool:
    global MODEL
    url = f"{SUPABASE_URL}/storage/v1/object/authenticated/models/model.pkl"
    headers = {"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}"}
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(url, headers=headers)
        if r.status_code == 200:
            MODEL = joblib.load(io.BytesIO(r.content))
            return True
    return False

@app.on_event("startup")
async def on_startup():
    if SUPABASE_URL and SUPABASE_KEY:
        await load_model()

@app.post("/api/reload-model")
async def reload_model(x_admin_token: str = Header(default="")):
    if not ADMIN_TOKEN or x_admin_token != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return {"reloaded": await load_model()}

@app.post("/api/predict")
async def predict(payload: SensorPayload):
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

@app.post("/api/analyze-ai")
async def analyze_ai():
    headers = {"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}"}
    async with httpx.AsyncClient(timeout=30) as client:
        logs = (await client.get(
            f"{SUPABASE_URL}/rest/v1/soil_ph_logs?select=ph,moisture,uv,pump_on,uv_on,created_at&order=created_at.desc&limit=15",
            headers=headers,
        )).json()
        prompt = f"Ringkas kondisi tanaman, anomali pH/air/UV, dan 1 aksi singkat (maks 3 kalimat): {logs}"
        g = await client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_KEY}",
            json={"contents": [{"parts": [{"text": prompt}]}]},
        )
        g.raise_for_status()
        summary = g.json()["candidates"][0]["content"]["parts"][0]["text"]
        anomaly = any(w in summary.lower() for w in ["anomali", "bahaya", "kering", "asam", "basa"])
        await client.post(
            f"{SUPABASE_URL}/rest/v1/ai_insights",
            headers={**headers, "Content-Type": "application/json", "Prefer": "return=minimal"},
            json={"summary": summary, "anomaly_flag": anomaly},
        )
    return {"summary": summary, "anomaly_flag": anomaly}
