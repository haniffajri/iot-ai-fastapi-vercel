from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class SensorPayload(BaseModel):
    ph: float
    moisture: float
    uv: float
    kebutuhanAir_ml: Optional[float] = None

@app.get("/")
def root():
    return {"status": "ok", "service": "iot-ai-fastapi"}

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/predict")
async def predict(payload: SensorPayload):
    return {
        "received": payload.model_dump(),
        "status": "ok",
    }
