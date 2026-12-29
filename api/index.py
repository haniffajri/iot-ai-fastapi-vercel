from fastapi import APIRouter, FastAPI, Header, HTTPException, Request

app = FastAPI(title="IoT-AI Hybrid API")
router = APIRouter()

@router.get("/")
@router.get("/health")
async def health(request: Request):
    return {
        "ok": True,
        "received_path": str(request.url.path),
        "model_loaded": MODEL is not None,
    }

@router.post("/reload-model")
async def reload_model(x_admin_token: str = Header(default="")):
    if not ADMIN_TOKEN or x_admin_token != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return {"reloaded": await load_model()}

@router.post("/predict")
async def predict(payload: SensorPayload):
    # ... logika predict & insert Supabase yang sudah ada ...
    ...
# test
# Daftarkan di root DAN di /api
app.include_router(router)
app.include_router(router, prefix="/api")
