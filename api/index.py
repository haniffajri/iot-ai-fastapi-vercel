import os
from fastapi import FastAPI, Header, HTTPException

app = FastAPI()
ADMIN_TOKEN = os.environ.get("ADMIN_RELOAD_TOKEN", "").strip()

@app.get("/")
@app.get("/api")
@app.get("/api/health")
@app.get("/health")
def health():
    return {"ok": True, "routes": [r.path for r in app.routes]}

@app.post("/api/reload-model")
@app.post("/reload-model")
def reload_model(x_admin_token: str = Header(default="")):
    if not ADMIN_TOKEN or x_admin_token != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return {"reloaded": True}
