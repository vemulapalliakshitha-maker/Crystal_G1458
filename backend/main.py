from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from db import Base, engine
from auth import router as auth_router
from ps_service import router as ps_router
from iot_service import router as iot_router

Base.metadata.create_all(bind=engine)

app = FastAPI(title="CRYSTAL PS & IoT Unified Backend", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(ps_router)
app.include_router(iot_router)

@app.get("/api/health")
def health():
    return {"status": "ok"}