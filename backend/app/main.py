import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import model_service
from app.config import settings
from app.routers import router

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load saved models; any missing/incompatible model is retrained in the background
    # from the bundled datasets so the API never breaks because a file is absent.
    if settings.auto_train_missing_models:
        model_service.start_background_initialisation()
    else:
        model_service.initialise(train_missing=False)
    yield


app = FastAPI(
    title="CareSignal Healthcare Analytics API",
    description="Research prototype: 30-day readmission and multi-disease risk estimation. Not a diagnostic tool.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=settings.origins_list, allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)
app.include_router(router, prefix="/api")


@app.get("/")
def root():
    return {"name": settings.app_name, "docs": "/docs", "health": "/api/health",
            "disclaimer": model_service.DISCLAIMER}
