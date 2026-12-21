"""Loopback-only UI and API for the forecasting experiment."""

import json
import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from . import __version__, models
from .benchmark import Settings, compare
from .cpi import FEATURES, PANEL
from .provenance import provenance
from .release import forecast, read_release

BUILD = provenance()["build_id"]
RELEASE = read_release()
IDENTITY = {
    key: RELEASE[key]
    for key in ("run_id", "registry", "release_id", "through", "build_id", "version")
}
app = FastAPI(title="Forecast Lab", version=__version__)
busy = Lock()
logger = logging.getLogger("uvicorn.error")
serving = os.getenv("FORECAST_MODEL", "ridge")
if serving not in {"ridge", "seasonal", "hf", *models.CHRONOS}:
    raise ValueError("FORECAST_MODEL должен быть локальной моделью.")


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    names: list[
        Literal[
            "seasonal", "ridge", "bolt", "chronos2", "chronos3", "mini", "hf", "remote"
        ]
    ] = Field(min_length=1, max_length=8)
    csv: str | None = Field(default=None, max_length=500_000)
    context: int = 60
    horizon: int = 3
    windows: int = 12
    period: int = 12
    allow_remote: bool = False
    cpi: bool = False
    features: list[str] = Field(default_factory=list, max_length=len(FEATURES))


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    history: list[Annotated[FiniteFloat, Field(ge=-1e15, le=1e15)]] = Field(
        min_length=24, max_length=2048
    )
    horizon: int = Field(ge=1, le=64)


@app.middleware("http")
async def log_request(request: Request, call_next):
    start = perf_counter()
    request.state.id = uuid4().hex
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.id
    logger.info(
        json.dumps(
            dict(
                request_id=request.state.id,
                version=__version__,
                build_id=BUILD,
                release=getattr(request.state, "release", None),
                route=getattr(request.scope.get("route"), "path", "unknown"),
                status=response.status_code,
                ms=round((perf_counter() - start) * 1000, 2),
                model=getattr(
                    request.state,
                    "model",
                    serving if request.url.path == "/predict" else None,
                ),
                horizon=getattr(request.state, "horizon", None),
                inference_ms=getattr(request.state, "inference_ms", None),
                count=getattr(request.state, "count", None),
            )
        )
    )
    return response


@app.exception_handler(RequestValidationError)
async def bad_request(request, exc):
    return JSONResponse(
        {"detail": "Проверьте размер, типы и диапазоны значений."}, status_code=422
    )


@app.get("/")
def dashboard():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health():
    return {"status": "ok"}


def cached_models():
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return []
    choices = dict(models.CHRONOS)
    if os.getenv("FORECAST_HF_ID") and os.getenv("FORECAST_HF_REVISION"):
        choices["hf"] = (
            os.environ["FORECAST_HF_ID"],
            os.environ["FORECAST_HF_REVISION"],
        )
    available = []
    for name, (repo, revision) in choices.items():
        try:
            if all(
                isinstance(try_to_load_from_cache(repo, file, revision=revision), str)
                for file in ("config.json", "model.safetensors")
            ):
                available.append(name)
        except (ValueError, OSError):
            continue
    return available


@app.get("/version")
def version():
    return {
        "version": __version__,
        "model": serving,
        "build_id": BUILD,
        "registered": IDENTITY,
        "cached": cached_models(),
        "features": FEATURES if PANEL.is_file() else {},
        "remote": bool(
            os.getenv("FORECAST_API_URL") and os.getenv("FORECAST_API_VERSION")
        ),
    }


def run_locked(task):
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "Дождитесь окончания текущего расчета.")
    try:
        return task()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    except (OSError, ImportError, RuntimeError):
        raise HTTPException(
            503, "Проверьте зависимости и наличие локальных весов."
        ) from None
    finally:
        busy.release()


@app.post("/compare")
def benchmark(body: Run, request: Request):
    if "remote" in body.names and not body.allow_remote:
        raise HTTPException(422, "Для отправки истории требуется разрешение.")
    request.state.model = body.names
    cfg = Settings(body.context, body.horizon, body.windows, body.period)
    return run_locked(
        lambda: compare(body.names, cfg, body.csv, cpi=body.cpi, features=body.features)
    )


@app.post("/predict")
def predict(body: Prediction, request: Request):
    def execute():
        import numpy as np

        model = models.load(serving, 12)
        request.state.model, request.state.count = model.version, len(body.history)
        request.state.horizon = body.horizon
        start = perf_counter()
        forecast = model.predict(np.array(body.history), body.horizon)
        request.state.inference_ms = round((perf_counter() - start) * 1000, 3)
        if forecast.shape != (body.horizon,) or not np.isfinite(forecast).all():
            raise HTTPException(503, "Некорректный ответ модели.")
        return dict(
            forecast=forecast.tolist(),
            version=model.version,
            build_id=BUILD,
            mode="history",
            request_id=request.state.id,
        )

    return run_locked(execute)


@app.get("/demo")
def saved_report():
    return FileResponse(
        Path(__file__).resolve().parents[1] / "artifacts" / "inflation-v2.json"
    )


class FixedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    horizon: int = Field(ge=1, le=3)


@app.post("/predict/release")
def predict_release(body: FixedRequest, request: Request):
    request.state.model = RELEASE["version"]
    request.state.release = IDENTITY
    request.state.horizon = body.horizon
    start = perf_counter()
    result = forecast(RELEASE)[: body.horizon]
    request.state.inference_ms = round((perf_counter() - start) * 1000, 3)
    return dict(
        **IDENTITY, request_id=request.state.id, forecast=result, mode="registered"
    )
