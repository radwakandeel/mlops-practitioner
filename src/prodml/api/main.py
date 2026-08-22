import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from prodml.config import settings
from prodml.logging_conf import correlation_id_var, setup_logging
from prodml.predict import DurationPredictor
import logging

from prodml.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    MetadataResponse,
    PredictionRequest,
    PredictionResponse,
)

setup_logging()
logger = logging.getLogger(__name__)

predictor = DurationPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # الموديل بيتحمل مرة واحدة بس عند بدء تشغيل السيرفر، مش مع كل طلب
    predictor.load()
    logger.info("Model loaded at startup")
    yield


app = FastAPI(title="prodml — ride duration API", lifespan=lifespan)


@app.middleware("http")
async def add_correlation_id(request: Request, call_next):
    correlation_id = str(uuid.uuid4())
    correlation_id_var.set(correlation_id)

    response = await call_next(request)
    response.headers["X-Request-ID"] = correlation_id
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning(f"Validation error: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid input", "errors": exc.errors()},
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    if predictor.model is None:
        return JSONResponse(status_code=503, content={"status": "model not loaded"})
    return HealthResponse(status="healthy")


@app.get("/metadata", response_model=MetadataResponse)
async def metadata():
    return MetadataResponse(
        model_version=settings.model_path,
        framework="scikit-learn",
        feature_names=settings.categorical_features + settings.numerical_features,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    start = time.perf_counter()
    features = request.model_dump()
    prediction = predictor.predict_one(features)
    latency_ms = (time.perf_counter() - start) * 1000

    logger.info(f"Prediction served: {prediction:.2f} min, latency={latency_ms:.2f}ms")

    return PredictionResponse(
        prediction=prediction,
        model_version=settings.model_path,
        correlation_id=correlation_id_var.get(),
        latency_ms=latency_ms,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    start = time.perf_counter()
    features_list = [item.model_dump() for item in request.items]
    predictions = predictor.predict_batch(features_list)
    latency_ms = (time.perf_counter() - start) * 1000

    logger.info(
        f"Batch prediction served: {len(predictions)} items, latency={latency_ms:.2f}ms"
    )

    return BatchPredictionResponse(
        predictions=predictions,
        model_version=settings.model_path,
        correlation_id=correlation_id_var.get(),
        latency_ms=latency_ms,
    )
