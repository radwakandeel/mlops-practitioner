from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    PU_DO: str = Field(..., description="Pickup-dropoff location pair, e.g. '74_130'")
    trip_distance: float = Field(gt=0, lt=200, description="Trip distance in miles")

    model_config = {
        "json_schema_extra": {"example": {"PU_DO": "74_130", "trip_distance": 3.5}}
    }


class PredictionResponse(BaseModel):
    prediction: float
    model_version: str
    correlation_id: str
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    items: list[PredictionRequest]


class BatchPredictionResponse(BaseModel):
    predictions: list[float]
    model_version: str
    correlation_id: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str


class MetadataResponse(BaseModel):
    model_version: str
    framework: str
    feature_names: list[str]
