# prodml — Ride Duration Prediction Service

A production-ready ML service that predicts NYC green taxi ride duration
from pickup/dropoff location and trip distance. Built as Mini Project 1 of
**The MLOps Practitioner** (ITI × MLOps MENA Community): a messy training
notebook turned into a tested, containerized, versioned FastAPI service.

## Quickstart (3 commands)

```bash
docker pull radwakandeel/prodml-api:0.1.0
docker run -p 8000:8000 radwakandeel/prodml-api:0.1.0
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"PU_DO": "74_130", "trip_distance": 3.5}'
```

Expected response:

```json
{
  "prediction": 33.94,
  "model_version": "models/baseline.pkl",
  "correlation_id": "7ecebd32-9c94-4c36-afe3-20e681b73fc2",
  "latency_ms": 15.11
}
```

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | 200 only if the model is loaded in memory |
| `/metadata` | GET | Model version, framework, feature names |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Batch predictions |

Full interactive docs at `http://localhost:8000/docs` once the service is running.

## Development

```bash
pip install -e ".[dev]"                                          # install
ruff check src tests && black --check src tests                  # lint
pytest -v --cov=src/prodml --cov-report=term-missing              # test
python -m prodml.train                                            # train
uvicorn prodml.api.main:app --reload --port 8000                  # serve
```

Or run the whole stack with Docker Compose:

```bash
docker compose -f docker/docker-compose.yml up
```

## Repository Structure

```
mlops-practitioner/
├── README.md
├── pyproject.toml
├── .gitignore .dockerignore
├── .pre-commit-config.yaml
│
├── src/prodml/
│ ├── config.py # settings (paths, hyperparameters, ports)
│ ├── logging_conf.py # structured JSON logging + correlation ID
│ ├── data.py # load / clean / split
│ ├── features.py # PU_DO feature engineering
│ ├── train.py # training entry point
│ ├── predict.py # DurationPredictor class
│ ├── export.py # ONNX export
│ ├── utils.py # @timed decorator
│ └── api/
│ ├── main.py # FastAPI app, endpoints, middleware
│ └── schemas.py # Pydantic request/response models
│
├── tests/ # pytest suite, 75%+ coverage
├── docker/
│ ├── Dockerfile # multi-stage build
│ └── docker-compose.yml
│
├── notebooks/00-baseline.ipynb # original "before" notebook
├── models/ # trained artifacts (gitignored)
├── data/raw/ # raw parquet data (gitignored)
└── reports/module-1.md # metrics, benchmarks, maturity self-assessment
```

## Model

A `LinearRegression` trained on NYC TLC Green Taxi trip data (January 2023),
predicting trip duration in minutes from the pickup-dropoff location pair
(`PU_DO`) and `trip_distance`. Validation RMSE: 5.891, MAE: 3.857.

The service is exposed with an ONNX-exported copy of the model for inference
(3x faster than pickle) — see `reports/module-1.md` for the full parity test
and benchmark. The model is loaded once at API startup, never per-request.

## Docker Hub

See `reports/module-1.md` for the full report: metrics, latency comparisons,
image size comparison, and the maturity self-assessment.
