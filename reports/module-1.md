# Module 1 Report — prodml (Ride Duration Prediction)

## 1. Baseline Metrics

- **Validation RMSE:** 5.891
- **Validation MAE:** 3.857
- **Model:** LinearRegression (DictVectorizer + PU_DO + trip_distance)

## 2. Serialization: Pickle vs ONNX

### Parity Test
- **Result:** PASSED ✅ (`np.allclose(pred_pkl, pred_onnx, atol=1e-4)`)
- **Max absolute difference:** 0.000002

### Latency Comparison (500 validation rows)

| Format | Mean (ms) | p95 (ms) |
|---|---|---|
| Pickle | 10.367 | 15.648 |
| ONNX   | 3.546  | 7.785  |

ONNX is ~3x faster than pickle on this workload.

### Format Comparison

| Format   | Human-readable | Cross-language | Schema-enforced | Safe from untrusted source |
|----------|-----------------|-----------------|-------------------|-------------------------------|
| JSON     | ✅ Yes          | ✅ Yes          | ❌ No             | ✅ Yes                        |
| Protobuf | ❌ No           | ✅ Yes          | ✅ Yes            | ✅ Yes                        |
| Pickle   | ❌ No           | ❌ No           | ❌ No             | ❌ No — executes arbitrary code on load |
| ONNX     | ❌ No           | ✅ Yes          | ✅ Yes            | ✅ Yes                        |

**Decision:** We serve the model with **ONNX** in production: it is ~3x faster
than pickle, enforces a schema, is cross-language, and — critically — is safe
to load from an untrusted source since it cannot execute arbitrary code the
way a pickle file can. Pickle is kept only as the local training artifact,
never loaded from anywhere outside our own training pipeline.

## 3. Docker: Single-stage vs Multi-stage

| Build type | Content Size | Disk Usage |
|---|---|---|
| Single-stage | 256 MB | 1.13 GB |
| Multi-stage  | 251 MB | 1.11 GB |

The gap here is small (~5MB) rather than dramatic, because our dependencies
(scikit-learn, pandas, onnxruntime) install as prebuilt wheels with no heavy
compilation step — there are no build-essential/gcc artifacts to strip out in
the runtime stage. Multi-stage builds show a much larger gap (often GBs) when
the build stage needs compilers or when the `.venv` itself is accidentally
copied into the final image. We still use multi-stage as the correct practice
going forward: it keeps pip's build cache and any future compiled
dependencies out of the shipped image.

Container runs as non-root user `appuser` (confirmed via `docker exec <id> whoami`).
Healthcheck passing (`docker ps` shows `Up ... (healthy)`).
Published to Docker Hub as `radwakandeel/prodml-api:0.1.0` and `:latest`.

## 4. Test Suite

- 18 tests passing (`pytest -v`)
- Coverage: **75.11%** (gate: ≥70%)
- Verified the suite catches real regressions: deliberately broke the PU_DO
  separator (`_` → `-`) in `features.py`, confirmed 3 tests went red with
  clear assertion diffs, then reverted and confirmed all 18 tests passed again.

## 5. MLOps Maturity Self-Assessment

**Current level: Level 0 — Manual process, with strong engineering hygiene around it.**

What we have: a reproducible, tested, containerized service with structured
logging, a versioned Docker image, and a clean package boundary between
data/features/train/predict. That is real progress from a bare notebook —
but training is still a manual, one-off script run (`python -m prodml.train`)
with no experiment tracking, no model registry, and no automated pipeline
triggering a retrain when new data arrives. There is exactly one model
version, tracked nowhere except a filename.

Strengths in place:
- ✅ Code refactored from notebook to a real package (`src/prodml/`) with clear separation of concerns
- ✅ Model evaluated (RMSE/MAE) and covered by tests (pytest, 75%+ coverage)
- ✅ Service properly containerized (multi-stage, non-root, healthcheck) and published to Docker Hub
- ✅ Structured JSON logging with correlation IDs

Still missing:
- ❌ No experiment tracking (MLflow) — training is a single manual script, no run comparison
- ❌ No data versioning (DVC) — raw data isn't tracked as a reproducible artifact
- ❌ No CI/CD (GitHub Actions) — tests and builds run manually
- ❌ No model registry or retraining pipeline — the model is a static `.pkl` file, not a managed version

**Path to the next level (Level 1):** Module 2 adds exactly this — MLflow
experiment tracking and a model registry, DVC for data versioning, and CI/CD
via GitHub Actions with a quality gate — turning training and deployment from
manual, one-off actions into reproducible, automated ones.
