# Module 1 — Baseline Report

## Validation Metrics

Validation RMSE: 5.891
Validation MAE: 3.857

## Serialization: Pickle vs ONNX

### Parity Test
- **Result:** PASSED ✅ (atol=1e-4)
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

### Decision

We serve the model with **ONNX** in production: it is ~3x faster than pickle,
enforces a schema, is cross-language, and — critically — is safe to load from
an untrusted source since it cannot execute arbitrary code the way a pickle
file can. Pickle is kept only as the local training artifact, never loaded
from anywhere outside our own training pipeline.

## Docker: Single-stage vs Multi-stage

| Build type | Content Size | Disk Usage |
|---|---|---|
| Single-stage | 256 MB | 1.13 GB |
| Multi-stage  | 251 MB | 1.11 GB |

The gap here is small (~5MB) rather than dramatic, because our dependencies
(scikit-learn, pandas, onnxruntime) install as prebuilt wheels with no heavy
compilation step — there are no build-essential/gcc artifacts to strip out in
the runtime stage. Multi-stage builds show a much larger gap (often GBs) when
the build stage needs compilers or when the .venv itself is accidentally
copied into the final image. We still use multi-stage as the correct practice
going forward: it keeps pip's build cache and any future compiled
dependencies out of the shipped image, and it's what the handbook's failure
modes section explicitly warns against skipping.

Container runs as non-root user `appuser` (confirmed via `docker exec <id> whoami`).
Healthcheck passing (`docker ps` shows `Up ... (healthy)`).
