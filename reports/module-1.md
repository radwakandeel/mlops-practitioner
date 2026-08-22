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
