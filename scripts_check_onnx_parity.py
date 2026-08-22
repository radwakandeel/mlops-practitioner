import pickle
import time

import numpy as np

from prodml.config import settings
from prodml.data import clean_data, load_raw_data, split_data
from prodml.export import export_to_onnx, load_onnx_session, predict_onnx
from prodml.features import engineer_features, prepare_dicts

# تحميل الموديل المدرب
with open(settings.model_path, "rb") as f:
    dv, lr = pickle.load(f)

# إعادة تجهيز عينة من بيانات الـ validation
df = load_raw_data()
df = clean_data(df)
df = engineer_features(df)
_, df_val = split_data(df)

sample = df_val.sample(n=500, random_state=1)
sample_dicts = prepare_dicts(
    sample, settings.categorical_features, settings.numerical_features
)
X_sample = dv.transform(sample_dicts)
X_dense = X_sample.toarray().astype(np.float32)

n_features = X_dense.shape[1]

# تصدير لـ ONNX
export_to_onnx(dv, lr, n_features)
session = load_onnx_session()

# --- Parity check ---
pred_pkl = lr.predict(X_dense)
pred_onnx = predict_onnx(session, X_dense)

is_close = np.allclose(pred_pkl, pred_onnx, atol=1e-4)
print(f"\nParity test (atol=1e-4): {'PASSED ✅' if is_close else 'FAILED ❌'}")
print(f"Max absolute difference: {np.max(np.abs(pred_pkl - pred_onnx)):.6f}")


# --- Latency benchmark ---
def benchmark(fn, n=100):
    times = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return np.mean(times), np.percentile(times, 95)


pkl_mean, pkl_p95 = benchmark(lambda: lr.predict(X_dense))
onnx_mean, onnx_p95 = benchmark(lambda: predict_onnx(session, X_dense))

print("\n--- Latency (500 rows, ms) ---")
print(f"Pickle : mean={pkl_mean:.3f}  p95={pkl_p95:.3f}")
print(f"ONNX   : mean={onnx_mean:.3f}  p95={onnx_p95:.3f}")
