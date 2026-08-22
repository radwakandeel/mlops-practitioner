import logging

import numpy as np
import onnxruntime as rt
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

logger = logging.getLogger(__name__)


def export_to_onnx(
    dv, model, n_features: int, path: str = "models/baseline.onnx"
) -> str:
    """يصدّر موديل scikit-learn (dv + lr) لصيغة ONNX مع dynamic batch axis"""
    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(model, initial_types=initial_type)

    with open(path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    logger.info(f"Exported ONNX model to {path}")
    return path


def load_onnx_session(path: str = "models/baseline.onnx") -> rt.InferenceSession:
    return rt.InferenceSession(path, providers=["CPUExecutionProvider"])


def predict_onnx(session: rt.InferenceSession, X: np.ndarray) -> np.ndarray:
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    preds = session.run([output_name], {input_name: X.astype(np.float32)})[0]
    return preds.flatten()
