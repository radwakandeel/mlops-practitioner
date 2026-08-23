import numpy as np

from prodml.export import export_to_onnx, load_onnx_session, predict_onnx


def test_pickle_onnx_parity(trained_model, tmp_path):
    dv, lr = trained_model

    train_dicts = [
        {"PU_DO": "1_2", "trip_distance": 1.0},
        {"PU_DO": "3_4", "trip_distance": 2.0},
    ]
    X = dv.transform(train_dicts).toarray().astype(np.float32)
    n_features = X.shape[1]

    onnx_path = tmp_path / "model.onnx"
    export_to_onnx(dv, lr, n_features, path=str(onnx_path))

    session = load_onnx_session(str(onnx_path))

    pred_pkl = lr.predict(X)
    pred_onnx = predict_onnx(session, X)

    assert np.allclose(pred_pkl, pred_onnx, atol=1e-4)
