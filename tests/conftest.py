import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression

from prodml.api.main import app, predictor


@pytest.fixture
def sample_features() -> dict:
    """مجموعة features صالحة لاستخدامها كطلب تنبؤ"""
    return {"PU_DO": "74_130", "trip_distance": 3.5}


@pytest.fixture(scope="session")
def trained_model():
    """موديل صغير جدًا ومدرب فعليًا (مش على البيانات الحقيقية) عشان الاختبارات تبقى سريعة"""
    train_dicts = [
        {"PU_DO": "1_2", "trip_distance": 1.0},
        {"PU_DO": "3_4", "trip_distance": 2.0},
        {"PU_DO": "1_2", "trip_distance": 1.5},
        {"PU_DO": "5_6", "trip_distance": 5.0},
    ]
    y_train_values = [5.0, 10.0, 7.0, 20.0]

    dv = DictVectorizer()
    X_train = dv.fit_transform(train_dicts)

    lr = LinearRegression()
    lr.fit(X_train, y_train_values)

    return dv, lr


@pytest.fixture
def client(trained_model, tmp_path, monkeypatch):
    """FastAPI TestClient، مع موديل وهمي متحمّل بدل الموديل الحقيقي على القرص"""
    dv, lr = trained_model

    predictor.dv = dv
    predictor.model = lr

    with TestClient(app) as test_client:
        yield test_client
