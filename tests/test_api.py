def test_health_returns_200(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_metadata_returns_model_info(client):
    response = client.get("/metadata")
    assert response.status_code == 200
    body = response.json()
    assert "model_version" in body
    assert "framework" in body
    assert "feature_names" in body


def test_predict_happy_path(client, sample_features):
    response = client.post("/predict", json=sample_features)
    assert response.status_code == 200
    body = response.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], float)
    assert "correlation_id" in body


def test_predict_response_schema(client, sample_features):
    response = client.post("/predict", json=sample_features)
    body = response.json()
    assert set(body.keys()) == {
        "prediction",
        "model_version",
        "correlation_id",
        "latency_ms",
    }


def test_predict_invalid_payload_returns_422(client):
    response = client.post("/predict", json={"PU_DO": "1_2", "trip_distance": -5})
    assert response.status_code == 422


def test_predict_correlation_id_in_response_header(client, sample_features):
    response = client.post("/predict", json=sample_features)
    assert "x-request-id" in response.headers
    assert response.headers["x-request-id"] == response.json()["correlation_id"]


def test_predict_batch_happy_path(client, sample_features):
    response = client.post(
        "/predict/batch", json={"items": [sample_features, sample_features]}
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 2
