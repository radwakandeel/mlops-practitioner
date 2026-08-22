from prodml.predict import DurationPredictor


def test_predict_one_returns_float(trained_model):
    dv, lr = trained_model
    predictor = DurationPredictor()
    predictor.dv = dv
    predictor.model = lr

    result = predictor.predict_one({"PU_DO": "1_2", "trip_distance": 1.0})
    assert isinstance(result, float)


def test_predict_one_returns_sane_range(trained_model):
    dv, lr = trained_model
    predictor = DurationPredictor()
    predictor.dv = dv
    predictor.model = lr

    result = predictor.predict_one({"PU_DO": "1_2", "trip_distance": 1.0})
    assert -50 < result < 200  # مدى معقول جدًا لمدة رحلة تاكسي


def test_predict_one_deterministic(trained_model):
    dv, lr = trained_model
    predictor = DurationPredictor()
    predictor.dv = dv
    predictor.model = lr

    features = {"PU_DO": "3_4", "trip_distance": 2.0}
    result1 = predictor.predict_one(features)
    result2 = predictor.predict_one(features)
    assert result1 == result2


def test_predict_batch_returns_list_of_floats(trained_model):
    dv, lr = trained_model
    predictor = DurationPredictor()
    predictor.dv = dv
    predictor.model = lr

    results = predictor.predict_batch(
        [
            {"PU_DO": "1_2", "trip_distance": 1.0},
            {"PU_DO": "5_6", "trip_distance": 5.0},
        ]
    )
    assert len(results) == 2
    assert all(isinstance(r, float) for r in results)
