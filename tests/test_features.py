import pandas as pd
import pytest

from prodml.features import engineer_features, prepare_dicts


def test_engineer_features_creates_pu_do_column():
    df = pd.DataFrame({"PULocationID": [74, 100], "DOLocationID": [130, 200]})
    result = engineer_features(df)
    assert "PU_DO" in result.columns
    assert result["PU_DO"].tolist() == ["74_130", "100_200"]


def test_engineer_features_casts_ids_to_string():
    df = pd.DataFrame({"PULocationID": [1], "DOLocationID": [2]})
    result = engineer_features(df)
    assert result["PULocationID"].dtype == object


@pytest.mark.parametrize(
    "pu, do, expected",
    [
        (0, 0, "0_0"),
        (999, 999, "999_999"),
    ],
)
def test_engineer_features_edge_cases(pu, do, expected):
    df = pd.DataFrame({"PULocationID": [pu], "DOLocationID": [do]})
    result = engineer_features(df)
    assert result["PU_DO"].iloc[0] == expected


def test_prepare_dicts_returns_list_of_dicts():
    df = pd.DataFrame({"PU_DO": ["1_2"], "trip_distance": [3.5]})
    result = prepare_dicts(df, categorical=["PU_DO"], numerical=["trip_distance"])
    assert result == [{"PU_DO": "1_2", "trip_distance": 3.5}]


def test_prepare_dicts_missing_category_raises():
    df = pd.DataFrame({"trip_distance": [3.5]})
    with pytest.raises(KeyError):
        prepare_dicts(df, categorical=["PU_DO"], numerical=["trip_distance"])
