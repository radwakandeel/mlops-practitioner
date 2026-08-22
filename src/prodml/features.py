import pandas as pd
from sklearn.feature_extraction import DictVectorizer


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """يعمل الـ PU_DO feature من الـ pickup/dropoff location"""
    df = df.copy()
    categorical = ["PULocationID", "DOLocationID"]
    df[categorical] = df[categorical].astype(str)
    df["PU_DO"] = df["PULocationID"] + "_" + df["DOLocationID"]
    return df


def prepare_dicts(
    df: pd.DataFrame, categorical: list[str], numerical: list[str]
) -> list[dict]:
    """يحول الأعمدة المطلوبة لـ list of dicts عشان الـ DictVectorizer"""
    return df[categorical + numerical].to_dict(orient="records")


def fit_vectorizer(train_dicts: list[dict]) -> DictVectorizer:
    dv = DictVectorizer()
    dv.fit(train_dicts)
    return dv
