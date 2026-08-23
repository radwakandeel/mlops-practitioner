import pandas as pd
from sklearn.model_selection import train_test_split

from prodml.config import settings


def load_raw_data(path: str | None = None) -> pd.DataFrame:
    """يحمل بيانات الـ parquet الخام"""
    path = path or settings.raw_data_path
    return pd.read_parquet(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """يحسب الـ duration ويستبعد الرحلات الغريبة"""
    df = df.copy()
    df["duration"] = (
        df.lpep_dropoff_datetime - df.lpep_pickup_datetime
    ).dt.total_seconds() / 60

    df = df[
        (df.duration >= settings.min_duration) & (df.duration <= settings.max_duration)
    ]
    return df


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """يقسم البيانات لـ train/validation"""
    return train_test_split(
        df, test_size=settings.test_size, random_state=settings.random_state
    )
