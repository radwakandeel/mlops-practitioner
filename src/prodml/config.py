from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PRODML_")

    raw_data_path: str = "data/raw/green_tripdata_2023-01.parquet"
    model_path: str = "models/baseline.pkl"

    categorical_features: list[str] = ["PU_DO"]
    numerical_features: list[str] = ["trip_distance"]
    target: str = "duration"

    min_duration: float = 1.0
    max_duration: float = 60.0

    test_size: float = 0.2
    random_state: int = 42

    api_port: int = 8000


settings = Settings()
