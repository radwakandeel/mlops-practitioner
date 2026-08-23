import logging
import os
import pickle

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from prodml.config import settings
from prodml.data import clean_data, load_raw_data, split_data
from prodml.features import engineer_features, fit_vectorizer, prepare_dicts
from prodml.logging_conf import setup_logging

logger = logging.getLogger(__name__)


def train() -> tuple[float, float]:
    """يدرب الموديل الكامل من البداية للنهاية ويحفظه، ويرجع RMSE و MAE"""
    df = load_raw_data()
    df = clean_data(df)
    df = engineer_features(df)

    df_train, df_val = split_data(df)

    train_dicts = prepare_dicts(
        df_train, settings.categorical_features, settings.numerical_features
    )
    val_dicts = prepare_dicts(
        df_val, settings.categorical_features, settings.numerical_features
    )

    dv = fit_vectorizer(train_dicts)
    X_train = dv.transform(train_dicts)
    X_val = dv.transform(val_dicts)

    y_train = df_train[settings.target].values
    y_val = df_val[settings.target].values

    lr = LinearRegression()
    lr.fit(X_train, y_train)

    y_pred = lr.predict(X_val)

    rmse = mean_squared_error(y_val, y_pred) ** 0.5
    mae = mean_absolute_error(y_val, y_pred)

    logger.info(f"Validation RMSE: {rmse:.3f}")
    logger.info(f"Validation MAE: {mae:.3f}")

    os.makedirs(os.path.dirname(settings.model_path), exist_ok=True)
    with open(settings.model_path, "wb") as f_out:
        pickle.dump((dv, lr), f_out)

    return rmse, mae


def main() -> None:
    setup_logging()
    train()


if __name__ == "__main__":
    main()
