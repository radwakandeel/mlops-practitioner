import pickle
from typing import Any

from prodml.config import settings
from prodml.utils import timed


class DurationPredictor:
    """كلاس واحد بواجهة واضحة لتحميل الموديل والتنبؤ"""

    def __init__(self) -> None:
        self.dv = None
        self.model = None

    def load(self, path: str | None = None) -> None:
        path = path or settings.model_path
        with open(path, "rb") as f_in:
            self.dv, self.model = pickle.load(f_in)

    @timed
    def predict_one(self, features: dict[str, Any]) -> float:
        X = self.dv.transform([features])
        return float(self.model.predict(X)[0])

    def predict_batch(self, features_list: list[dict[str, Any]]) -> list[float]:
        X = self.dv.transform(features_list)
        return [float(p) for p in self.model.predict(X)]
