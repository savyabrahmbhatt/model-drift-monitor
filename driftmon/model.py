"""The model being monitored."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import TARGET


def train(rows: pd.DataFrame) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(random_state=0)  # pandas categories are detected
    return model.fit(rows.drop(columns=TARGET), rows[TARGET])


def predict(model: HistGradientBoostingClassifier, rows: pd.DataFrame):
    """Probability that each customer says yes."""
    return model.predict_proba(rows.drop(columns=TARGET, errors="ignore"))[:, 1]
