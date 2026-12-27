"""Replay the calls in order and compare rules for when to retrain."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .alarms import inputs_moved, predictions_off
from .data import TARGET
from .model import predict, train

WINDOW = 8000  # rows used for the first model and for every retrain
BATCH = 2000

# A rule sees what the live model was trained on, the last batch, and its predictions for it.
Rule = Callable[[pd.DataFrame, pd.DataFrame, np.ndarray], bool]

RULES: dict[str, Rule] = {
    "Never retrain": lambda trained_on, last, predicted: False,
    "Every batch": lambda trained_on, last, predicted: True,
    "Input drift (PSI)": lambda trained_on, last, predicted: inputs_moved(
        trained_on.drop(columns=TARGET), last.drop(columns=TARGET)
    ),
    "Calibration trigger": lambda trained_on, last, predicted: predictions_off(
        predicted, last[TARGET].to_numpy()
    ),
}


def replay(calls: pd.DataFrame, rule: Rule) -> pd.DataFrame:
    """Score each batch with the live model, then let the rule decide about retraining.

    A batch is always predicted before the model may learn from it.
    """
    trained_on = calls.iloc[:WINDOW]
    model = train(trained_on)
    rows, retrained = [], False
    for start in range(WINDOW, len(calls) - BATCH + 1, BATCH):
        batch = calls.iloc[start : start + BATCH]
        predicted, actual = predict(model, batch), batch[TARGET].to_numpy()
        rows.append(
            {
                "start": start,
                "retrained_before": retrained,
                "actual_rate": actual.mean(),
                "predicted_rate": predicted.mean(),
                "brier": brier_score_loss(actual, predicted),
                "auc": roc_auc_score(actual, predicted),
            }
        )
        retrained = rule(trained_on, batch, predicted)
        if retrained:
            trained_on = calls.iloc[start + BATCH - WINDOW : start + BATCH]
            model = train(trained_on)
    return pd.DataFrame(rows)


def run_all(calls: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {name: replay(calls, rule) for name, rule in RULES.items()}


def summary(results: dict[str, pd.DataFrame]) -> str:
    batches = len(next(iter(results.values())))
    lines = [
        f"{batches} batches of {BATCH:,} calls. Lower Brier score is better; higher AUC is better.",
        "",
        "| Retraining policy | Retrains | Brier score | AUC | Brier, last 3 batches |",
        "|---|---|---|---|---|",
    ]
    for name, rows in results.items():
        lines.append(
            f"| {name} | {rows.retrained_before.sum()} | {rows.brier.mean():.3f} "
            f"| {rows.auc.mean():.3f} | {rows.brier.tail(3).mean():.3f} |"
        )
    lines += [
        "",
        "| Batch | Said yes | Never retrained model predicted | Calibration trigger |",
        "|---|---|---|---|",
    ]
    never, rule = results["Never retrain"], results["Calibration trigger"]
    for i in range(batches):
        mark = " (retrained)" if rule.retrained_before[i] else ""
        lines.append(
            f"| {i + 1} | {never.actual_rate[i]:.1%} | {never.predicted_rate[i]:.1%} "
            f"| {rule.predicted_rate[i]:.1%}{mark} |"
        )
    return "\n".join(lines) + "\n"
