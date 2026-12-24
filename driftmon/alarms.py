"""Two ways to notice that a model has gone stale."""

import numpy as np
import pandas as pd

PSI_LIMIT = 0.25  # the usual rule of thumb for a "major" shift
SMALL = 1e-4  # keeps an empty bin from giving log(0)


def psi(old: pd.Series, new: pd.Series, bins: int = 10) -> float:
    """Population stability index: how differently two samples fill the same bins."""
    if isinstance(old.dtype, pd.CategoricalDtype):
        a = old.value_counts(normalize=True, sort=False)
        b = new.value_counts(normalize=True, sort=False).reindex(a.index, fill_value=0)
        a, b = a.to_numpy(), b.to_numpy()
    else:
        # Edges come from the old data, so each bin starts about equally full.
        edges = np.unique(np.quantile(old, np.linspace(0, 1, bins + 1)[1:-1]))
        a, b = (
            np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / len(x)
            for x in (old, new)
        )
    a, b = np.clip(a, SMALL, None), np.clip(b, SMALL, None)
    return float(((b - a) * np.log(b / a)).sum())


def inputs_moved(trained_on: pd.DataFrame, latest: pd.DataFrame) -> bool:
    """Input alarm. Needs no answers, so it can fire at once."""
    return any(psi(trained_on[c], latest[c]) > PSI_LIMIT for c in trained_on.columns)


def predictions_off(predicted: np.ndarray, actual: np.ndarray, limit: float = 3.0) -> bool:
    """Outcome alarm: predicted and actual yes rates differ by more than chance allows.

    Needs the real answers, so it is always one batch late.
    """
    expected_error = np.sqrt((predicted * (1 - predicted)).sum()) / len(predicted)
    return abs(predicted.mean() - actual.mean()) > limit * expected_error
