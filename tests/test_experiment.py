import numpy as np
import pandas as pd

from driftmon.experiment import BATCH, RULES, WINDOW, replay


def fake_calls(batches: int) -> pd.DataFrame:
    """The yes rate jumps from 10% to 60% after the first live batch."""
    n = WINDOW + batches * BATCH
    rng = np.random.default_rng(0)
    rate = np.where(np.arange(n) < WINDOW + BATCH, 0.1, 0.6)
    return pd.DataFrame({"x": rng.normal(size=n), "y": (rng.random(n) < rate).astype(int)})


def test_outcome_rule_retrains_only_after_seeing_the_change():
    rows = replay(fake_calls(4), RULES["Calibration trigger"])
    # Batch 0 is normal and batch 1 is the surprise, so the first new model scores batch 2.
    assert list(rows.retrained_before[:3]) == [False, False, True]
    assert rows.predicted_rate[2] > rows.predicted_rate[1]


def test_input_rule_misses_a_change_that_is_only_in_the_answers():
    assert not replay(fake_calls(4), RULES["Input drift (PSI)"]).retrained_before.any()
