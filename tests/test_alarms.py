import numpy as np
import pandas as pd
import pytest

from driftmon.alarms import PSI_LIMIT, inputs_moved, predictions_off, psi

rng = np.random.default_rng(0)


def test_psi_is_zero_for_the_same_data_and_large_for_a_shift():
    old = pd.Series(rng.normal(size=5000))
    assert psi(old, old) == 0
    assert psi(old, old + 2) > PSI_LIMIT


def test_two_samples_of_the_same_thing_do_not_raise_the_alarm():
    old, new = (pd.DataFrame({"x": rng.normal(size=4000)}) for _ in range(2))
    assert not inputs_moved(old, new)


def test_psi_on_categories_matches_a_hand_calculation():
    names = ["a", "b"]
    old = pd.Series(pd.Categorical(["a"] * 5 + ["b"] * 5, names))
    new = pd.Series(pd.Categorical(["a"] * 8 + ["b"] * 2, names))
    assert psi(old, new) == pytest.approx(0.3 * np.log(1.6) - 0.3 * np.log(0.4))


def test_outcome_alarm():
    predicted = np.full(2000, 0.1)
    assert not predictions_off(predicted, rng.random(2000) < 0.1)
    assert predictions_off(predicted, rng.random(2000) < 0.2)
