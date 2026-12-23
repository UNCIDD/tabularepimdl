"""Unit tests for tabularepimdl._engine.history.EpidemicHistory."""

import numpy as np
import pytest

from tabularepimdl._engine.history import EpidemicHistory


def _state(n: float, t: float) -> np.ndarray:
    """One-row state with columns [InfState, N, T]."""
    return np.array([[0.0, n, t]])


def test_new_history_is_empty():
    """Create an empty history with no arrays in the list."""
    history = EpidemicHistory()
    assert len(history) == 0
    assert history.states == []


def test_as_array_of_an_empty_history_raises():
    """An empty list of array should raise ValueError when it is converted to an array."""
    with pytest.raises(ValueError):
        EpidemicHistory().as_array()


def test_reset_starts_the_history_from_the_initial_state():
    """Reset the history data."""
    history = EpidemicHistory()
    history.reset(_state(100.0, 0.0))
    assert len(history) == 1
    assert np.array_equal(history.as_array(), _state(100.0, 0.0))


def test_reset_discards_earlier_states():
    """Reset the history data, add one more data, then reset again."""
    history = EpidemicHistory()
    history.reset(_state(100.0, 0.0))
    history.append(_state(90.0, 1.0))
    history.reset(_state(100.0, 0.0))
    assert len(history) == 1


def test_append_keeps_time_order_and_as_array_stacks_all_rows():
    """Appending new data should keep the time order of each array."""
    history = EpidemicHistory()
    history.reset(_state(100.0, 0.0))
    history.append(_state(90.0, 1.0))
    history.append(_state(80.0, 2.0))
    assert history.as_array().tolist() == [[0.0, 100.0, 0.0], [0.0, 90.0, 1.0], [0.0, 80.0, 2.0]]


def test_append_stores_a_copy_so_changing_the_original_does_not_change_the_history():
    """Modify the current state should not affect the history data."""
    history = EpidemicHistory()
    history.reset(_state(100.0, 0.0))
    current = _state(90.0, 1.0)
    history.append(current)
    current[:, 2] += 1.0  # assume current state's column T adds dt=1.0 in place
    assert history.as_array()[1].tolist() == [0.0, 90.0, 1.0]


def test_appending_the_same_array_twice_records_two_independent_entries():
    """Verify that append() stores an independent copy of each appended state."""
    history = EpidemicHistory()
    history.reset(_state(100.0, 0.0))
    state = _state(90.0, 1.0)
    history.append(state)
    state[:, 2] = 2.0
    history.append(state)
    assert history.as_array()[:, 2].tolist() == [0.0, 1.0, 2.0]
    assert len({id(s) for s in history.states}) == 3
