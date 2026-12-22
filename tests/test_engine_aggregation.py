"""Unit tests for tabularepimdl._engine.aggregation.aggregate_states.

Buffer layout used in these tests: columns [InfState, Age, N, T] -> grouping_idx=[0, 1], n_idx=2, t_idx=3.
"""

import numpy as np
import pytest

from tabularepimdl._engine.aggregation import aggregate_states

GROUPING_IDX = [0, 1]
N_IDX = 2
T_IDX = 3


def _aggregate(buffer: np.ndarray, n_rows: int | None = None) -> np.ndarray:
    """Wrapper of aggregate_states."""
    return aggregate_states(buffer, buffer.shape[0] if n_rows is None else n_rows, GROUPING_IDX, N_IDX, T_IDX)


def _as_dict(state: np.ndarray) -> dict[tuple[float, float], float]:
    """
    Map (InfState, Age) -> N so assertions do not depend on row order.
    Approach: converts a NumPy array into a Python dictionary, using the first two elements of each row as a key and another element (row[N_IDX]) as its value.
    """
    return {(row[0], row[1]): row[N_IDX] for row in state}


def test_rows_with_the_same_group_are_merged_and_their_n_is_summed():
    """Grouping the same group and sum their N values."""
    buffer = np.array([[0, 0, 10.0, 1.0], [1, 0, 5.0, 1.0], [0, 0, 2.5, 1.0], [1, 0, -1.0, 1.0]])
    result = _aggregate(buffer)
    assert _as_dict(result) == {(0.0, 0.0): 12.5, (1.0, 0.0): 4.0}


def test_groups_are_defined_by_all_grouping_columns():
    """Grouping the same group and sum their N values."""
    buffer = np.array([[0, 0, 1.0, 0.0], [0, 1, 2.0, 0.0], [1, 0, 4.0, 0.0], [0, 1, 8.0, 0.0]])
    result = _aggregate(buffer)
    assert _as_dict(result) == {(0.0, 0.0): 1.0, (0.0, 1.0): 10.0, (1.0, 0.0): 4.0}


def test_every_row_gets_the_largest_t_of_the_populated_rows():
    """Check whether every value in column T_IDX of the array result is 7.0."""
    buffer = np.array([[0, 0, 1.0, 3.0], [1, 0, 1.0, 7.0], [0, 0, 1.0, 5.0]])
    result = _aggregate(buffer)
    assert (result[:, T_IDX] == 7.0).all()


def test_rows_whose_summed_n_is_zero_are_dropped():
    """Rows that have N value = 0 are dropped in the result."""
    buffer = np.array([[0, 0, 5.0, 0.0], [0, 0, -5.0, 0.0], [1, 0, 3.0, 0.0]])
    result = _aggregate(buffer)
    assert _as_dict(result) == {(1.0, 0.0): 3.0}


def test_all_rows_zero_returns_an_empty_array_with_the_same_number_of_columns():
    """Results dropping the rows with N = 0 should have the same number of columns as input buffer."""
    buffer = np.array([[0, 0, 5.0, 0.0], [0, 0, -5.0, 0.0]])
    result = _aggregate(buffer)
    assert result.shape == (0, 4)


def test_only_the_first_n_rows_are_read():
    """Unused space in a buffer should not appear in the result."""
    unused_space = np.array([[0, 0, 999.0, 99.0], [2, 2, 999.0, 99.0]])  # unused buffer rows are uninitialised memory in the engine
    buffer = np.vstack([np.array([[0, 0, 1.0, 1.0], [0, 0, 2.0, 1.0]]), unused_space])
    result = _aggregate(buffer, n_rows=2)
    assert _as_dict(result) == {(0.0, 0.0): 3.0}
    assert (result[:, T_IDX] == 1.0).all()


def test_input_buffer_is_not_modified_and_result_does_not_share_its_memory():
    """
    Input buffer should not be modified by aggregation operation and 
    result does not share the same memory as the input buffer."""
    buffer = np.array([[0, 0, 10.0, 1.0], [0, 0, 5.0, 1.0]])
    before = buffer.copy()
    result = _aggregate(buffer)
    assert np.array_equal(buffer, before)
    assert not np.shares_memory(result, buffer)
    result[:, N_IDX] = -1.0  # writing to the result must not change the buffer
    assert np.array_equal(buffer, before)