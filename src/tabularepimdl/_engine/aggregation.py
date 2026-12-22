import logging

import numpy as np

logger = logging.getLogger(__name__)


def aggregate_states(buffer: np.ndarray, n_rows: int, grouping_idx: list[int], n_idx: int, t_idx: int) -> np.ndarray:
    """Group the populated rows of a delta buffer and sum their population counts.

    Rows that share the same encoded values in all grouping columns are merged into one row whose `N` is the sum of
    their `N`. Every merged row gets the largest `T` found in the populated rows. Rows whose summed `N` is exactly 0
    are dropped.

    Args:
        buffer: Delta buffer holding the current state followed by the rows written by the rules. Only
            `buffer[:n_rows]` is read; the buffer is not modified.
        n_rows: Number of populated rows at the start of `buffer`.
        grouping_idx: Column indices of the encoded grouping columns (for example `InfState`, `Age`).
        n_idx: Column index of the population count `N`.
        t_idx: Column index of the time `T`.

    Returns:
        A new array with the same number of columns as `buffer`: one row per distinct combination of grouping values
        (sorted by the raw bytes of the encoded values, not by category name), with zero-`N` rows removed.
    """
    active_buffer = buffer[:n_rows, :]
    logger.debug("before grouping, active_buffer\n %s", active_buffer)

    # Extract grouping columns and cast to int64 for hashing
    # (encoded categories are whole numbers stored as floats, so the cast is exact)
    group_cols: np.ndarray = active_buffer[:, grouping_idx].astype(np.int64)
    logger.debug("grouping col arrays\n %s", group_cols)

    # View the 2D integer array as a 1D array of raw bytes. This lets np.unique skip lexsort and run on 1D data.
    group_cols_1d = np.ascontiguousarray(group_cols).view(np.dtype((np.void, group_cols.dtype.itemsize * group_cols.shape[1]))).ravel()

    _, unique_indices, inverse_indices = np.unique(group_cols_1d, return_index=True, return_inverse=True)
    logger.debug("unique value inverse idx %s", inverse_indices)

    # Sum 'N' for each group with bincount on the inverse indices
    sum_n = np.bincount(inverse_indices, weights=active_buffer[:, n_idx])

    # Re-extract the unique combinations from the original buffer
    unique_groups = active_buffer[unique_indices][:, grouping_idx]

    # Every group takes the global max 'T' of the populated rows
    global_max_t: float = np.max(active_buffer[:, t_idx])
    max_t_col = np.full(len(sum_n), global_max_t)

    # Reconstruct the new state
    new_state = np.zeros((len(sum_n), active_buffer.shape[1]), dtype=np.float64)
    new_state[:, grouping_idx] = unique_groups
    new_state[:, n_idx] = sum_n
    new_state[:, t_idx] = max_t_col
    logger.debug("new_state is:\n %s", new_state)

    # Remove all rows where column N has a value of 0 (boolean indexing returns a new array)
    return new_state[new_state[:, n_idx] != 0]
