import logging

import numpy as np

logger = logging.getLogger(__name__)


class EpidemicHistory:
    """
    The sequence of encoded epidemic states, one array per time point.

    The history always stores its own copy of each state it is given. Later in-place changes to the array that was
    passed in (for example the engine adding `dt` to the current state) therefore cannot change what was recorded.

    Args:
        _states: a list of numpy array saving each current state array per time point.
    """

    def __init__(self) -> None:
        self._states: list[np.ndarray] = []


    def reset(self, initial_state: np.ndarray) -> None:
        """
        Discard the recorded states and start again from `initial_state`.

        Args:
            initial_state: Encoded state at the start of the epidemic. A copy is stored.
        """
        self._states = [initial_state.copy()]


    def append(self, state: np.ndarray) -> None:
        """
        Record the state of one time point.

        Args:
            state: Encoded state to record. A copy is stored.
        """
        self._states.append(state.copy())
        logger.debug("history length: %s", len(self._states))


    @property
    def states(self) -> list[np.ndarray]:
        """The recorded states in time order (a new list holding the stored arrays; do not modify the arrays)."""
        return list(self._states)


    def as_array(self) -> np.ndarray:
        """
        Stack all recorded states into one 2D array, oldest first.

        Returns:
            An array with the rows of every recorded state.

        Raises:
            ValueError: If nothing has been recorded yet.
        """
        return np.vstack(self._states)


    def __len__(self) -> int:
        """The length of the attribute _states."""
        return len(self._states)
